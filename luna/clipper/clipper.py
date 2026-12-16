# SPDX-License-Identifier: MIT
# This file is part of Luna's clip pipeline. See luna/clipper/LICENSE and
# THIRD_PARTY_NOTICES.md for the upstream notice.

"""Local clipping: ultra-fast single-pass ffmpeg subclip + crop in parallel.

Optimizations:
  1. Single-pass FFmpeg: Subclip seek (-ss/-to) and aspect ratio crop (-vf crop)
     are executed in a single FFmpeg encode, eliminating the slow 2-stage
     intermediate file encode.
  2. Multi-threaded encoding: Uses `-preset veryfast -threads 0 -crf 20` for
     maximum speed with crisp HD quality.
  3. Parallel clip processing: Clips are rendered concurrently across CPU cores
     using ThreadPoolExecutor, speeding up 5-clip generation by 5x-10x.
"""
import array
import concurrent.futures
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from .config import local_output_dir
from .subtitles import MAX_INLINE_OVERLAY_SCREENS, overlay_args, overlay_args_script, render_cues, segments_for_clip

# Sample face position at 6 fps for smooth, responsive tracking across shots
FACE_DETECT_SAMPLE_EVERY = 30
FACE_TRACK_SAMPLE_FPS = 6.0
_YUNET_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "face_detection_yunet_2023mar.onnx",
)

# Ceiling for long/non-clip ffmpeg calls; individual clip encodes use a tighter duration-based budget.
FFMPEG_TIMEOUT_SECONDS = 3600

_HARDWARE_ENCODERS = ("h264_nvenc", "h264_amf", "h264_qsv", "h264_mf")
_SERIAL_HARDWARE_ENCODERS = ("h264_amf", "h264_mf")
_SOFTWARE_ENCODER_FLAGS = ["-c:v", "libx264", "-preset", "superfast", "-crf", "19", "-threads", "0"]

# Hardware encoder candidates ordered by quality/speed reliability. Every candidate carries
# explicit rate-control / quality flags (never bare `-c:v h264_mf`, which defaults to ~200-350 kbps),
# and `h264_mf` requires `-hw_encoding 1` so CPU-only VMs / Windows PCs do not pick Microsoft's
# slow software MFT and accidentally serialize all clip renders.
_HARDWARE_ENCODER_CANDIDATES: Tuple[Tuple[str, List[str]], ...] = (
    (
        "NVIDIA NVENC Hardware Acceleration (h264_nvenc)",
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"],
    ),
    (
        "AMD AMF Hardware Acceleration (h264_amf VBR Peak)",
        ["-c:v", "h264_amf", "-quality", "quality", "-rc", "vbr_peak", "-b:v", "4M"],
    ),
    (
        "AMD AMF Hardware Acceleration (h264_amf CQP)",
        ["-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "19", "-qp_p", "20"],
    ),
    (
        "Intel QSV Hardware Acceleration (h264_qsv)",
        ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20"],
    ),
    (
        "MediaFoundation Hardware Acceleration (h264_mf)",
        ["-c:v", "h264_mf", "-hw_encoding", "1", "-rate_control", "quality", "-quality", "80"],
    ),
    (
        "MediaFoundation Hardware Acceleration (h264_mf VBR)",
        ["-c:v", "h264_mf", "-hw_encoding", "1", "-rate_control", "pc_vbr", "-b:v", "5M", "-maxrate", "8M"],
    ),
)


def _is_hardware_encoder(enc_flags: List[str]) -> bool:
    return any(codec in enc_flags for codec in _HARDWARE_ENCODERS)


def _is_serial_hardware_encoder(enc_flags: List[str]) -> bool:
    return any(codec in enc_flags for codec in _SERIAL_HARDWARE_ENCODERS)


def _with_bitrate_guardrail(enc_flags: List[str], fps: float = 30.0) -> List[str]:
    """Apply FPS-adaptive target bitrate (AMF VBR/QVBR) and VBV ceiling (-maxrate/-bufsize)."""
    flags = list(enc_flags)
    high_fps = bool(fps and float(fps) > 40.0)
    if "h264_amf" in flags and "vbr_peak" in flags:
        target_bv = "6M" if high_fps else "4M"
        if "-b:v" in flags:
            flags[flags.index("-b:v") + 1] = target_bv
        else:
            flags.extend(["-b:v", target_bv])
    elif "h264_amf" in flags and "qvbr" in flags and "-b:v" not in flags:
        flags.extend(["-b:v", "6M" if high_fps else "4M"])
    if "-maxrate" in flags:
        return flags
    if high_fps:
        flags.extend(["-maxrate", "12M", "-bufsize", "24M"])
    else:
        flags.extend(["-maxrate", "8M", "-bufsize", "16M"])
    return flags


def _run_ffmpeg(
    cmd: List[str],
    timeout: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> subprocess.CompletedProcess:
    """Run ffmpeg/ffprobe with timeout + cancel_event polling and return CompletedProcess."""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")

    limit = max(10.0, float(timeout or FFMPEG_TIMEOUT_SECONDS))
    deadline = time.monotonic() + limit
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    while True:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError("CANCELLED_BY_USER")
        try:
            out, err = proc.communicate(timeout=1)
            break
        except subprocess.TimeoutExpired:
            if time.monotonic() > deadline:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"ffmpeg timed out after {int(limit)}s")

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(err or '')[-2000:]}")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=out, stderr=err)


def _ratio(aspect_ratio: str) -> float:
    """Parse '9:16' → 9/16, '1:1' → 1.0."""
    try:
        w, h = aspect_ratio.split(":")
        return float(w) / float(h)
    except (ValueError, ZeroDivisionError):
        return 9.0 / 16.0


def _parse_fps_fraction(raw: Optional[str]) -> float:
    text = str(raw or "").strip()
    if not text or text in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            d = float(den)
            return float(num) / d if d != 0.0 else 0.0
        return float(text)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _probe_dims(path: str) -> Tuple[int, int, float]:
    """Return display (width, height, fps) via ffprobe, handling rotation and VFR safely."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json",
        path,
    ]
    out = _run_ffmpeg(cmd, timeout=60).stdout.strip()
    width = 0
    height = 0
    fps = 30.0
    rotation = 0
    try:
        payload = json.loads(out)
        streams = payload.get("streams") or []
        st = streams[0] if streams else {}
        width = int(st.get("width") or 0)
        height = int(st.get("height") or 0)
        avg_fps = _parse_fps_fraction(st.get("avg_frame_rate"))
        raw_fps = _parse_fps_fraction(st.get("r_frame_rate"))
        cand_fps = avg_fps if 1.0 <= avg_fps <= 120.0 else raw_fps
        fps = cand_fps if 1.0 <= cand_fps <= 120.0 else 30.0
        tags = st.get("tags") or {}
        if tags.get("rotate") is not None:
            try:
                rotation = int(round(float(tags["rotate"])))
            except (TypeError, ValueError):
                rotation = 0
        if rotation == 0:
            for sd in st.get("side_data_list") or []:
                if isinstance(sd, dict) and sd.get("rotation") is not None:
                    try:
                        rotation = int(round(float(sd["rotation"])))
                        break
                    except (TypeError, ValueError):
                        pass
    except (ValueError, TypeError, KeyError):
        # Fallback for stubbed CSV ffprobe output in unit tests
        w_str, h_str, fps_str = out.split(",")
        width, height = int(w_str), int(h_str)
        cand_fps = _parse_fps_fraction(fps_str)
        fps = cand_fps if 1.0 <= cand_fps <= 120.0 else 30.0

    if abs(rotation) % 180 == 90 and width > 0 and height > 0:
        width, height = height, width
    return width, height, fps


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _fit_crop_box(w: float, h: float, x: float, y: float, src_w: int, src_h: int) -> Tuple[int, int, int, int]:
    """Clamp even-dimension crop box cleanly inside [0..src_w, 0..src_h]."""
    max_w = max(2, src_w - (src_w % 2))
    max_h = max(2, src_h - (src_h % 2))
    cw = min(_even(w), max_w)
    ch = min(_even(h), max_h)
    cx = min(max(0, _even(x)), max(0, max_w - cw))
    cy = min(max(0, _even(y)), max(0, max_h - ch))
    return cw, ch, cx - (cx % 2), cy - (cy % 2)


def _refine_shot_cut_time(
    in_path: str,
    cv2_mod,
    np_mod,
    start_time: float,
    s_prev_idx: int,
    s_curr_idx: int,
    sample_fps: float,
    det_w: int,
    det_h: int,
    safe_fps: float,
) -> Optional[float]:
    """Refine a coarse shot cut to exact source-frame timing across the narrow gap."""
    if not os.path.isfile(in_path):
        return None
    t0 = max(0.0, s_prev_idx / max(0.5, sample_fps))
    t1 = max(t0 + 0.05, s_curr_idx / max(0.5, sample_fps))
    span = min(0.8, (t1 - t0) + 1.0 / max(1.0, sample_fps))
    frames = list(
        _iter_sampled_frames(cv2_mod, np_mod, in_path, start_time + t0, start_time + t0 + span, det_w, det_h, safe_fps, safe_fps)
    )
    if len(frames) < 2:
        return None
    diffs = []
    prev_g = cv2_mod.cvtColor(frames[0], cv2_mod.COLOR_BGR2GRAY)
    for fr in frames[1:]:
        g = cv2_mod.cvtColor(fr, cv2_mod.COLOR_BGR2GRAY)
        diffs.append(float(np_mod.mean(cv2_mod.absdiff(prev_g, g))))
        prev_g = g
    if not diffs or max(diffs) < 12.0:
        return None
    cut_k = int(np_mod.argmax(diffs)) + 1
    return round(t0 + (cut_k - 0.5) / max(1.0, safe_fps), 4)


def _detect_stationary_facecam(samples: List[Tuple[int, List[Dict]]], frames_kept: List[Tuple[int, object]], cv2_mod, np_mod) -> Optional[Dict]:
    """Identify a stationary picture-in-picture webcam and locate its Sobel-edge borders."""
    total_samples = max(1, len(samples))
    all_pts = [f for _, faces in samples for f in faces]
    if len(all_pts) < 4:
        return None

    best_cluster: List[Dict] = []
    for ref in all_pts:
        near = [
            g for g in all_pts
            if abs(g["nx"] - ref["nx"]) < 0.045 and abs(g["ny"] - ref["ny"]) < 0.065
        ]
        if len(near) > len(best_cluster):
            best_cluster = near

    if len(best_cluster) < max(4, int(total_samples * 0.25)):
        return None

    cxs = [g["nx"] for g in best_cluster]
    cys = [g["ny"] for g in best_cluster]
    # Stationary facecam moves very little relative to camera pans or game characters
    if float(np_mod.std(cxs)) > 0.045 or float(np_mod.std(cys)) > 0.055:
        return None

    fc = {
        "cx": float(np_mod.median(cxs)),
        "cy": float(np_mod.median(cys)),
        "w": float(np_mod.median([g["nw"] for g in best_cluster])),
        "h": float(np_mod.median([g["nh"] for g in best_cluster])),
        "rect": None,
    }
    if len(frames_kept) < 4:
        return fc

    # Find persistent webcam box edges (20th-percentile Sobel gradient removes moving gameplay)
    gxs, gys = [], []
    for _, fr in frames_kept:
        gray = cv2_mod.cvtColor(fr, cv2_mod.COLOR_BGR2GRAY).astype(np_mod.float32)
        gxs.append(np_mod.abs(cv2_mod.Sobel(gray, cv2_mod.CV_32F, 1, 0, ksize=3)))
        gys.append(np_mod.abs(cv2_mod.Sobel(gray, cv2_mod.CV_32F, 0, 1, ksize=3)))
    gx = np_mod.percentile(np_mod.stack(gxs), 20, axis=0) > 4.0
    gy = np_mod.percentile(np_mod.stack(gys), 20, axis=0) > 4.0
    gx = gx | np_mod.roll(gx, 1, axis=1)
    gy = gy | np_mod.roll(gy, 1, axis=0)

    H, W = gx.shape
    fx0 = int((fc["cx"] - fc["w"] * 0.5) * W)
    fx1 = int((fc["cx"] + fc["w"] * 0.5) * W)
    fy0 = int((fc["cy"] - fc["h"] * 0.5) * H)
    fy1 = int((fc["cy"] + fc["h"] * 0.5) * H)
    fw, fh = max(4, fx1 - fx0), max(4, fy1 - fy0)

    def _cands(lo: int, hi: int, limit: int) -> List[int]:
        return list(range(max(0, lo), min(limit, hi) + 1))

    left_cands = _cands(fx0 - fw * 4, fx0 - fw // 8, W - 2) + ([0] if fx0 - fw * 4 <= 0 else [])
    right_cands = _cands(fx1 + fw // 8, fx1 + fw * 4, W - 1) + ([W - 1] if fx1 + fw * 4 >= W - 1 else [])
    top_cands = _cands(fy0 - fh * 4, fy0 - fh // 8, H - 2) + ([0] if fy0 - fh * 4 <= 0 else [])
    bot_cands = _cands(fy1 + fh // 8, fy1 + fh * 4, H - 1) + ([H - 1] if fy1 + fh * 4 >= H - 1 else [])
    if not (left_cands and right_cands and top_cands and bot_cands):
        return fc

    def _vcov(x: int, y0: int, y1: int) -> float:
        return 0.5 if x in (0, W - 1) else (float(gx[y0:y1, x].mean()) if y1 > y0 else 0.0)

    def _hcov(y: int, x0: int, x1: int) -> float:
        return 0.5 if y in (0, H - 1) else (float(gy[y, x0:x1].mean()) if x1 > x0 else 0.0)

    def _top_edges(cs: List[int], fn, n: int = 8) -> List[int]:
        out: List[int] = []
        for sc, val in sorted(((fn(c), c) for c in cs), reverse=True):
            if sc <= 0.05:
                break
            if all(abs(val - existing) >= 3 for existing in out):
                out.append(val)
            if len(out) >= n:
                break
        return out

    ry0, ry1 = max(0, fy0 - fh // 2), min(H, fy1 + fh // 2)
    rx0, rx1 = max(0, fx0 - fw // 2), min(W, fx1 + fw // 2)
    l_top = _top_edges(left_cands, lambda x: _vcov(x, ry0, ry1))
    r_top = _top_edges(right_cands, lambda x: _vcov(x, ry0, ry1))
    t_top = _top_edges(top_cands, lambda y: _hcov(y, rx0, rx1))
    b_top = _top_edges(bot_cands, lambda y: _hcov(y, rx0, rx1))

    best_boxes = []
    for x0 in l_top:
        for x1 in r_top:
            for y0 in t_top:
                for y1 in b_top:
                    bw, bh = x1 - x0, y1 - y0
                    if bw <= 0 or bh <= 0 or not (0.85 <= bw / float(bh) <= 2.45):
                        continue
                    if not (1.45 <= bh / float(fh) <= 4.6):
                        continue
                    if bw > W * 0.48 or bh > H * 0.48:
                        continue
                    # Ensure real webcam PiP frames full head + chin and centers face reasonably inside the box
                    if y0 > fy0 - int(fh * 0.25) or y1 < fy1 + int(fh * 0.15):
                        continue
                    face_rel_x = ((fx0 + fx1) * 0.5 - x0) / float(max(1, bw))
                    if not (0.22 <= face_rel_x <= 0.78):
                        continue
                    sc = min(_vcov(x0, y0, y1), _vcov(x1, y0, y1), _hcov(y0, x0, x1), _hcov(y1, x0, x1))
                    if sc >= 0.60:
                        best_boxes.append((sc, bw * bh, (x0, y0, x1 + 1, y1 + 1)))
    if best_boxes:
        top_sc = max(item[0] for item in best_boxes)
        x0, y0, x1, y1 = min((b for b in best_boxes if b[0] >= top_sc * 0.85), key=lambda b: b[1])[2]
        fc["rect"] = [round(x0 / float(W), 4), round(y0 / float(H), 4), min(1.0, round(x1 / float(W), 4)), min(1.0, round(y1 / float(H), 4))]
    return fc


def _analyze_framing_features(
    in_path: str,
    src_w: int,
    src_h: int,
    crop_w: int,
    crop_h: int,
    start_time: float,
    end_time: float,
    fps: float,
) -> Dict:
    """Collect shot boundaries, dual-speaker tracks, and stationary facecam bounds in one pass."""
    fallback = {"shots": [], "facecam": None}
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return fallback

    det_w = min(480, max(160, src_w - (src_w % 2)))
    det_h = max(90, int(round(src_h * (det_w / float(max(1, src_w))))))
    det_h = max(2, det_h - (det_h % 2))
    detector_kind, detector = _create_face_detector(cv2, det_w, det_h)
    if detector_kind is None:
        return fallback

    sample_fps = FACE_TRACK_SAMPLE_FPS
    safe_fps = fps if fps and fps > 0 else 30.0
    total_dur = max(0.2, end_time - start_time)

    shots: List[Dict] = []
    cur_faces: List[Tuple[int, List[Dict]]] = []
    cur_start_s = 0.0
    all_norm_samples: List[Tuple[int, List[Dict]]] = []
    frames_kept: List[Tuple[int, object]] = []
    prev_small = None
    prev_hist = None

    for s_idx, frame in enumerate(
        _iter_sampled_frames(cv2, np, in_path, start_time, end_time, det_w, det_h, sample_fps, safe_fps)
    ):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        is_cut, curr_hist = _is_shot_cut(cv2, np, prev_small, prev_hist, small)
        if is_cut and cur_faces:
            cut_t = _refine_shot_cut_time(in_path, cv2, np, start_time, s_idx - 1, s_idx, sample_fps, det_w, det_h, safe_fps)
            if cut_t is None:
                cut_t = s_idx / sample_fps
            cut_t = max(cur_start_s + 0.1, min(total_dur, cut_t))
            shots.append({"s": cur_start_s, "e": cut_t, "samples": cur_faces})
            cur_faces = []
            cur_start_s = cut_t
            prev_small = None

        faces = _detect_faces_in_frame(cv2, detector_kind, detector, frame, gray, det_w, det_h, src_w, src_h, crop_h)
        norm_faces = [
            {
                "nx": float(f.get("face_cx", f["cx"])) / float(max(1, src_w)),
                "ny": float(f.get("face_cy", f["cy"])) / float(max(1, src_h)),
                "nw": f["w"] / float(max(1, src_w)),
                "nh": f["h"] / float(max(1, src_h)),
                "cx": float(f.get("face_cx", f["cx"])),
                "cy": float(f.get("face_cy", f["cy"])),
                "w": f["w"],
                "h": f["h"],
            }
            for f in faces
        ]
        if s_idx % max(1, int(round(sample_fps * 0.5))) == 0 and len(frames_kept) < 60:
            frames_kept.append((s_idx, frame.copy()))
        cur_faces.append((s_idx, norm_faces))
        all_norm_samples.append((s_idx, norm_faces))
        prev_small = small
        prev_hist = curr_hist

    if cur_faces:
        shots.append({"s": cur_start_s, "e": total_dur, "samples": cur_faces})

    parsed_shots: List[Dict] = []
    for sh in shots:
        clusters: List[Dict] = []
        sh_samples = sh["samples"]
        for _, f_list in sh_samples:
            for f in f_list:
                best = next(
                    (
                        c for c in clusters
                        if abs(c["nx"] - f["nx"]) < max(0.08, c["nw"] * 1.2)
                        and abs(c["ny"] - f["ny"]) < 0.25
                    ),
                    None,
                )
                if best is None:
                    clusters.append({"nx": f["nx"], "ny": f["ny"], "nw": f["nw"], "nh": f["nh"], "items": [f]})
                else:
                    best["items"].append(f)
                    cnt = len(best["items"])
                    for key in ("nx", "ny", "nw", "nh"):
                        best[key] += (f[key] - best[key]) / float(cnt)
        n_sam = max(1, len(sh_samples))
        tracks = []
        for c in clusters:
            pres = len(c["items"]) / float(n_sam)
            if pres < 0.30:
                continue
            it = c["items"]
            tracks.append({
                "cx": float(np.median([x["cx"] for x in it])),
                "cy": float(np.median([x["cy"] for x in it])),
                "w": float(np.median([x["w"] for x in it])),
                "h": float(np.median([x["h"] for x in it])),
                "presence": round(pres, 3),
            })
        tracks.sort(key=lambda t: t["presence"] * t["w"], reverse=True)
        parsed_shots.append({"s": round(sh["s"], 4), "e": round(sh["e"], 4), "tracks": tracks[:4]})

    facecam = _detect_stationary_facecam(all_norm_samples, frames_kept, cv2, np)
    return {"shots": parsed_shots, "facecam": facecam}


def _gameplay_avoid_facecam(bx: int, bw: int, fc: Optional[Dict], src_w: int) -> int:
    """Shift bottom gameplay crop horizontally (<=12%) so static facecam box does not overlap its edge."""
    if not fc:
        return bx
    rect = fc.get("rect")
    if rect:
        x0, x1 = rect[0] * src_w, rect[2] * src_w
    else:
        x0 = (fc["cx"] - fc["w"] * 1.5) * src_w
        x1 = (fc["cx"] + fc["w"] * 1.5) * src_w
    left, right = float(bx), float(bx + bw)
    if x1 <= left or x0 >= right:
        return bx
    limit = src_w * 0.12
    if 0.5 * (x0 + x1) > 0.5 * (left + right):
        shift = right - x0
        nb = bx - shift
    else:
        shift = x1 - left
        nb = bx + shift
    if shift > limit or nb < 0 or nb + bw > src_w:
        return bx
    return _even(nb)


def _split_crop_box(
    cx: float,
    cy: float,
    face_h: float,
    ratio: float,
    src_w: int,
    src_h: int,
    scale_face: float = 2.8,
    min_h_ratio: float = 0.32,
    head_y_ratio: float = 0.44,
    edge_tighten: bool = False,
) -> Tuple[int, int, int, int]:
    """Compute a lanczos-ready crop box centered cleanly on a speaker face with guaranteed headroom."""
    safe_ratio = max(0.1, float(ratio))
    min_face_h = max(face_h * 1.85, 64.0)
    h = min(float(src_h), max(src_h * min_h_ratio, face_h * scale_face, min_face_h))
    if edge_tighten:
        dist_x = min(cx, max(0.0, float(src_w) - cx))
        edge_cap_h = (2.0 * dist_x + face_h * 0.25) / safe_ratio
        h = max(min_face_h, min(h, edge_cap_h))
    w = h * safe_ratio
    if w > src_w:
        w, h = float(src_w), float(src_w) / safe_ratio
    # Keep entire top of head/hair comfortably inside frame (never clip above forehead)
    y0 = min(cy - h * head_y_ratio, cy - face_h * 0.96)
    return _fit_crop_box(w, h, cx - w * 0.5, y0, src_w, src_h)


def _scale_and_sharpen_tail(crop_w: int, crop_h: int, out_w: int, out_h: int) -> str:
    """Return Lanczos scale tail plus subtle luma-only unsharp strictly when upscaling."""
    if (crop_w, crop_h) == (out_w, out_h):
        return ""
    tail = f",scale={out_w}:{out_h}:flags=lanczos"
    if crop_w < out_w or crop_h < out_h:
        tail += ",unsharp=3:3:0.30:3:3:0.0"
    return tail


def _build_stacked_filter(
    top_box: Tuple[int, int, int, int],
    bot_box: Optional[Tuple[int, int, int, int]],
    out_w: int,
    out_h: int,
    split_ratio: float = 0.5,
    tag: str = "stk",
) -> str:
    """Construct a crisp Lanczos split-and-vstack FFmpeg video filter."""
    top_h = _even(out_h * split_ratio)
    bot_h = max(2, out_h - top_h)
    tw, th, tx, ty = top_box
    top_sharp = ",unsharp=3:3:0.30:3:3:0.0" if (tw < out_w or th < top_h) else ""
    top_f = f"crop={tw}:{th}:{tx}:{ty},scale={out_w}:{top_h}:flags=lanczos{top_sharp},setsar=1"
    if bot_box is None:
        bot_f = f"scale={out_w}:{bot_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad={out_w}:{bot_h}:(ow-iw)/2:(oh-ih)/2:color=#0B0E14,setsar=1"
    else:
        bw, bh, bx, by = bot_box
        bot_sharp = ",unsharp=3:3:0.30:3:3:0.0" if (bw < out_w or bh < bot_h) else ""
        bot_f = f"crop={bw}:{bh}:{bx}:{by},scale={out_w}:{bot_h}:flags=lanczos{bot_sharp},setsar=1"
    return (
        f"setpts=PTS-STARTPTS,split=2[{tag}a][{tag}b];"
        f"[{tag}a]{top_f}[{tag}ta];"
        f"[{tag}b]{bot_f}[{tag}tb];"
        f"[{tag}ta][{tag}tb]vstack=inputs=2,setsar=1"
    )


def _normalize_target_quality(target_quality: Optional[str]) -> Optional[str]:
    norm = str(target_quality or "").strip().lower()
    if norm in ("720", "720p"):
        return "720"
    if norm in ("1080", "1080p"):
        return "1080"
    return None


def _target_vertical_dims(
    src_w: int, src_h: int, target_quality: Optional[str] = None
) -> Tuple[int, int]:
    """Standardize 9:16 vertical output dimensions, respecting explicit target_quality (720 vs 1080)."""
    if _normalize_target_quality(target_quality) == "720":
        return 720, 1280
    if src_w >= 1920 or src_h >= 1080:
        return 1080, 1920
    return 720, 1280


def _target_output_dims(
    src_w: int,
    src_h: int,
    aspect_ratio: str,
    target_quality: Optional[str] = None,
) -> Tuple[int, int]:
    """Compute final output dimensions for any aspect ratio while respecting target_quality."""
    crop_w, crop_h = _crop_box(src_w, src_h, aspect_ratio)
    q = _normalize_target_quality(target_quality)
    if aspect_ratio in ("16:9", "original"):
        if q == "720" and src_h > 720:
            return _even(src_w * (720.0 / float(src_h))), 720
        return src_w, src_h
    if aspect_ratio == "9:16":
        return _target_vertical_dims(src_w, src_h, target_quality=target_quality)
    if aspect_ratio == "3:4":
        if q == "720" and crop_h >= 720:
            return 540, 720
        return crop_w, crop_h
    if aspect_ratio == "1:1":
        if q == "720" and crop_h >= 720:
            return 720, 720
        return crop_w, crop_h
    if q == "720" and crop_h > 720:
        return _even(crop_w * (720.0 / float(crop_h))), 720
    return crop_w, crop_h


def _build_blurred_canvas_vf(out_w: int, out_h: int, tag_prefix: str = "scr") -> str:
    """Build 9:16 blurred-background canvas with sharp centered foreground (for screencasts/no-face clips)."""
    fit_fg = f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
    bg_in = f"{tag_prefix}bg"
    fg_in = f"{tag_prefix}fg"
    bg_bl = f"{tag_prefix}bgb"
    fg_sc = f"{tag_prefix}fgs"
    return (
        f"setpts=PTS-STARTPTS,split=2[{bg_in}][{fg_in}];"
        f"[{bg_in}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},boxblur=24:2,"
        f"drawbox=0:0:iw:ih:color=black@0.20:t=fill[{bg_bl}];"
        f"[{fg_in}]{fit_fg}[{fg_sc}];"
        f"[{bg_bl}][{fg_sc}]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )


def _resolve_gaming_vf(
    analysis: Dict,
    src_w: int,
    src_h: int,
    aspect_ratio: str,
    gaming_crop: Optional[Dict] = None,
    tag_prefix: str = "gam",
    target_quality: Optional[str] = None,
) -> Tuple[str, int, int]:
    """Build 9:16 stacked facecam + gameplay filter (falls back cleanly if no webcam detected)."""
    out_w, out_h = _target_vertical_dims(src_w, src_h, target_quality=target_quality)
    gc = gaming_crop or {}
    split = max(0.25, min(0.60, float(gc.get("split", 0.36) or 0.36)))
    top_h = _even(out_h * split)
    bot_h = max(2, out_h - top_h)
    top_ratio = out_w / float(max(2, top_h))
    bot_ratio = out_w / float(max(2, bot_h))

    manual = gc.get("mode") == "manual"
    fc = analysis.get("facecam")
    if manual and gc.get("facecam"):
        rx, ry, rw, rh = [float(v) for v in gc["facecam"]]
        top_box = _fit_crop_box(rw * src_w, rh * src_h, rx * src_w, ry * src_h, src_w, src_h)
    elif fc:
        fc_cx = fc["cx"] * src_w
        fc_cy = fc["cy"] * src_h
        fc_fh = max(24.0, fc["h"] * src_h)
        rect = fc.get("rect")
        if rect:
            x0, y0, x1, y1 = rect[0] * src_w, rect[1] * src_h, rect[2] * src_w, rect[3] * src_h
            px, py = (x1 - x0) * 0.01, (y1 - y0) * 0.01
            rw, rh = max(4.0, (x1 - x0) - 2 * px), max(4.0, (y1 - y0) - 2 * py)
            if rw / rh > top_ratio:
                cw, ch = rh * top_ratio, rh
                cx = min(max(x0 + px, fc_cx - cw * 0.5), (x1 - px) - cw)
                cy = y0 + py
            else:
                cw, ch = rw, rw / top_ratio
                cx = x0 + px
                cy = min(max(y0 + py, fc_cy - ch * 0.46), (y1 - py) - ch)
            # Headroom safety clamp: if rect would clip forehead or push face off-center, use face-anchored framing
            if cy > fc_cy - fc_fh * 0.80 or (cy + ch) < fc_cy + fc_fh * 0.65:
                top_box = _split_crop_box(
                    fc_cx, fc_cy, fc_fh, top_ratio, src_w, src_h,
                    scale_face=2.15, min_h_ratio=0.22, head_y_ratio=0.46, edge_tighten=True,
                )
            else:
                top_box = _fit_crop_box(cw, ch, cx, cy, src_w, src_h)
        else:
            top_box = _split_crop_box(
                fc_cx, fc_cy, fc_fh, top_ratio, src_w, src_h,
                scale_face=2.15, min_h_ratio=0.22, head_y_ratio=0.46, edge_tighten=True,
            )
    else:
        # No webcam detected -> clean fit over dark blurred background so gameplay UI stays readable
        return _build_blurred_canvas_vf(out_w, out_h, tag_prefix=tag_prefix), out_w, out_h

    if manual and gc.get("gameplay"):
        gx, gy, gw, gh = [float(v) for v in gc["gameplay"]]
        bot_box = _fit_crop_box(gw * src_w, gh * src_h, gx * src_w, gy * src_h, src_w, src_h)
    else:
        if src_w / float(max(1, src_h)) > bot_ratio:
            bh = src_h
            bw = _even(bh * bot_ratio)
        else:
            bw = src_w
            bh = _even(bw / bot_ratio)
        bx = _gameplay_avoid_facecam(_even((src_w - bw) * 0.5), bw, fc, src_w)
        by = _even((src_h - bh) * 0.5)
        bot_box = _fit_crop_box(bw, bh, bx, by, src_w, src_h)

    return _build_stacked_filter(top_box, bot_box, out_w, out_h, split_ratio=split, tag=tag_prefix), out_w, out_h


def _resolve_dual_face_vf(
    analysis: Dict,
    src_w: int,
    src_h: int,
    aspect_ratio: str,
    tag_prefix: str = "d",
    target_quality: Optional[str] = None,
) -> Optional[Tuple[str, int, int]]:
    """Build multi-shot Lanczos vstack filter when >=2 separated speakers are detected."""
    shots = analysis.get("shots") or []
    if aspect_ratio != "9:16" or not shots:
        return None
    has_dual = any(
        len(sh.get("tracks") or []) >= 2
        and abs(sh["tracks"][0]["cx"] - sh["tracks"][1]["cx"]) > max(src_w * 0.25, src_h * (9.0 / 16.0) * 0.75)
        for sh in shots
    )
    if not has_dual:
        return None

    out_w, out_h = _target_vertical_dims(src_w, src_h, target_quality=target_quality)
    ratio = out_w / float(out_h)
    half_ratio = ratio * 2.0
    crop_w, crop_h = _crop_box(src_w, src_h, aspect_ratio)

    seg_filters: List[Tuple[float, float, str]] = []
    for sh in shots:
        tracks = sh.get("tracks") or []
        if len(tracks) >= 2:
            a, b = sorted(tracks[:2], key=lambda t: t["cx"])
            sep = (b["cx"] - a["cx"]) + max(a["w"], b["w"])
            if sep <= crop_w * 0.92:
                cx = 0.5 * (a["cx"] + b["cx"])
                cy = 0.5 * (a["cy"] + b["cy"])
                bx, by, x0, y0 = _fit_crop_box(crop_w, crop_h, cx - crop_w * 0.5, cy - crop_h * 0.5, src_w, src_h)
                flt = f"crop={bx}:{by}:{x0}:{y0},scale={out_w}:{out_h}:flags=lanczos,setsar=1"
            else:
                fh = max(a["h"], b["h"])
                t_box = _split_crop_box(a["cx"], a["cy"], fh, half_ratio, src_w, src_h)
                b_box = _split_crop_box(b["cx"], b["cy"], fh, half_ratio, src_w, src_h)
                flt = _build_stacked_filter(t_box, b_box, out_w, out_h, split_ratio=0.5, tag=f"{tag_prefix}f{len(seg_filters)}")
        elif tracks:
            t0 = tracks[0]
            bx, by, x0, y0 = _fit_crop_box(crop_w, crop_h, t0["cx"] - crop_w * 0.5, t0["cy"] - crop_h * 0.5, src_w, src_h)
            flt = f"crop={bx}:{by}:{x0}:{y0},scale={out_w}:{out_h}:flags=lanczos,setsar=1"
        else:
            bx, by, x0, y0 = _fit_crop_box(crop_w, crop_h, (src_w - crop_w) * 0.5, (src_h - crop_h) * 0.5, src_w, src_h)
            flt = f"crop={bx}:{by}:{x0}:{y0},scale={out_w}:{out_h}:flags=lanczos,setsar=1"
        seg_filters.append((float(sh["s"]), float(sh["e"]), flt))

    if len(seg_filters) == 1:
        single_flt = seg_filters[0][2]
        if not single_flt.startswith("setpts="):
            single_flt = f"setpts=PTS-STARTPTS,{single_flt}"
        return single_flt, out_w, out_h

    n = len(seg_filters)
    parts = [f"setpts=PTS-STARTPTS,split={n}" + "".join(f"[{tag_prefix}i{k}]" for k in range(n))]
    for k, (ss, se, flt) in enumerate(seg_filters):
        end_arg = "" if k == n - 1 else f":end={se:.4f}"
        parts.append(f"[{tag_prefix}i{k}]trim=start={ss:.4f}{end_arg},setpts=PTS-STARTPTS,{flt}[{tag_prefix}s{k}]")
    parts.append("".join(f"[{tag_prefix}s{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0,setsar=1")
    return ";".join(parts), out_w, out_h


def build_hook_segments(
    start_time: float,
    end_time: float,
    peak_time: Optional[float] = None,
    duration: float = 0.0,
    hook_seconds: float = 5.0,
    transcript_segments: Optional[List[Dict]] = None,
) -> List[Tuple[float, float]]:
    """Return [5s climax teaser, full clip] segment pairs when hook_5s is enabled on clips >=10s."""
    s = max(0.0, float(start_time))
    e = max(s + 0.5, float(end_time))
    if duration and duration > 0:
        e = min(duration, e)
    span = e - s
    if span < 10.0:
        return [(round(s, 3), round(e, 3))]

    h_dur = min(hook_seconds, max(2.5, span * 0.25))
    if peak_time is not None and s + 2.0 <= float(peak_time) <= e - 1.5:
        h_s = min(max(s, float(peak_time)), max(s, e - h_dur))
    else:
        h_s = max(s, min(e - h_dur, s + span * 0.62))
    h_e = min(e, h_s + h_dur)

    if transcript_segments:
        in_clip = [
            seg for seg in transcript_segments
            if float(seg.get("end", 0.0)) > s + 0.3 and float(seg.get("start", 0.0)) < e - 0.3
        ]
        if in_clip:
            start_cands = [
                max(s, float(seg["start"]))
                for seg in in_clip
                if h_s - 2.0 <= float(seg["start"]) <= min(e - 2.5, h_s + 1.5)
            ]
            if start_cands:
                h_s = min(start_cands, key=lambda t: abs(t - h_s))
            target_e = min(e, h_s + h_dur)
            end_cands = [
                min(e, float(seg["end"]))
                for seg in in_clip
                if h_s + 2.5 <= float(seg["end"]) <= min(e, h_s + hook_seconds + 1.5)
            ]
            if end_cands:
                h_e = min(end_cands, key=lambda t: abs(t - target_e))
            else:
                h_e = target_e

    h_e = max(h_s + 2.0, min(e, h_e))
    return [(round(h_s, 3), round(h_e, 3)), (round(s, 3), round(e, 3))]


def _crop_box(src_w: int, src_h: int, aspect_ratio: str) -> Tuple[int, int]:
    """Largest crop_w x crop_h that fits inside the source frame at target ratio."""
    target_ratio = _ratio(aspect_ratio)
    if target_ratio < src_w / src_h:
        crop_h = src_h
        crop_w = int(crop_h * target_ratio)
    else:
        crop_w = src_w
        crop_h = int(crop_w / target_ratio)
    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, crop_h - (crop_h % 2))
    return crop_w, crop_h


def _escape_filter_path(path: str) -> str:
    """Escape a filesystem path so it can sit inside an ffmpeg filtergraph value.

    ffmpeg's filter parser treats backslash, colon, quote, comma, brackets and
    semicolon as syntax, so a raw Windows path like C:\\temp\\x.txt tears the
    graph apart. Normalise separators to forward slashes, escape filter tokens,
    and escape single quotes safely for single-quoted av_get_token literals.
    """
    escaped = str(path).replace("\\", "/")
    for char in ("\\", ":", ",", "[", "]", ";"):
        escaped = escaped.replace(char, "\\" + char)
    escaped = escaped.replace("'", "'\\''")
    return f"'{escaped}'"


def _apply_thread_budget(enc_flags: List[str], threads: int) -> List[str]:
    """Replace the encoder's thread count with one worker's share of the CPU budget."""
    flags = list(enc_flags)
    if "-threads" not in flags:
        # hardware encoders size their own pools, so leave those flags untouched
        return flags
    flags[flags.index("-threads") + 1] = str(max(1, threads))
    return flags


def _create_face_detector(cv2_mod, det_w: int, det_h: int) -> Tuple[Optional[str], object]:
    """Create a per-clip face detector, preferring bundled YuNet ONNX with Haar fallback."""
    if os.path.isfile(_YUNET_MODEL_PATH) and hasattr(cv2_mod, "FaceDetectorYN"):
        try:
            detector = cv2_mod.FaceDetectorYN.create(
                _YUNET_MODEL_PATH,
                "",
                (det_w, det_h),
                score_threshold=0.68,
                nms_threshold=0.3,
                top_k=10,
            )
            if detector is not None:
                return "yunet", detector
        except Exception as exc:
            print(f"[clip/local] YuNet init failed ({exc}), falling back to Haar cascade", flush=True)

    try:
        cascade = cv2_mod.CascadeClassifier(
            cv2_mod.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cascade.empty():
            return "haar", cascade
    except Exception as exc:
        print(f"[clip/local] Haar cascade unavailable ({exc})", flush=True)
    return None, None


def _detect_faces_in_frame(
    cv2_mod,
    detector_kind: Optional[str],
    detector: object,
    frame,
    gray,
    det_w: int,
    det_h: int,
    src_w: int,
    src_h: int,
    crop_h: int,
) -> List[Dict]:
    """Detect faces and return source-space targets with detection-space mouth boxes."""
    scale_x = det_w / float(max(1, src_w))
    scale_y = det_h / float(max(1, src_h))
    results: List[Dict] = []

    if detector_kind == "yunet" and detector is not None:
        try:
            detector.setInputSize((det_w, det_h))
            _, raw_faces = detector.detect(frame)
        except Exception:
            raw_faces = None
        if raw_faces is not None and len(raw_faces) > 0:
            for row in raw_faces:
                x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[14]) if len(row) >= 15 else 0.75
                if w < 12.0 or h < 12.0 or score < 0.68:
                    continue
                re_x, re_y = float(row[4]), float(row[5])
                le_x, le_y = float(row[6]), float(row[7])
                nose_x = float(row[8])
                rm_x, rm_y = float(row[10]), float(row[11])
                lm_x, lm_y = float(row[12]), float(row[13])

                bbox_cx = x + 0.5 * w
                eye_mid_x = 0.5 * (re_x + le_x)
                eye_mid_y = 0.5 * (re_y + le_y)
                # Blend landmarks with box center so 3/4 profile turns stay well framed
                cx_det = 0.50 * bbox_cx + 0.30 * nose_x + 0.20 * eye_mid_x
                cx_src = max(0.0, min(float(src_w), cx_det / scale_x))
                eye_y_src = max(0.0, min(float(src_h), eye_mid_y / scale_y))
                # Frame eyes near the upper third (~36% down) when vertical crop slack exists
                cy_src = max(0.0, min(float(src_h), eye_y_src + 0.14 * crop_h))

                mx1 = int(max(0, min(det_w - 1, min(rm_x, lm_x) - 0.18 * w)))
                mx2 = int(max(mx1 + 1, min(det_w, max(rm_x, lm_x) + 0.18 * w)))
                my1 = int(max(0, min(det_h - 1, min(rm_y, lm_y) - 0.12 * h)))
                my2 = int(max(my1 + 1, min(det_h, max(rm_y, lm_y) + 0.20 * h)))
                if mx2 - mx1 < 4 or my2 - my1 < 4:
                    mx1 = int(max(0, x + 0.15 * w))
                    mx2 = int(min(det_w, x + 0.85 * w))
                    my1 = int(max(0, y + 0.60 * h))
                    my2 = int(min(det_h, y + 0.98 * h))

                results.append({
                    "x": x / scale_x,
                    "y": y / scale_y,
                    "w": w / scale_x,
                    "h": h / scale_y,
                    "score": score,
                    "cx": cx_src,
                    "cy": cy_src,
                    "face_cx": max(0.0, min(float(src_w), (x + 0.5 * w) / scale_x)),
                    "face_cy": max(0.0, min(float(src_h), (y + 0.5 * h) / scale_y)),
                    "mouth_box": (mx1, my1, mx2, my2),
                })
        return results

    if detector_kind == "haar" and detector is not None:
        faces = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(24, 24))
        for (x, y, w, h) in faces:
            cx_src = max(0.0, min(float(src_w), (x + 0.5 * w) / scale_x))
            eye_y_src = max(0.0, min(float(src_h), (y + 0.36 * h) / scale_y))
            cy_src = max(0.0, min(float(src_h), eye_y_src + 0.14 * crop_h))
            mx1 = int(max(0, x + 0.15 * w))
            mx2 = int(min(det_w, x + 0.85 * w))
            my1 = int(max(0, y + 0.60 * h))
            my2 = int(min(det_h, y + 0.98 * h))
            results.append({
                "x": x / scale_x,
                "y": y / scale_y,
                "w": w / scale_x,
                "h": h / scale_y,
                "score": 0.75,
                "cx": cx_src,
                "cy": cy_src,
                "face_cx": cx_src,
                "face_cy": max(0.0, min(float(src_h), (y + 0.5 * h) / scale_y)),
                "mouth_box": (mx1, my1, mx2, my2),
            })
    return results


def _is_shot_cut(cv2_mod, np_mod, prev_small, prev_hist, curr_small) -> Tuple[bool, object]:
    """Detect camera cuts using grayscale histogram correlation and mean frame difference."""
    curr_hist = cv2_mod.calcHist([curr_small], [0], None, [32], [0, 256])
    cv2_mod.normalize(curr_hist, curr_hist, alpha=1.0, norm_type=cv2_mod.NORM_L1)
    if prev_small is None or prev_hist is None:
        return False, curr_hist
    corr = float(cv2_mod.compareHist(prev_hist, curr_hist, cv2_mod.HISTCMP_CORREL))
    mean_diff = float(np_mod.mean(cv2_mod.absdiff(prev_small, curr_small)))
    return (corr < 0.65 or mean_diff > 36.0), curr_hist


def _compute_saliency_center(
    cv2_mod, np_mod, small_gray, prev_small_gray, src_w: int, src_h: int
) -> Tuple[float, float]:
    """Compute a center-prioritized edge + motion visual saliency centroid in source space."""
    sh, sw = small_gray.shape[:2]
    gx = cv2_mod.Sobel(small_gray, cv2_mod.CV_32F, 1, 0, ksize=3)
    gy = cv2_mod.Sobel(small_gray, cv2_mod.CV_32F, 0, 1, ksize=3)
    grad = cv2_mod.magnitude(gx, gy)
    g_max = float(np_mod.max(grad))
    energy = (grad / g_max) if g_max > 1e-3 else np_mod.zeros_like(grad)

    if prev_small_gray is not None:
        diff = cv2_mod.absdiff(small_gray, prev_small_gray).astype(np_mod.float32)
        d_max = float(np_mod.max(diff))
        if d_max > 12.0:
            energy = 0.45 * energy + 0.55 * (diff / d_max)

    xs = np_mod.linspace(-1.0, 1.0, sw, dtype=np_mod.float32)
    ys = np_mod.linspace(-1.0, 1.0, sh, dtype=np_mod.float32)
    prior_x = np_mod.exp(-0.5 * (xs / 0.72) ** 2)
    prior_y = np_mod.exp(-0.5 * (ys / 0.72) ** 2)
    weight = energy * (prior_y[:, None] * prior_x[None, :])
    total = float(np_mod.sum(weight))
    if total < 1e-3:
        return src_w * 0.5, src_h * 0.5

    x_coords = np_mod.arange(sw, dtype=np_mod.float32) + 0.5
    y_coords = np_mod.arange(sh, dtype=np_mod.float32) + 0.5
    cx_small = float(np_mod.sum(weight * x_coords[None, :]) / total)
    cy_small = float(np_mod.sum(weight * y_coords[:, None]) / total)
    return (cx_small / sw) * src_w, (cy_small / sh) * src_h


def _iter_sampled_frames(
    cv2_mod,
    np_mod,
    in_path: str,
    start_time: float,
    end_time: float,
    det_w: int,
    det_h: int,
    sample_fps: float,
    fps: float,
) -> Iterator:
    """Decode sampled downscaled BGR frames via FFmpeg pipe, with cv2.VideoCapture fallback."""
    clip_dur = max(0.1, end_time - start_time)
    max_samples = max(2, int(math.ceil(clip_dur * sample_fps)) + 8)
    frame_bytes = det_w * det_h * 3
    yielded = 0

    if os.path.isfile(in_path):
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{max(0.0, start_time):.3f}",
            "-i", in_path,
            "-t", f"{clip_dur:.3f}",
            "-vf", f"setpts=PTS-STARTPTS,fps={sample_fps:.3f},scale={det_w}:{det_h}:flags=fast_bilinear",
            "-pix_fmt", "bgr24",
            "-f", "rawvideo",
            "pipe:1",
        ]
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert proc.stdout is not None
            while yielded < max_samples:
                buf = bytearray()
                while len(buf) < frame_bytes:
                    chunk = proc.stdout.read(frame_bytes - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) < frame_bytes:
                    break
                frame = np_mod.frombuffer(buf, dtype=np_mod.uint8).reshape((det_h, det_w, 3)).copy()
                yielded += 1
                yield frame
        except Exception:
            pass
        finally:
            if proc is not None:
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    if yielded > 0:
        return

    # Fallback to cv2.VideoCapture when FFmpeg pipe cannot decode (e.g. unit-test stubs)
    cap = cv2_mod.VideoCapture(in_path)
    if not cap.isOpened():
        return
    try:
        target_ms = max(0.0, start_time * 1000.0)
        cap.set(cv2_mod.CAP_PROP_POS_MSEC, target_ms)
        for _ in range(300):
            if cap.get(cv2_mod.CAP_PROP_POS_MSEC) >= target_ms:
                break
            if not cap.grab():
                break
        safe_fps = fps if fps and fps > 0 else 30.0
        step = max(1, int(round(safe_fps / max(0.5, sample_fps))))
        total_frames = int(max(1.0, clip_dur * safe_fps))
        fidx = 0
        while fidx < total_frames and yielded < max_samples:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if fidx % step == 0:
                if frame.shape[1] != det_w or frame.shape[0] != det_h:
                    frame = cv2_mod.resize(frame, (det_w, det_h), interpolation=cv2_mod.INTER_LINEAR)
                yielded += 1
                yield frame
            fidx += 1
    finally:
        cap.release()


def _resolve_shot_targets(
    shot_samples: List[Dict], src_w: int, src_h: int, sample_fps: float
) -> List[Tuple[float, float]]:
    """Select active target (cx, cy) per sample within a single shot with speaker hysteresis."""
    if not shot_samples:
        return []
    default_center = (src_w * 0.5, src_h * 0.5)
    hold_limit = max(2, int(round(1.5 * sample_fps)))
    lock_dist = 0.18 * src_w

    locked_center: Optional[Tuple[float, float]] = None
    challenger_center: Optional[Tuple[float, float]] = None
    challenger_streak = 0
    miss_streak = 0
    raw_targets: List[Optional[Tuple[float, float]]] = []
    first_face_target: Optional[Tuple[float, float]] = None

    for sample in shot_samples:
        faces = sample["faces"]
        saliency = sample["saliency"]

        if faces:
            max_area = max(max(1.0, f["w"] * f["h"]) for f in faces)
            scored = []
            for f in faces:
                area_norm = max(1.0, f["w"] * f["h"]) / max_area
                center_bias = 1.0 - 0.15 * min(1.0, abs(f["cx"] - src_w * 0.5) / max(1.0, src_w * 0.5))
                mouth_motion = min(1.5, max(0.0, float(f.get("mouth_motion", 0.0))))
                rank_score = float(f["score"]) * (0.55 + 0.45 * area_norm) * center_bias * (1.0 + 0.55 * mouth_motion)
                scored.append((rank_score, f))
            scored.sort(key=lambda item: item[0], reverse=True)

            chosen = None
            if locked_center is not None:
                locked_pair = None
                best_dist = lock_dist
                for sc, f in scored:
                    d = math.hypot(f["cx"] - locked_center[0], f["cy"] - locked_center[1])
                    if d < best_dist:
                        best_dist = d
                        locked_pair = (sc, f)

                if locked_pair is not None:
                    locked_sc, locked_f = locked_pair
                    other = next(((sc, f) for sc, f in scored if f is not locked_f), None)
                    if other is not None and other[0] > locked_sc * 1.35:
                        oth_f = other[1]
                        if challenger_center is not None and math.hypot(
                            oth_f["cx"] - challenger_center[0], oth_f["cy"] - challenger_center[1]
                        ) < lock_dist:
                            challenger_streak += 1
                        else:
                            challenger_center = (oth_f["cx"], oth_f["cy"])
                            challenger_streak = 1
                        if challenger_streak >= 3:
                            chosen = oth_f
                            challenger_center = None
                            challenger_streak = 0
                        else:
                            chosen = locked_f
                    else:
                        chosen = locked_f
                        challenger_center = None
                        challenger_streak = 0
                else:
                    # Locked face briefly missing: require 2 consecutive misses (~0.33s) before switching to a faraway face
                    top_sc, top_f = scored[0]
                    if miss_streak >= 2:
                        chosen = top_f
                        challenger_center = None
                        challenger_streak = 0
            else:
                chosen = scored[0][1]

            if chosen is not None:
                miss_streak = 0
                locked_center = (chosen["cx"], chosen["cy"])
                if first_face_target is None:
                    first_face_target = locked_center
                raw_targets.append(locked_center)
                continue

        # No face selected on this sample
        miss_streak += 1
        challenger_center = None
        challenger_streak = 0
        if locked_center is not None and miss_streak <= hold_limit:
            raw_targets.append(locked_center)
        else:
            raw_targets.append(None if first_face_target is None else saliency)

    # Backfill leading samples in a shot where a face appears shortly after the cut
    resolved: List[Tuple[float, float]] = []
    for idx, t in enumerate(raw_targets):
        if t is not None:
            resolved.append(t)
        elif first_face_target is not None:
            resolved.append(first_face_target)
        else:
            resolved.append(shot_samples[idx].get("saliency") or default_center)
    return resolved


def _sorted_quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _soft_pull_deadzone_pass(
    pts: List[Tuple[float, float]], dz_x: float, dz_y: float
) -> List[Tuple[float, float]]:
    """Continuous soft-pull deadzone: moves smoothly past margin with zero hard-step teleport."""
    if not pts:
        return []
    ax, ay = pts[0]
    out: List[Tuple[float, float]] = [(ax, ay)]
    for tx, ty in pts[1:]:
        dx = tx - ax
        if abs(dx) > dz_x:
            ax += (dx - dz_x) if dx > 0.0 else (dx + dz_x)
        dy = ty - ay
        if abs(dy) > dz_y:
            ay += (dy - dz_y) if dy > 0.0 else (dy + dz_y)
        out.append((ax, ay))
    return out


def _gaussian_smooth_pass(
    pts: List[Tuple[float, float]], sigma: float, radius: int
) -> List[Tuple[float, float]]:
    """Single endpoint-anchored zero-phase Gaussian smoothing pass."""
    n = len(pts)
    out: List[Tuple[float, float]] = []
    for i in range(n):
        eff_r = min(radius, i, n - 1 - i)
        if eff_r <= 0:
            out.append(pts[i])
            continue
        gx = 0.0
        gy = 0.0
        w_sum = 0.0
        for k in range(-eff_r, eff_r + 1):
            w = math.exp(-0.5 * (k / sigma) ** 2)
            gx += pts[i + k][0] * w
            gy += pts[i + k][1] * w
            w_sum += w
        out.append((gx / w_sum, gy / w_sum))
    return out


def _smooth_shot_trajectory(
    targets: List[Tuple[float, float]], crop_w: int, crop_h: int, sample_fps: float
) -> List[Tuple[float, float]]:
    """Stabilize a single shot's trajectory with Safe-Zone Tripod-Lock or gimbal-smooth pan."""
    n = len(targets)
    if n <= 1:
        return list(targets)

    # 1. Median filter (5-sample when long enough, else 3-sample) kills 1-2 frame false face jumps
    half_win = 2 if n >= 7 else 1
    med: List[Tuple[float, float]] = []
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        xs = sorted(targets[j][0] for j in range(lo, hi))
        ys = sorted(targets[j][1] for j in range(lo, hi))
        med.append((xs[len(xs) // 2], ys[len(ys) // 2]))

    # 2. Safe-Zone Tripod-Lock: lock 100% static for seated/low-drift speakers so camera never hunts
    xs_all = sorted(p[0] for p in med)
    ys_all = sorted(p[1] for p in med)
    p05_x, p50_x, p95_x = (
        _sorted_quantile(xs_all, 0.05),
        _sorted_quantile(xs_all, 0.50),
        _sorted_quantile(xs_all, 0.95),
    )
    p05_y, p50_y, p95_y = (
        _sorted_quantile(ys_all, 0.05),
        _sorted_quantile(ys_all, 0.50),
        _sorted_quantile(ys_all, 0.95),
    )
    spread_x = p95_x - p05_x
    spread_y = p95_y - p05_y
    max_dev_x = max(abs(p95_x - p50_x), abs(p50_x - p05_x))
    max_dev_y = max(abs(p95_y - p50_y), abs(p50_y - p05_y))
    in_tight_spread = spread_x < 0.24 * crop_w and spread_y < 0.24 * crop_h
    in_safe_zone = (
        max_dev_x < 0.20 * crop_w
        and max_dev_y < 0.20 * crop_h
        and spread_x < 0.32 * crop_w
        and spread_y < 0.32 * crop_h
    )
    if in_tight_spread or in_safe_zone:
        return [(p50_x, p50_y)] * n

    # 3. Moving subject: zero-phase continuous soft-pull deadzone (no hard-step teleport, no phase lag),
    #    tapered cleanly onto med[0] and med[-1] at shot endpoints.
    deadzone_x = 0.08 * crop_w
    deadzone_y = 0.08 * crop_h
    fwd = _soft_pull_deadzone_pass(med, deadzone_x, deadzone_y)
    bwd = list(reversed(_soft_pull_deadzone_pass(list(reversed(med)), deadzone_x, deadzone_y)))
    stabilized: List[Tuple[float, float]] = [
        (0.5 * (fx + bx), 0.5 * (fy + by)) for (fx, fy), (bx, by) in zip(fwd, bwd)
    ]
    stabilized[0] = med[0]
    stabilized[-1] = med[-1]

    # 4. Double-pass endpoint-anchored zero-phase Gaussian smoothing for C2-smooth fluid pan
    sigma = max(1.1, sample_fps * 0.45)
    radius = max(2, int(round(sigma * 2.2)))
    gauss = _gaussian_smooth_pass(stabilized, sigma, radius)
    gauss = _gaussian_smooth_pass(gauss, sigma, radius)

    # 5. Gentle velocity + acceleration clamp (no sudden slams, no overshoot)
    max_step_x = max(2.0, (0.48 * crop_w) / max(1.0, sample_fps))
    max_step_y = max(2.0, (0.48 * crop_h) / max(1.0, sample_fps))
    max_accel_x = max(1.5, max_step_x * 0.60)
    max_accel_y = max(1.5, max_step_y * 0.60)

    cam_x, cam_y = gauss[0]
    vx, vy = 0.0, 0.0
    smoothed: List[Tuple[float, float]] = [(cam_x, cam_y)]
    for tx, ty in gauss[1:]:
        dx = tx - cam_x
        dy = ty - cam_y
        want_vx = max(-max_step_x, min(max_step_x, dx))
        want_vy = max(-max_step_y, min(max_step_y, dy))
        vx += max(-max_accel_x, min(max_accel_x, want_vx - vx))
        vy += max(-max_accel_y, min(max_accel_y, want_vy - vy))
        # Prevent overshoot or reverse drift against target direction
        if dx >= 0.0:
            vx = max(0.0, min(dx, vx))
        else:
            vx = min(0.0, max(dx, vx))
        if dy >= 0.0:
            vy = max(0.0, min(dy, vy))
        else:
            vy = min(0.0, max(dy, vy))
        cam_x += vx
        cam_y += vy
        smoothed.append((cam_x, cam_y))
    return smoothed


def _merge_micro_shots(
    raw_shots: List[List[Tuple[int, Dict]]],
    shot_start_frames: List[int],
    total_frames: int,
    safe_fps: float,
    min_shot_seconds: float = 0.45,
) -> Tuple[List[List[Tuple[int, Dict]]], List[Tuple[int, int]]]:
    """Drop/absorb transient micro-shots (<0.45s) into neighboring shots so cuts never glitch or flash."""
    if not raw_shots:
        return [], []
    n = len(raw_shots)
    spans: List[List[int]] = []
    for i in range(n):
        sf = 0 if i == 0 else max(0, min(total_frames, int(shot_start_frames[i])))
        spans.append([sf, total_frames])
    for i in range(n - 1):
        boundary = max(spans[i][0] + 1, spans[i + 1][0])
        spans[i][1] = boundary
        spans[i + 1][0] = boundary

    items: List[Tuple[List[Tuple[int, Dict]], int, int]] = [
        (raw_shots[i], spans[i][0], spans[i][1]) for i in range(n)
    ]
    min_frames = max(2, int(round(min_shot_seconds * max(1.0, safe_fps))))

    while len(items) > 1:
        micro_idx = next(
            (idx for idx, (_, sf, ef) in enumerate(items) if (ef - sf) < min_frames),
            None,
        )
        if micro_idx is None:
            break
        _, m_sf, m_ef = items[micro_idx]
        if micro_idx == 0:
            nxt_shot, _, nxt_ef = items[1]
            items[1] = (nxt_shot, m_sf, nxt_ef)
            items.pop(0)
        elif micro_idx == len(items) - 1:
            prv_shot, prv_sf, _ = items[-2]
            items[-2] = (prv_shot, prv_sf, m_ef)
            items.pop(-1)
        else:
            prv_shot, prv_sf, prv_ef = items[micro_idx - 1]
            nxt_shot, nxt_sf, nxt_ef = items[micro_idx + 1]
            if (prv_ef - prv_sf) >= (nxt_ef - nxt_sf):
                items[micro_idx - 1] = (prv_shot, prv_sf, m_ef)
            else:
                items[micro_idx + 1] = (nxt_shot, m_sf, nxt_ef)
            items.pop(micro_idx)

    merged_shots = [shot for shot, _, _ in items]
    merged_spans = [(sf, ef) for _, sf, ef in items]
    return merged_shots, merged_spans


def _is_small_pip_screencast(
    all_norm_samples: List[Tuple[int, List[Dict]]],
    frames_kept: List[Tuple[int, object]],
    cv2_mod,
    np_mod,
) -> bool:
    """Detect landscape screencasts with a small stationary corner/side webcam PiP box (<42% w & h)."""
    if len(all_norm_samples) < 4:
        return False
    fc = _detect_stationary_facecam(all_norm_samples, frames_kept, cv2_mod, np_mod)
    if not fc:
        return False

    # Reject multi-speaker podcasts where another large face appears outside the stationary cluster
    other_dom_frames = 0
    for _, faces in all_norm_samples:
        if any(
            float(f.get("nh", 0.0)) >= 0.14
            and (abs(f["nx"] - fc["cx"]) > 0.12 or abs(f["ny"] - fc["cy"]) > 0.14)
            for f in faces
        ):
            other_dom_frames += 1
    if other_dom_frames > max(1, int(len(all_norm_samples) * 0.15)):
        return False

    cx, cy, fh = float(fc["cx"]), float(fc["cy"]), float(fc["h"])
    off_center = cx < 0.32 or cx > 0.68 or cy < 0.28 or cy > 0.68
    rect = fc.get("rect")
    if rect and len(rect) == 4:
        bw = float(rect[2]) - float(rect[0])
        bh = float(rect[3]) - float(rect[1])
        if bw < 0.42 and bh < 0.42 and fh < 0.18 and off_center:
            return True

    # Borderless / circular PiP webcam bubble pinned tightly in a corner (never a full-body stage speaker near top-center)
    in_corner = (cx < 0.26 or cx > 0.74) and (cy < 0.28 or cy > 0.72)
    if in_corner and fh < 0.14:
        return True
    return False


def _expand_shots_to_frame_origins(
    shots: List[List[Tuple[int, Tuple[float, float]]]],
    src_w: int,
    src_h: int,
    crop_w: int,
    crop_h: int,
    total_frames: int,
    sample_fps: float,
    fps: float,
    shot_frame_spans: Optional[List[Tuple[int, int]]] = None,
    float_out: Optional[List[Tuple[float, float]]] = None,
) -> List[Tuple[int, int]]:
    """Expand per-shot smoothed samples to per-frame crop origins, snapping cleanly on shot cuts."""
    max_x0 = max(0, src_w - crop_w)
    max_y0 = max(0, src_h - crop_h)
    safe_fps = fps if fps and fps > 0 else 30.0
    frame_scale = safe_fps / max(0.5, sample_fps)

    def to_float_origin(pt: Tuple[float, float]) -> Tuple[float, float]:
        fx0 = max(0.0, min(float(max_x0), pt[0] - crop_w * 0.5))
        fy0 = max(0.0, min(float(max_y0), pt[1] - crop_h * 0.5))
        return (fx0, fy0)

    def to_origin(fpt: Tuple[float, float]) -> Tuple[int, int]:
        x0 = max(0, min(max_x0, int(round(fpt[0]))))
        y0 = max(0, min(max_y0, int(round(fpt[1]))))
        return (x0, y0)

    if not shots:
        default_pt = (max_x0 // 2, max_y0 // 2)
        if float_out is not None:
            float_out.extend([(float(default_pt[0]), float(default_pt[1]))] * max(1, total_frames))
        return [default_pt] * max(1, total_frames)

    # Map each shot to its [start_frame, end_frame) span so cuts snap instantaneously
    shot_spans: List[Tuple[int, int, List[Tuple[int, Tuple[float, float]]]]] = []
    if shot_frame_spans and len(shot_frame_spans) == len(shots):
        for (sf, ef), shot in zip(shot_frame_spans, shots):
            if shot:
                shot_spans.append((sf, ef, shot))
    else:
        for idx, shot in enumerate(shots):
            if not shot:
                continue
            start_f = 0 if idx == 0 else int(round(shot[0][0] * frame_scale))
            shot_spans.append((start_f, total_frames, shot))

        for idx in range(len(shot_spans) - 1):
            sf, _, shot = shot_spans[idx]
            next_sf, next_ef, next_shot = shot_spans[idx + 1]
            boundary = max(sf + 1, next_sf)
            shot_spans[idx] = (sf, boundary, shot)
            shot_spans[idx + 1] = (boundary, next_ef, next_shot)

    origins: List[Tuple[int, int]] = []
    float_origins: List[Tuple[float, float]] = []
    for sf, ef, shot in shot_spans:
        if sf >= total_frames:
            break
        ef = min(total_frames, ef)
        sample_frames = [int(round(s_idx * frame_scale)) for s_idx, _ in shot]
        sample_pts = [pt for _, pt in shot]
        for f in range(sf, ef):
            if f <= sample_frames[0]:
                pt = sample_pts[0]
            elif f >= sample_frames[-1]:
                pt = sample_pts[-1]
            else:
                pt = sample_pts[-1]
                for j in range(len(sample_frames) - 1):
                    a, b = sample_frames[j], sample_frames[j + 1]
                    if a <= f <= b:
                        t = (f - a) / float(b - a) if b != a else 0.0
                        ax, ay = sample_pts[j]
                        bx, by = sample_pts[j + 1]
                        pt = (ax + (bx - ax) * t, ay + (by - ay) * t)
                        break
            fpt = to_float_origin(pt)
            float_origins.append(fpt)
            origins.append(to_origin(fpt))

    if not origins:
        default_pt = (max_x0 // 2, max_y0 // 2)
        origins.append(default_pt)
        float_origins.append((float(default_pt[0]), float(default_pt[1])))
    while len(origins) < max(1, total_frames):
        origins.append(origins[-1])
        float_origins.append(float_origins[-1])
    target_n = max(1, total_frames)
    if float_out is not None:
        float_out.extend(float_origins[:target_n])
    return origins[:target_n]


def _sample_face_track(
    in_path: str, src_w: int, src_h: int, crop_w: int, crop_h: int, start_time: float, end_time: float, fps: float
) -> Tuple[List[Tuple[int, int]], float, int]:
    """Track active speaker/subject across shots and return (origins, dominant_face_ratio, sampled_frames)."""
    _FACE_TRACK_TLS.float_origins = None
    _FACE_TRACK_TLS.is_pip_screencast = False
    static_origin = (
        max(0, (src_w - crop_w) // 2),
        max(0, (src_h - crop_h) // 2),
    )
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as e:
        print(f"[clip/local] face detect unavailable ({e}), using static center crop", flush=True)
        return [static_origin], 1.0, 0

    det_w = min(480, max(160, src_w - (src_w % 2)))
    det_h = max(90, int(round(src_h * (det_w / float(max(1, src_w))))))
    det_h = max(2, det_h - (det_h % 2))

    detector_kind, detector = _create_face_detector(cv2, det_w, det_h)
    if detector_kind is None:
        print("[clip/local] no face detector available, using static center crop", flush=True)
        return [static_origin], 1.0, 0

    sample_fps = FACE_TRACK_SAMPLE_FPS
    safe_fps = fps if fps and fps > 0 else 30.0
    total_frames = int(max(1.0, round((end_time - start_time) * safe_fps)))
    frame_scale = safe_fps / max(0.5, sample_fps)

    raw_shots: List[List[Tuple[int, Dict]]] = []
    shot_start_frames: List[int] = [0]
    current_shot: List[Tuple[int, Dict]] = []
    prev_gray = None
    prev_small = None
    prev_hist = None
    sampled_frames = 0
    dominant_face_frames = 0
    min_dom_face_h = max(24.0, src_h * 0.085)

    all_norm_samples: List[Tuple[int, List[Dict]]] = []
    frames_kept: List[Tuple[int, object]] = []
    est_samples = max(1, int(round((end_time - start_time) * sample_fps)))
    keep_every = max(1, est_samples // 10)

    for s_idx, frame in enumerate(
        _iter_sampled_frames(cv2, np, in_path, start_time, end_time, det_w, det_h, sample_fps, safe_fps)
    ):
        sampled_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        is_cut, curr_hist = _is_shot_cut(cv2, np, prev_small, prev_hist, small)
        if is_cut and current_shot:
            prev_s_idx = current_shot[-1][0]
            raw_shots.append(current_shot)
            refined_t = _refine_shot_cut_time(
                in_path, cv2, np, start_time, prev_s_idx, s_idx, sample_fps, det_w, det_h, safe_fps
            )
            if refined_t is not None:
                cut_frame = max(1, min(total_frames - 1, int(round(refined_t * safe_fps))))
            else:
                cut_frame = max(1, min(total_frames - 1, int(round(s_idx * frame_scale))))
            shot_start_frames.append(cut_frame)
            current_shot = []
            prev_gray = None
            prev_small = None

        faces = _detect_faces_in_frame(
            cv2, detector_kind, detector, frame, gray, det_w, det_h, src_w, src_h, crop_h
        )
        if any(float(f.get("h", 0.0)) >= min_dom_face_h for f in faces):
            dominant_face_frames += 1
        if src_w > src_h:
            norm_faces = [
                {
                    "nx": float(f.get("face_cx", f["cx"])) / float(max(1, src_w)),
                    "ny": float(f.get("face_cy", f["cy"])) / float(max(1, src_h)),
                    "nw": float(f["w"]) / float(max(1, src_w)),
                    "nh": float(f["h"]) / float(max(1, src_h)),
                }
                for f in faces
            ]
            all_norm_samples.append((s_idx, norm_faces))
            if s_idx % keep_every == 0 and len(frames_kept) < 12:
                frames_kept.append((s_idx, frame))

        if faces and prev_gray is not None:
            for f in faces:
                mx1, my1, mx2, my2 = f["mouth_box"]
                if mx2 > mx1 and my2 > my1:
                    roi_diff = cv2.absdiff(gray[my1:my2, mx1:mx2], prev_gray[my1:my2, mx1:mx2])
                    f["mouth_motion"] = float(np.mean(roi_diff)) / 25.0
                else:
                    f["mouth_motion"] = 0.0

        saliency = _compute_saliency_center(cv2, np, small, prev_small, src_w, src_h)
        current_shot.append((s_idx, {"faces": faces, "saliency": saliency}))
        prev_gray = gray
        prev_small = small
        prev_hist = curr_hist

    if current_shot:
        raw_shots.append(current_shot)

    if not raw_shots:
        return [static_origin], 1.0, 0

    if src_w > src_h and dominant_face_frames > 0:
        try:
            _FACE_TRACK_TLS.is_pip_screencast = _is_small_pip_screencast(
                all_norm_samples, frames_kept, cv2, np
            )
        except Exception:
            _FACE_TRACK_TLS.is_pip_screencast = False

    merged_shots, merged_spans = _merge_micro_shots(
        raw_shots, shot_start_frames[: len(raw_shots)], total_frames, safe_fps, min_shot_seconds=0.45
    )

    smoothed_shots: List[List[Tuple[int, Tuple[float, float]]]] = []
    for shot in merged_shots:
        s_indices = [idx for idx, _ in shot]
        s_data = [data for _, data in shot]
        targets = _resolve_shot_targets(s_data, src_w, src_h, sample_fps)
        smoothed = _smooth_shot_trajectory(targets, crop_w, crop_h, sample_fps)
        smoothed_shots.append(list(zip(s_indices, smoothed)))

    float_origins: List[Tuple[float, float]] = []
    origins = _expand_shots_to_frame_origins(
        smoothed_shots,
        src_w,
        src_h,
        crop_w,
        crop_h,
        total_frames,
        sample_fps,
        safe_fps,
        shot_frame_spans=merged_spans,
        float_out=float_origins,
    )
    _FACE_TRACK_TLS.float_origins = float_origins
    face_ratio = dominant_face_frames / float(max(1, sampled_frames))
    return origins, face_ratio, sampled_frames


_FACE_TRACK_TLS = threading.local()


def _sample_face_centers(
    in_path: str, src_w: int, src_h: int, crop_w: int, crop_h: int, start_time: float, end_time: float, fps: float
) -> List[Tuple[int, int]]:
    """Track active speaker/subject across shots using YuNet + Tripod-Lock / zero-phase smoothing."""
    origins, face_ratio, sampled = _sample_face_track(
        in_path, src_w, src_h, crop_w, crop_h, start_time, end_time, fps
    )
    _FACE_TRACK_TLS.meta = (face_ratio, sampled)
    return origins


_DETECTED_ENCODER_FLAGS: Optional[List[str]] = None
_ENCODER_LOCK = threading.Lock()


def _downgrade_to_software_encoder() -> List[str]:
    """Permanently switch cached encoder to libx264 after a hardware hang/failure."""
    global _DETECTED_ENCODER_FLAGS
    with _ENCODER_LOCK:
        _DETECTED_ENCODER_FLAGS = list(_SOFTWARE_ENCODER_FLAGS)
        return _DETECTED_ENCODER_FLAGS


def _get_encoder_flags() -> List[str]:
    global _DETECTED_ENCODER_FLAGS
    with _ENCODER_LOCK:
        if _DETECTED_ENCODER_FLAGS is not None:
            return _DETECTED_ENCODER_FLAGS

    # Probe each candidate with its exact quality/rate-control + bitrate guardrail flags so unsupported
    # driver modes fall through cleanly instead of encoding blurry defaults or failing mid-clip.
    for label, flags in _HARDWARE_ENCODER_CANDIDATES:
        probe_flags = _with_bitrate_guardrail(flags, fps=30.0)
        try:
            res = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", "testsrc=duration=0.1:size=640x360:rate=30",
                    *probe_flags,
                    "-pix_fmt", "yuv420p",
                    "-f", "null", "-",
                ],
                capture_output=True, text=True, timeout=4,
            )
            if res.returncode == 0:
                print(f"[clip/local] Using {label}", flush=True)
                with _ENCODER_LOCK:
                    _DETECTED_ENCODER_FLAGS = list(flags)
                    return _DETECTED_ENCODER_FLAGS
        except Exception:
            pass

    with _ENCODER_LOCK:
        _DETECTED_ENCODER_FLAGS = list(_SOFTWARE_ENCODER_FLAGS)
        return _DETECTED_ENCODER_FLAGS


def _is_hardware_encoder_error(err_text: str) -> bool:
    """True when an ffmpeg failure looks like a GPU/driver encoder error rather than an input or timeout issue."""
    low = str(err_text or "").lower()
    if any(tok in low for tok in ("no such file", "invalid data found", "permission denied", "invalid argument")):
        return False
    if "timed out" in low:
        return False
    return True


def _resolve_segment_crop_vf(
    source_path: str,
    src_w: int,
    src_h: int,
    fps: float,
    aspect_ratio: str,
    ss: float,
    se: float,
    *,
    use_face_detect: bool,
) -> Tuple[str, int, int]:
    """Resolve static tracked median crop for one segment inside a single-pass multi-segment encode."""
    crop_w, crop_h = _crop_box(src_w, src_h, aspect_ratio)
    if aspect_ratio in ("16:9", "original"):
        return "", src_w, src_h
    if use_face_detect:
        centers = _sample_face_centers(source_path, src_w, src_h, crop_w, crop_h, ss, se, fps)
        if centers:
            xs = sorted(c[0] for c in centers)
            ys = sorted(c[1] for c in centers)
            mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
            return f"crop={crop_w}:{crop_h}:{mx}:{my},setsar=1", crop_w, crop_h
    x0 = max(0, (src_w - crop_w) // 2)
    y0 = max(0, (src_h - crop_h) // 2)
    return f"crop={crop_w}:{crop_h}:{x0}:{y0},setsar=1", crop_w, crop_h


def _encode_multi_segment(
    source_path: str,
    segments: List[Tuple[float, float]],
    vf: str,
    enc_flags: List[str],
    out_path: str,
    cues: Optional[List[Dict]],
    frame_w: int,
    frame_h: int,
    worker_threads: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    per_segment_vfs: Optional[List[str]] = None,
    segment_sources: Optional[List[Tuple[str, float, float]]] = None,
    fps: float = 30.0,
) -> None:
    """Stitch multiple source time spans + per-clip framing + optional cues in one FFmpeg encode pass."""
    seg_entries = segment_sources or [(source_path, ss, se) for ss, se in segments]
    unique_paths = {p for p, _, _ in seg_entries}
    has_audio = all(_probe_has_audio(p) for p in unique_paths)
    total_dur = sum(max(0.2, se - ss) for _, ss, se in seg_entries)
    clip_timeout = max(90.0, total_dur * 2.5 + 30.0)

    input_args: List[str] = []
    pre_parts: List[str] = []
    concat_inputs: List[str] = []
    n = len(seg_entries)
    for k, (seg_path, ss, se) in enumerate(seg_entries):
        d = max(0.2, se - ss)
        input_args.extend(["-ss", f"{ss:.3f}", "-i", seg_path])
        seg_vf = per_segment_vfs[k] if per_segment_vfs and k < len(per_segment_vfs) else ""
        if seg_vf:
            pre_parts.append(
                f"[{k}:v]setpts=PTS-STARTPTS,trim=duration={d:.3f},setpts=PTS-STARTPTS,"
                f"{seg_vf},setsar=1,format=yuv420p[sv{k}]"
            )
        else:
            pre_parts.append(
                f"[{k}:v]setpts=PTS-STARTPTS,trim=duration={d:.3f},setpts=PTS-STARTPTS,"
                f"setsar=1,format=yuv420p[sv{k}]"
            )
        if has_audio:
            af = [
                "asetpts=PTS-STARTPTS",
                f"atrim=duration={d:.3f}",
                "asetpts=PTS-STARTPTS",
                "aresample=async=1:first_pts=0",
                "aformat=sample_rates=48000:channel_layouts=stereo",
            ]
            if d > 0.08:
                if k > 0:
                    af.append("afade=t=in:st=0:d=0.02")
                if k < n - 1:
                    af.append(f"afade=t=out:st={max(0.0, d - 0.02):.3f}:d=0.02")
            pre_parts.append(f"[{k}:a:0]{','.join(af)}[sa{k}]")
            concat_inputs.append(f"[sv{k}][sa{k}]")
        else:
            concat_inputs.append(f"[sv{k}]")

    if has_audio:
        base_graph = ";".join(pre_parts) + ";" + "".join(concat_inputs) + f"concat=n={n}:v=1:a=1[cv0][ca0]"
    else:
        base_graph = ";".join(pre_parts) + ";" + "".join(concat_inputs) + f"concat=n={n}:v=1:a=0[cv0]"

    if vf and not per_segment_vfs:
        v_chain = f"[cv0]{vf}[cv1]"
        full_v_prefix = f"{base_graph};{v_chain}"
        v_out_label = "[cv1]"
    else:
        full_v_prefix = base_graph
        v_out_label = "[cv0]"

    def _run_with(flags: List[str], threads_override: Optional[int] = None) -> None:
        t_budget = threads_override if threads_override is not None else worker_threads
        capped_flags = _with_bitrate_guardrail(flags, fps=fps)
        resolved_flags = _apply_thread_budget(capped_flags, t_budget) if t_budget else capped_flags
        audio_map = ["-map", "[ca0]", "-c:a", "aac", "-b:a", "128k"] if has_audio else ["-an"]
        tail = [
            *resolved_flags, *audio_map,
            "-pix_fmt", "yuv420p",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", out_path,
        ]
        if not cues:
            _run_ffmpeg(
                ["ffmpeg", "-y", "-loglevel", "error", *input_args, "-filter_complex", full_v_prefix,
                 "-map", v_out_label, *tail],
                timeout=clip_timeout, cancel_event=cancel_event,
            )
            return

        with tempfile.TemporaryDirectory() as tmp:
            rendered = render_cues(cues, frame_w, frame_h, tmp)
            if not rendered:
                _run_ffmpeg(
                    ["ffmpeg", "-y", "-loglevel", "error", *input_args, "-filter_complex", full_v_prefix,
                     "-map", v_out_label, *tail],
                    timeout=clip_timeout, cancel_event=cancel_event,
                )
                return
            extra_inputs: List[str] = []
            graph_parts = [full_v_prefix]
            cur_v = v_out_label.strip("[]")
            for idx_c, (cs, ce, png) in enumerate(rendered, start=n):
                extra_inputs.extend(["-i", png])
                nxt_v = f"ov{idx_c}"
                graph_parts.append(
                    f"[{cur_v}][{idx_c}:v]overlay=x=(W-w)/2:y=H*0.86-h:"
                    f"enable='between(t,{cs:.3f},{ce:.3f})'[{nxt_v}]"
                )
                cur_v = nxt_v
            graph_str = ";".join(graph_parts)
            cmd = ["ffmpeg", "-y", "-loglevel", "error", *input_args, *extra_inputs]
            if len(rendered) > MAX_INLINE_OVERLAY_SCREENS:
                script_path = os.path.join(tmp, "filtergraph.txt")
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(graph_str)
                cmd.extend(["-filter_complex_script", script_path])
            else:
                cmd.extend(["-filter_complex", graph_str])
            cmd.extend(["-map", f"[{cur_v}]", *tail])
            _run_ffmpeg(cmd, timeout=clip_timeout, cancel_event=cancel_event)

    try:
        _run_with(enc_flags)
    except Exception as exc:
        if (cancel_event is not None and cancel_event.is_set()) or str(exc) == "CANCELLED_BY_USER":
            raise
        if not _is_hardware_encoder(enc_flags):
            raise
        print(f"[clip/local] hardware encode failed ({exc}), switching to libx264", flush=True)
        if _is_hardware_encoder_error(str(exc)):
            _downgrade_to_software_encoder()
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        fallback_threads = worker_threads or max(1, (os.cpu_count() or 4) // 2)
        _run_with(_SOFTWARE_ENCODER_FLAGS, threads_override=fallback_threads)


_AUDIO_STREAM_CACHE: Dict[Tuple[str, float], bool] = {}


def _probe_has_audio(path: str) -> bool:
    """Return True when media file contains at least one audio stream (cached per path/mtime)."""
    if not path or not os.path.isfile(path):
        return False
    try:
        key = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return False
    if key in _AUDIO_STREAM_CACHE:
        return _AUDIO_STREAM_CACHE[key]
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", path,
            ],
            capture_output=True, text=True, timeout=6, check=False,
        )
        has_a = bool(out.returncode == 0 and "audio" in (out.stdout or "").lower())
    except Exception:
        return True
    _AUDIO_STREAM_CACHE[key] = has_a
    return has_a


def _probe_has_video(path: str) -> bool:
    """Return True when media file contains a valid non-empty video stream."""
    if not path or not os.path.isfile(path):
        return False
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_type,width,height", "-of", "json", path,
            ],
            capture_output=True, text=True, timeout=6, check=False,
        )
    except FileNotFoundError:
        return True
    except Exception:
        return False
    if out.returncode != 0:
        return False
    try:
        meta = json.loads(out.stdout or "{}")
        for st in (meta.get("streams") or []):
            if st.get("codec_type") == "video":
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                if w > 0 and h > 0:
                    return True
    except Exception:
        return False
    return False


def _find_quiet_audio_valley(
    source_path: str,
    win_start: float,
    win_end: float,
    *,
    sample_rate: int = 8000,
    frame_ms: int = 20,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[float]:
    """Scan a tiny audio window via ffmpeg RMS and return timestamp of the quietest pause valley."""
    win_dur = win_end - win_start
    if win_dur < 0.08 or not os.path.isfile(source_path):
        return None
    if cancel_event is not None and cancel_event.is_set():
        return None
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{max(0.0, win_start):.3f}",
                "-t", f"{win_dur:.3f}",
                "-i", source_path,
                "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-f", "s16le", "pipe:1",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )
        raw = proc.stdout or b""
        if proc.returncode != 0 or len(raw) < 64:
            return None
        samples = array.array("h")
        even_len = len(raw) - (len(raw) % 2)
        samples.frombytes(raw[:even_len])
        step = max(1, int(sample_rate * frame_ms / 1000.0))
        rms_vals: List[float] = []
        for off in range(0, len(samples) - step + 1, step):
            chunk = samples[off : off + step]
            sq = sum(s * s for s in chunk)
            rms_vals.append(math.sqrt(sq / float(step)))
        if len(rms_vals) < 3:
            return None
        mean_rms = sum(rms_vals) / float(len(rms_vals))
        if mean_rms <= 1e-6:
            return None
        min_idx = min(range(len(rms_vals)), key=lambda i: rms_vals[i])
        if rms_vals[min_idx] >= mean_rms * 0.65:
            return None
        valley_t = win_start + ((min_idx + 0.5) * frame_ms / 1000.0)
        return round(max(win_start, min(win_end, valley_t)), 3)
    except Exception:
        return None


def _snap_bounds_to_audio_pause(
    source_path: str,
    start_time: float,
    end_time: float,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[float, float]:
    """Shift clip start/end slightly (+/-350ms) into the nearest low-energy breath/silence valley."""
    if end_time - start_time < 1.0 or not _probe_has_audio(source_path):
        return start_time, end_time

    s_lo = max(0.0, start_time - 0.35)
    s_hi = min(end_time - 0.5, start_time + 0.12)
    snapped_s = _find_quiet_audio_valley(source_path, s_lo, s_hi, cancel_event=cancel_event)
    new_start = snapped_s if snapped_s is not None else start_time

    e_lo = max(new_start + 0.5, end_time - 0.12)
    e_hi = end_time + 0.40
    snapped_e = _find_quiet_audio_valley(source_path, e_lo, e_hi, cancel_event=cancel_event)
    new_end = snapped_e if snapped_e is not None else end_time
    if new_end <= new_start + 0.4:
        return start_time, end_time
    return round(new_start, 3), round(new_end, 3)


def _encode(
    source_path: str,
    start_time: float,
    end_time: float,
    vf: str,
    enc_flags: List[str],
    out_path: str,
    cues: Optional[List[Dict]],
    frame_w: int,
    frame_h: int,
    worker_threads: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    use_filter_complex: bool = False,
    fps: float = 30.0,
) -> None:
    clip_dur = max(0.1, end_time - start_time)
    clip_timeout = max(75.0, clip_dur * 2.0 + 30.0)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start_time:.3f}",
        "-i", source_path,
    ]

    def _encode_with(flags: List[str], threads_override: Optional[int] = None) -> None:
        t_budget = threads_override if threads_override is not None else worker_threads
        capped_flags = _with_bitrate_guardrail(flags, fps=fps)
        resolved_flags = _apply_thread_budget(capped_flags, t_budget) if t_budget else capped_flags
        audio_fade_args: List[str] = []
        if clip_dur >= 0.25 and _probe_has_audio(source_path):
            fade_out_st = max(0.0, clip_dur - 0.035)
            audio_fade_args = ["-af", f"afade=t=in:st=0:d=0.025,afade=t=out:st={fade_out_st:.3f}:d=0.035"]
        tail = [
            "-t", f"{clip_dur:.3f}",
            *resolved_flags, *audio_fade_args, "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p",  # 10-bit/HDR sources otherwise produce unplayable clips
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", out_path,
        ]
        if not cues:
            if vf and use_filter_complex:
                fc_str = f"[0:v]{vf}[vout]"
                _run_ffmpeg([*cmd, "-filter_complex", fc_str, "-map", "[vout]", "-map", "0:a?", *tail], timeout=clip_timeout, cancel_event=cancel_event)
            else:
                _run_ffmpeg([*cmd, "-map", "0:v:0", "-map", "0:a?", *(["-vf", vf] if vf else []), *tail], timeout=clip_timeout, cancel_event=cancel_event)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                rendered = render_cues(cues, frame_w, frame_h, tmp)
                if not vf:
                    vf_for_sub = "setpts=PTS-STARTPTS"
                elif "setpts=" in vf:
                    vf_for_sub = vf
                else:
                    vf_for_sub = f"setpts=PTS-STARTPTS,{vf}"
                if len(rendered) > MAX_INLINE_OVERLAY_SCREENS:
                    # one -i per cue plus the inline graph overruns the Windows command
                    # line; the graph goes in a script file that TemporaryDirectory clears
                    script_path = os.path.join(tmp, "filtergraph.txt")
                    _run_ffmpeg([*cmd, *overlay_args_script(rendered, vf_for_sub, script_path), *tail], timeout=clip_timeout, cancel_event=cancel_event)
                else:
                    _run_ffmpeg([*cmd, *overlay_args(rendered, vf_for_sub), *tail], timeout=clip_timeout, cancel_event=cancel_event)

        if os.path.isfile(out_path) and not _probe_has_video(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
            raise RuntimeError("Encoded output has no video stream")

    try:
        _encode_with(enc_flags)
    except Exception as exc:
        if (cancel_event is not None and cancel_event.is_set()) or str(exc) == "CANCELLED_BY_USER":
            raise
        if not _is_hardware_encoder(enc_flags):
            raise
        # Hardware drivers (e.g. h264_amf / h264_mf) can fail mid-stream; discard partial MP4
        # and fall back cleanly to libx264 (only caching downgrade on encoder/driver errors).
        print(f"[clip/local] hardware encode failed ({exc}), switching to libx264", flush=True)
        if _is_hardware_encoder_error(str(exc)):
            _downgrade_to_software_encoder()
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        fallback_threads = worker_threads or max(1, (os.cpu_count() or 4) // 2)
        _encode_with(_SOFTWARE_ENCODER_FLAGS, threads_override=fallback_threads)


def _resolve_single_pass_framing(
    source_path: str,
    src_w: int,
    src_h: int,
    fps: float,
    aspect_ratio: str,
    start_time: float,
    end_time: float,
    *,
    use_face_detect: bool = False,
    framing_mode: str = "auto",
    gaming_crop: Optional[Dict] = None,
    target_quality: Optional[str] = None,
) -> Tuple[str, int, int, Optional[str], bool]:
    """Resolve framing filter string, target dims, optional sendcmd file, and filter_complex flag."""
    crop_w, crop_h = _crop_box(src_w, src_h, aspect_ratio)
    out_w, out_h = _target_output_dims(src_w, src_h, aspect_ratio, target_quality=target_quality)

    if aspect_ratio in ("16:9", "original"):
        if (out_w, out_h) != (src_w, src_h):
            return f"setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=lanczos,setsar=1", out_w, out_h, None, False
        return "", src_w, src_h, None, False

    scale_tail = _scale_and_sharpen_tail(crop_w, crop_h, out_w, out_h)

    if framing_mode == "gaming" and aspect_ratio == "9:16":
        analysis = _analyze_framing_features(source_path, src_w, src_h, crop_w, crop_h, start_time, end_time, fps)
        vf, g_w, g_h = _resolve_gaming_vf(
            analysis, src_w, src_h, aspect_ratio, gaming_crop=gaming_crop, target_quality=target_quality
        )
        return vf, g_w, g_h, None, True

    if framing_mode == "dual_face" and aspect_ratio == "9:16":
        analysis = _analyze_framing_features(source_path, src_w, src_h, crop_w, crop_h, start_time, end_time, fps)
        dual = _resolve_dual_face_vf(
            analysis, src_w, src_h, aspect_ratio, target_quality=target_quality
        )
        if dual is not None:
            vf, d_w, d_h = dual
            return vf, d_w, d_h, None, True

    if use_face_detect or framing_mode == "dual_face":
        _FACE_TRACK_TLS.meta = None
        _FACE_TRACK_TLS.float_origins = None
        _FACE_TRACK_TLS.is_pip_screencast = False
        centers = _sample_face_centers(source_path, src_w, src_h, crop_w, crop_h, start_time, end_time, fps)
        meta = getattr(_FACE_TRACK_TLS, "meta", None)
        face_ratio, sampled_frames = meta if isinstance(meta, tuple) else (1.0, 0)
        is_pip_screencast = bool(getattr(_FACE_TRACK_TLS, "is_pip_screencast", False))
        # Auto Blurred-Background Canvas for landscape screencasts / tutorials with <20% dominant face frames
        # OR a small stationary corner/side PiP webcam box so full screen text + PiP remain readable.
        if (
            framing_mode == "auto"
            and aspect_ratio == "9:16"
            and src_w > src_h
            and ((sampled_frames >= 3 and face_ratio < 0.20) or is_pip_screencast)
        ):
            reason = "small PiP webcam screencast" if is_pip_screencast else f"face_ratio={face_ratio:.2f}"
            print(
                f"[clip/local] Screencast/no-face clip detected ({reason}), "
                f"using blurred {out_w}x{out_h} canvas",
                flush=True,
            )
            return _build_blurred_canvas_vf(out_w, out_h, tag_prefix="scr"), out_w, out_h, None, True

        unique_positions = set(centers)
        if len(unique_positions) <= 1:
            x0, y0 = centers[0]
            return f"setpts=PTS-STARTPTS,crop={crop_w}:{crop_h}:{x0}:{y0}{scale_tail},setsar=1", out_w, out_h, None, False

        # Sub-pixel smooth pan: scale frame into output resolution first, switch to yuv444p,
        # and run crop@c with exact=1 at 1px output precision (eliminates 2px chroma stair-stepping).
        scale_x = out_w / float(max(1, crop_w))
        scale_y = out_h / float(max(1, crop_h))
        scaled_w = max(out_w, _even(round(src_w * scale_x)))
        scaled_h = max(out_h, _even(round(src_h * scale_y)))
        actual_sx = scaled_w / float(max(1, src_w))
        actual_sy = scaled_h / float(max(1, src_h))
        max_ox = max(0, scaled_w - out_w)
        max_oy = max(0, scaled_h - out_h)

        float_origins = getattr(_FACE_TRACK_TLS, "float_origins", None)
        src_track = (
            float_origins
            if isinstance(float_origins, list) and len(float_origins) == len(centers)
            else centers
        )
        out_centers: List[Tuple[int, int]] = [
            (
                max(0, min(max_ox, int(round(float(px) * actual_sx)))),
                max(0, min(max_oy, int(round(float(py) * actual_sy)))),
            )
            for px, py in src_track
        ]

        if len(set(out_centers)) <= 1:
            x0, y0 = centers[0]
            return f"setpts=PTS-STARTPTS,crop={crop_w}:{crop_h}:{x0}:{y0}{scale_tail},setsar=1", out_w, out_h, None, False

        sendcmd_path = os.path.join(
            tempfile.gettempdir(), f"luna_sendcmd_{os.getpid()}_{threading.get_ident()}_{int(time.time() * 1000)}.txt"
        )
        with open(sendcmd_path, "w", encoding="utf-8") as f:
            last_xy: Optional[Tuple[int, int]] = None
            for i, (ox, oy) in enumerate(out_centers):
                if last_xy is not None and (ox, oy) == last_xy:
                    continue
                t = i / fps if fps else 0.0
                f.write(f"{t:.5f} [enter] crop@c x {ox}, [enter] crop@c y {oy};\n")
                last_xy = (ox, oy)

        escaped_path = _escape_filter_path(sendcmd_path)
        if "\n" in escaped_path or "\r" in escaped_path:
            if os.path.exists(sendcmd_path):
                os.remove(sendcmd_path)
        else:
            pre_scale = f"scale={scaled_w}:{scaled_h}:flags=bilinear," if (scaled_w, scaled_h) != (src_w, src_h) else ""
            post_sharp = ",unsharp=3:3:0.30:3:3:0.0" if (crop_w < out_w or crop_h < out_h) else ""
            crop_filter = f"crop@c={out_w}:{out_h}:{out_centers[0][0]}:{out_centers[0][1]}:exact=1"
            return (
                f"setpts=PTS-STARTPTS,{pre_scale}format=yuv444p,sendcmd=f={escaped_path},"
                f"{crop_filter}{post_sharp},format=yuv420p,setsar=1",
                out_w,
                out_h,
                sendcmd_path,
                False,
            )

    x0 = max(0, (src_w - crop_w) // 2)
    y0 = max(0, (src_h - crop_h) // 2)
    return f"setpts=PTS-STARTPTS,crop={crop_w}:{crop_h}:{x0}:{y0}{scale_tail},setsar=1", out_w, out_h, None, False


def crop_clip_local(
    source_path: str,
    start_time: float,
    end_time: float,
    aspect_ratio: str,
    out_path: str,
    use_face_detect: bool = False,
    src_dims: Optional[Tuple[int, int, float]] = None,
    cues: Optional[List[Dict]] = None,
    worker_threads: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    framing_mode: str = "auto",
    gaming_crop: Optional[Dict] = None,
    segments: Optional[List[Tuple[float, float]]] = None,
    segment_sources: Optional[List[Tuple[str, float, float]]] = None,
    snap_audio: bool = True,
    target_quality: Optional[str] = None,
) -> str:
    """Cut + reframe one highlight in a single fast ffmpeg pass with hardware acceleration."""
    if src_dims is None:
        src_w, src_h, fps = _probe_dims(source_path)
    else:
        src_w, src_h, fps = src_dims

    padded_end = end_time + 0.25
    enc_flags = _get_encoder_flags()

    seg_entries = segment_sources or ([(source_path, ss, se) for ss, se in segments] if segments else None)
    if seg_entries and len(seg_entries) >= 2:
        vf = ""
        per_seg_vfs: List[str] = []
        frame_w, frame_h = _target_output_dims(src_w, src_h, aspect_ratio, target_quality=target_quality)

        dim_cache: Dict[str, Tuple[int, int, float]] = {source_path: (src_w, src_h, fps)}
        for seg_idx, (seg_path, ss, se) in enumerate(seg_entries):
            if seg_path not in dim_cache:
                dim_cache[seg_path] = _probe_dims(seg_path)
            sw, sh, sfps = dim_cache[seg_path]
            cw, ch = _crop_box(sw, sh, aspect_ratio)
            if framing_mode == "gaming" and aspect_ratio == "9:16":
                analysis = _analyze_framing_features(seg_path, sw, sh, cw, ch, ss, se, sfps)
                seg_vf, out_w, out_h = _resolve_gaming_vf(
                    analysis, sw, sh, aspect_ratio, gaming_crop=gaming_crop,
                    tag_prefix=f"sg{seg_idx}", target_quality=target_quality,
                )
                if (out_w, out_h) != (frame_w, frame_h):
                    seg_vf = f"{seg_vf},scale={frame_w}:{frame_h}:flags=lanczos,setsar=1"
                per_seg_vfs.append(seg_vf)
                continue
            if framing_mode == "dual_face" and aspect_ratio == "9:16":
                analysis = _analyze_framing_features(seg_path, sw, sh, cw, ch, ss, se, sfps)
                dual = _resolve_dual_face_vf(
                    analysis, sw, sh, aspect_ratio, tag_prefix=f"sd{seg_idx}", target_quality=target_quality
                )
                if dual is not None:
                    seg_vf, out_w, out_h = dual
                    if (out_w, out_h) != (frame_w, frame_h):
                        seg_vf = f"{seg_vf},scale={frame_w}:{frame_h}:flags=lanczos,setsar=1"
                    per_seg_vfs.append(seg_vf)
                    continue
                seg_vf, _, _ = _resolve_segment_crop_vf(
                    seg_path, sw, sh, sfps, aspect_ratio, ss, se, use_face_detect=True
                )
                per_seg_vfs.append(f"{seg_vf},scale={frame_w}:{frame_h}:flags=lanczos,setsar=1" if seg_vf else "")
                continue
            seg_vf, out_cw, out_ch = _resolve_segment_crop_vf(
                seg_path, sw, sh, sfps, aspect_ratio, ss, se, use_face_detect=use_face_detect
            )
            if (out_cw, out_ch) != (frame_w, frame_h):
                seg_vf = f"{seg_vf + ',' if seg_vf else ''}scale={frame_w}:{frame_h}:flags=lanczos,setsar=1"
            per_seg_vfs.append(seg_vf)

        seg_spans = [(ss, se) for _, ss, se in seg_entries]
        _encode_multi_segment(
            source_path, seg_spans, vf, enc_flags, out_path, cues, frame_w, frame_h,
            worker_threads=worker_threads, cancel_event=cancel_event,
            per_segment_vfs=per_seg_vfs, segment_sources=seg_entries, fps=fps,
        )
        return out_path

    if snap_audio:
        snapped_start, snapped_end = _snap_bounds_to_audio_pause(
            source_path, start_time, end_time, cancel_event=cancel_event
        )
        padded_end = snapped_end + 0.20 if snapped_end == end_time else snapped_end
    else:
        snapped_start, snapped_end = start_time, end_time
        padded_end = snapped_end
    adjusted_cues = cues
    start_shift = start_time - snapped_start
    if adjusted_cues and abs(start_shift) >= 0.005:
        adjusted_cues = [
            {
                **c,
                "start": round(max(0.0, float(c["start"]) + start_shift), 3),
                "end": round(max(0.05, float(c["end"]) + start_shift), 3),
            }
            for c in adjusted_cues
        ]
    vf, frame_w, frame_h, sendcmd_path, needs_fc = _resolve_single_pass_framing(
        source_path, src_w, src_h, fps, aspect_ratio, snapped_start, snapped_end,
        use_face_detect=use_face_detect, framing_mode=framing_mode, gaming_crop=gaming_crop,
        target_quality=target_quality,
    )

    try:
        # Persist lightweight tracking metadata alongside clips for Studio reuse
        if framing_mode in ("dual_face", "gaming"):
            try:
                tracks_dir = os.path.join(os.path.dirname(out_path) or ".", "crop_tracks")
                os.makedirs(tracks_dir, exist_ok=True)
                track_file = os.path.join(tracks_dir, f"{os.path.splitext(os.path.basename(out_path))[0]}.json")
                with open(track_file, "w", encoding="utf-8") as tf:
                    json.dump(
                        {
                            "framing_mode": framing_mode,
                            "aspect_ratio": aspect_ratio,
                            "frame_w": frame_w,
                            "frame_h": frame_h,
                            "src_w": src_w,
                            "src_h": src_h,
                        },
                        tf,
                    )
            except Exception:
                pass
        _encode(
            source_path, snapped_start, padded_end, vf, enc_flags, out_path, adjusted_cues, frame_w, frame_h,
            worker_threads=worker_threads, cancel_event=cancel_event, use_filter_complex=needs_fc, fps=fps,
        )
        return out_path
    finally:
        if sendcmd_path and os.path.exists(sendcmd_path):
            try:
                os.remove(sendcmd_path)
            except OSError:
                pass


def _remap_cues_for_segments(
    transcript_segments: List[Dict],
    spans: List[Tuple[float, float]],
) -> List[Dict]:
    """Collect and rebase transcript cues onto stitched multi-segment output timeline."""
    if not transcript_segments or not spans:
        return []
    out_cues: List[Dict] = []
    timeline_cursor = 0.0
    for ss, se in spans:
        if se <= ss:
            continue
        seg_dur = se - ss
        for cue in segments_for_clip(transcript_segments, ss, se):
            cs = max(0.0, float(cue.get("start", 0.0)))
            ce = min(seg_dur, float(cue.get("end", cs + 0.1)))
            if ce <= cs:
                continue
            out_cues.append({
                **cue,
                "start": round(timeline_cursor + cs, 3),
                "end": round(timeline_cursor + ce, 3),
            })
        timeline_cursor += seg_dur
    for cur, nxt in zip(out_cues, out_cues[1:]):
        cur["end"] = min(cur["end"], nxt["start"])
    return [c for c in out_cues if c["end"] > c["start"]]


def _remap_words_for_segments(
    transcript_words: List[Dict],
    spans: List[Tuple[float, float]],
) -> List[Dict]:
    """Collect and rebase word-level timestamps onto a stitched multi-segment clip timeline."""
    if not transcript_words or not spans:
        return []
    out_words: List[Dict] = []
    timeline_cursor = 0.0
    for ss, se in spans:
        if se <= ss:
            continue
        seg_dur = se - ss
        for w in transcript_words:
            if not isinstance(w, dict):
                continue
            text = str(w.get("text") or "").strip()
            if not text:
                continue
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", ws + 0.06))
            if we <= ss + 0.02 or ws >= se - 0.02:
                continue
            rel_s = max(0.0, ws - ss)
            rel_e = min(seg_dur, max(rel_s + 0.03, we - ss))
            if rel_e <= rel_s:
                continue
            mapped_s = round(timeline_cursor + rel_s, 3)
            mapped_e = round(timeline_cursor + rel_e, 3)
            if out_words and mapped_s < out_words[-1]["end"]:
                out_words[-1]["end"] = round(max(out_words[-1]["start"] + 0.02, mapped_s), 3)
            out_words.append({"start": mapped_s, "end": max(mapped_s + 0.02, mapped_e), "text": text})
        timeline_cursor += seg_dur
    return out_words


def _format_clip_srt_ts(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hrs = total_m // 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _write_clip_subtitle_sidecars(
    out_path: str,
    cues: List[Dict],
    words: List[Dict],
) -> None:
    """Write clip-relative {stem}.srt and {stem}.words.json sidecars for multi-segment clips."""
    stem = os.path.splitext(out_path)[0]
    if cues:
        srt_lines: List[str] = []
        for i, c in enumerate(cues, 1):
            txt = str(c.get("text") or "").strip()
            if not txt:
                continue
            srt_lines.append(
                f"{i}\n{_format_clip_srt_ts(c['start'])} --> {_format_clip_srt_ts(c['end'])}\n{txt}\n"
            )
        if srt_lines:
            try:
                with open(f"{stem}.srt", "w", encoding="utf-8") as sf:
                    sf.write("\n".join(srt_lines))
            except OSError:
                pass
    if words:
        try:
            with open(f"{stem}.words.json", "w", encoding="utf-8") as wf:
                json.dump({"words": words}, wf, ensure_ascii=False)
        except OSError:
            pass


def crop_highlights_local(
    source_path: str,
    highlights: List[Dict],
    aspect_ratio: str = "9:16",
    out_dir: Optional[str] = None,
    use_face_detect: bool = False,
    on_progress: Optional[Callable[[int, int], None]] = None,
    transcript_segments: Optional[List[Dict]] = None,
    cancel_event: Optional[threading.Event] = None,
    framing_mode: str = "auto",
    hook_5s: bool = False,
    gaming_crop: Optional[Dict] = None,
    sidecar_segments: Optional[List[Dict]] = None,
    sidecar_words: Optional[List[Dict]] = None,
    target_quality: Optional[str] = None,
) -> List[Dict]:
    out_dir = out_dir or local_output_dir()
    if "=" in str(out_dir) or not str(out_dir).strip():
        out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    src_dims = _probe_dims(source_path)
    enc_flags = _get_encoder_flags()
    effective_face_detect = bool(use_face_detect and aspect_ratio not in ("16:9", "original"))
    print(
        f"[clip/local] source={src_dims[0]}x{src_dims[1]} @ {src_dims[2]:.1f}fps, "
        f"target_ratio={aspect_ratio}, face_detect={effective_face_detect}, framing={framing_mode}, total_clips={len(highlights)}",
        flush=True,
    )

    results: List[Dict] = [{} for _ in highlights]
    if _is_serial_hardware_encoder(enc_flags):
        max_workers = 1
        worker_threads = 0
    elif _is_hardware_encoder(enc_flags):
        max_workers = 2
        worker_threads = 0
    else:
        max_workers = min(3, max(1, (os.cpu_count() or 4) - 1))
        worker_threads = max(1, (os.cpu_count() or 4) // max_workers) if max_workers > 1 else 0

    all_sidecar_segs = sidecar_segments if sidecar_segments is not None else (transcript_segments or [])
    all_sidecar_words = sidecar_words or []

    def _process_one(idx: int, h: Dict) -> Dict:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        out_path = os.path.join(out_dir, f"short_{idx:02d}.mp4")
        clip_src = str(h.get("_section_path") or source_path)
        clip_dims = _probe_dims(clip_src) if clip_src != source_path else src_dims
        clip_offset = float(h.get("_section_offset") or 0.0)
        abs_start = float(h["start_time"])
        abs_end = float(h["end_time"])
        rel_start = max(0.0, abs_start - clip_offset)
        rel_end = max(rel_start + 0.5, abs_end - clip_offset)

        raw_segs = h.get("segments")
        render_segs: Optional[List[Tuple[float, float]]] = None
        cue_spans: Optional[List[Tuple[float, float]]] = None
        if isinstance(raw_segs, list) and len(raw_segs) >= 2:
            valid_raw = [
                (float(s["start"]), float(s["end"]))
                for s in raw_segs
                if float(s.get("end", 0)) > float(s.get("start", 0))
            ]
            render_segs = [
                (max(0.0, s_ts - clip_offset), max(0.2, e_ts - clip_offset))
                for s_ts, e_ts in valid_raw
            ]
            cue_spans = valid_raw
        # Deprecated hook_5s teaser prepend was intentionally removed so clips open cleanly on natural hooks.

        if cue_spans and len(cue_spans) >= 2:
            clip_cues = _remap_cues_for_segments(transcript_segments or [], cue_spans)
            audio_snapped = False
        else:
            snapped_rel_s, snapped_rel_e = _snap_bounds_to_audio_pause(
                clip_src, rel_start, rel_end, cancel_event=cancel_event
            )
            orig_rel_e = rel_end
            rel_start = snapped_rel_s
            rel_end = snapped_rel_e + 0.20 if snapped_rel_e == orig_rel_e else snapped_rel_e
            abs_start = round(clip_offset + rel_start, 3)
            abs_end = round(clip_offset + rel_end, 3)
            clip_cues = segments_for_clip(
                transcript_segments or [], abs_start, abs_end
            )
            audio_snapped = True

        print(
            f"[clip/local] starting clip {idx}/{len(highlights)}: {h.get('title', '(untitled)')} "
            f"[{abs_start:.1f}s - {abs_end:.1f}s]",
            flush=True,
        )
        try:
            crop_clip_local(
                clip_src,
                rel_start,
                rel_end,
                aspect_ratio,
                out_path,
                use_face_detect=effective_face_detect,
                src_dims=clip_dims,
                cues=clip_cues,
                worker_threads=worker_threads,
                cancel_event=cancel_event,
                framing_mode=framing_mode,
                gaming_crop=gaming_crop,
                segments=render_segs,
                segment_sources=h.get("_segment_sources"),
                snap_audio=not audio_snapped,
                target_quality=target_quality,
            )
            if cue_spans and len(cue_spans) >= 2 and (all_sidecar_segs or all_sidecar_words):
                remapped_cues = _remap_cues_for_segments(all_sidecar_segs, cue_spans)
                remapped_words = _remap_words_for_segments(all_sidecar_words, cue_spans)
                _write_clip_subtitle_sidecars(out_path, remapped_cues, remapped_words)

            print(f"[clip/local] finished clip {idx}/{len(highlights)} -> {out_path}", flush=True)
            out_rec = {k: v for k, v in h.items() if not str(k).startswith(("_section_", "_segment_"))}
            out_rec["start_time"] = abs_start
            out_rec["end_time"] = abs_end
            out_rec["clip_url"] = out_path
            if cue_spans and len(cue_spans) >= 2:
                out_rec["cue_spans"] = [[round(a, 3), round(b, 3)] for a, b in cue_spans]
            return out_rec
        except Exception as e:
            if (cancel_event is not None and cancel_event.is_set()) or str(e) == "CANCELLED_BY_USER":
                raise RuntimeError("CANCELLED_BY_USER") from e
            print(f"[clip/local] clip {idx} failed: {e}", flush=True)
            return {
                **{k: v for k, v in h.items() if not str(k).startswith(("_section_", "_segment_"))},
                "clip_url": None,
                "error": str(e),
            }

    completed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_one, i, h): i - 1 for i, h in enumerate(highlights, 1)}
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()
            completed_count += 1
            if on_progress:
                on_progress(completed_count, len(highlights))

    return results