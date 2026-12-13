# SPDX-License-Identifier: MIT
# This file is part of Luna's clip pipeline. See luna/clipper/LICENSE and
# THIRD_PARTY_NOTICES.md for the upstream notice.

"""End-to-end orchestrator: fast partial/full yt-dlp, json3/Whisper transcription, hybrid ranking, GPU rendering."""
import json
import os
import subprocess
import threading
from typing import Callable, Dict, List, Optional, Tuple

from .chat_replay import fetch_kick_chat, fetch_youtube_live_chat, is_kick_url
from .clipper import crop_highlights_local
from .config import llm_provider, mediashare_ocr_mode, stream_signals_enabled
from .downloader import (
    ActiveLivestreamError,
    _existing_download,
    _is_under_output_dir,
    _extract_youtube_video_id,
    _load_download_info_sidecar,
    _resolve_local_path,
    download_audio_only,
    download_clip_sections,
    download_youtube_local,
    get_last_download_info,
    probe_youtube_metadata,
    reset_last_download_info,
    shared_video_cache_dir,
    source_cache_id,
)
from .highlights import get_highlights
from .llm import call_llm
from .signals import ChatMessage, build_stream_signals
from .transcriber import fetch_native_transcript_only, speech_to_text_unavailable_reason, transcribe_local


FAST_PARTIAL_MIN_DURATION_S = 600.0
CUSTOM_CLIPS_LONG_VIDEO_THRESHOLD = 10
CUSTOM_CLIPS_MIN_DURATION_S = 1800.0
MAX_CUSTOM_CLIPS = 15
_CROP_UPGRADE_RATIOS = ("9:16", "3:4", "1:1")


def _probe_local_media_duration(path: str) -> float:
    """Quickly probe media file duration in seconds via ffprobe."""
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                path,
            ],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return float((res.stdout or "").strip() or 0.0)
    except Exception:
        return 0.0


def validate_clip_count_for_duration(num_clips: int, duration_seconds: Optional[float]) -> None:
    """Strictly reject >10 clips whenever video duration is <= 30 minutes (1800s)."""
    if int(num_clips) <= CUSTOM_CLIPS_LONG_VIDEO_THRESHOLD:
        return
    if duration_seconds is None:
        return
    dur = float(duration_seconds)
    if dur > 0.0 and dur <= CUSTOM_CLIPS_MIN_DURATION_S:
        mins = int(dur // 60)
        secs = int(round(dur % 60))
        raise ValueError(
            f"Custom clip count above 10 ({num_clips} clips) requires a video longer than 30 minutes "
            f"(this video is {mins}m {secs}s). Choose 10 clips or fewer."
        )


def _highlight_sort_key(h: Dict) -> float:
    if h.get("score") is not None:
        return float(h["score"])
    if h.get("_rank_score") is not None:
        return float(h["_rank_score"])
    return 0.0


def _resolve_source_download_fmt(download_format: str, aspect_ratio: str) -> str:
    """Use 1080p source when rendering 720p vertical/portrait/square crops so source pixels stay sharp."""
    norm_fmt = str(download_format or "1080").strip().lower()
    if norm_fmt in ("720", "720p") and str(aspect_ratio or "").strip() in _CROP_UPGRADE_RATIOS:
        return "1080"
    return download_format


def _attach_partial_sections(top: List[Dict], sections: List[Dict]) -> Tuple[List[Dict], bool]:
    """Attach covering section paths + source offsets per clip or per compilation segment."""
    def _covers(sec: Dict, rs: float, re_ts: float) -> bool:
        cov_s = float(sec.get("cover_start", sec["start"]))
        cov_e = float(sec["end"])
        return cov_s <= rs + 0.25 and re_ts <= cov_e + 0.5

    enriched: List[Dict] = []
    for h in top:
        raw_segs = h.get("segments")
        if isinstance(raw_segs, list) and len(raw_segs) >= 2:
            seg_sources: List[Tuple[str, float, float]] = []
            for seg in raw_segs:
                rs = float(seg["start"])
                re_ts = float(seg["end"])
                match_seg = next((sec for sec in sections if _covers(sec, rs, re_ts)), None)
                if not match_seg:
                    return top, False
                offset = float(match_seg["start"])
                sec_dur = max(0.5, float(match_seg["end"]) - offset)
                rel_s = round(max(0.0, rs - offset), 3)
                rel_e = round(min(sec_dur, max(rel_s + 0.2, re_ts - offset)), 3)
                seg_sources.append((
                    str(match_seg["path"]),
                    rel_s,
                    rel_e,
                ))
            enriched.append({
                **h,
                "_section_path": seg_sources[0][0],
                "_section_offset": 0.0,
                "_segment_sources": seg_sources,
            })
            continue

        req_s = float(h["start_time"])
        req_e = float(h["end_time"])
        match = next((sec for sec in sections if _covers(sec, req_s, req_e)), None)
        if not match:
            return top, False
        enriched.append({**h, "_section_path": match["path"], "_section_offset": match["start"]})
    return enriched, True


def _is_finished_stream(info: Dict, is_kick: bool) -> bool:
    """A VOD of a livestream: chat replay, donations and mediashare exist only there."""
    if is_kick:
        return True
    return str((info or {}).get("live_status") or "").strip().lower() == "was_live"


def _load_chat_cache(path: str) -> Optional[List[ChatMessage]]:
    """Kick chat history saved by an earlier job on the same VOD, or None."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            rows = json.load(fh)
        return [ChatMessage(**row) for row in rows if isinstance(row, dict)]
    except (OSError, ValueError, TypeError):
        return None


def _save_chat_cache(path: str, messages: List[ChatMessage]) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump([vars(m) for m in messages], fh, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[pipeline/signals] could not cache chat replay: {exc}", flush=True)


class _ChatFetch:
    """Fetch the chat replay in the background while the transcript is being made."""

    def __init__(self, url: str, info: Dict, is_kick: bool, out_dir: str, cancel_event: Optional[threading.Event]):
        self.messages: List[ChatMessage] = []
        self._thread = threading.Thread(
            target=self._run, args=(url, dict(info or {}), is_kick, out_dir, cancel_event), daemon=True
        )
        self._thread.start()

    def _run(self, url, info, is_kick, out_dir, cancel_event) -> None:
        try:
            if is_kick:
                cache_id = source_cache_id(url) or str(info.get("id") or "")
                cache_path = os.path.join(out_dir, f"chat_{cache_id}.kick_chat.json") if cache_id else ""
                cached = _load_chat_cache(cache_path)
                if cached is not None:
                    self.messages = cached
                    return
                self.messages = fetch_kick_chat(
                    str(info.get("channel_id") or ""),
                    float(info.get("timestamp") or 0.0),
                    float(info.get("duration") or 0.0),
                    cancel_check=(cancel_event.is_set if cancel_event is not None else None),
                )
                if self.messages and cache_path:
                    _save_chat_cache(cache_path, self.messages)
            else:
                self.messages = fetch_youtube_live_chat(
                    url, out_dir, video_id=str(info.get("id") or "") or None, cancel_event=cancel_event
                )
        except Exception as exc:
            print(f"[pipeline/signals] chat replay skipped: {exc}", flush=True)
            self.messages = []

    def result(self, timeout: float = 600.0) -> List[ChatMessage]:
        self._thread.join(timeout)
        return self.messages if not self._thread.is_alive() else []


def generate_shorts(
    youtube_url: str,
    num_clips: int = 3,
    aspect_ratio: str = "9:16",
    download_format: str = "1080",
    language: Optional[str] = None,
    clip_language: Optional[str] = None,
    use_face_detect: bool = True,
    on_status: Optional[Callable[[str], None]] = None,
    out_dir: Optional[str] = None,
    progress_hook: Optional[Callable] = None,
    cancel_event: Optional[threading.Event] = None,
    *,
    fast_mode: bool = False,
    zero_api: Optional[bool] = None,
    focus_prompt: Optional[str] = None,
    compile_mode: bool = False,
    hook_5s: bool = False,
    framing_mode: str = "auto",
    burn_captions: bool = False,
    clip_duration_mode: str = "auto",
    min_clip_sec: int = 40,
    max_clip_sec: int = 55,
) -> Dict:
    """Run the full pipeline and return a structured result."""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")

    reset_last_download_info()
    source_path: Optional[str] = None
    audio_path: Optional[str] = None
    transcript: Optional[Dict] = None
    meta_info: Dict = {}

    vid = _extract_youtube_video_id(youtube_url)
    local_src = _resolve_local_path(youtube_url)
    is_remote_yt = bool(vid) and not local_src
    is_kick = (not local_src) and is_kick_url(youtube_url)
    needs_duration_precheck = int(num_clips) > CUSTOM_CLIPS_LONG_VIDEO_THRESHOLD
    signals_on = stream_signals_enabled()
    chat_fetch: Optional[_ChatFetch] = None
    # Chat replay and stream audio go to the shared cache next to the source video,
    # so running the same video again reuses them instead of starting over.
    signal_cache_dir = (
        shared_video_cache_dir() if (out_dir is None or _is_under_output_dir(out_dir)) else out_dir
    )

    if is_kick:
        # Kick has no captions or heatmap; the probe gives the channel id and start time the chat history needs.
        try:
            meta_info = probe_youtube_metadata(youtube_url)
        except ActiveLivestreamError:
            raise
        except Exception as meta_err:
            print(f"[pipeline/kick] metadata probe failed ({meta_err})", flush=True)
            meta_info = {}
    elif is_remote_yt and (fast_mode or needs_duration_precheck):
        cached_meta = _load_download_info_sidecar([shared_video_cache_dir()], vid) if vid else None
        if cached_meta and float(cached_meta.get("duration") or 0.0) > 0.0:
            meta_info = cached_meta
        else:
            try:
                meta_info = probe_youtube_metadata(youtube_url)
            except ActiveLivestreamError:
                raise
            except Exception as meta_err:
                print(f"[pipeline/fast] metadata probe fell back to full download ({meta_err})", flush=True)
                meta_info = {}

    dur_meta = float(meta_info.get("duration") or 0.0)
    if needs_duration_precheck:
        pre_dur = dur_meta
        if pre_dur <= 0.0 and local_src:
            pre_dur = _probe_local_media_duration(local_src)
        validate_clip_count_for_duration(num_clips, pre_dur)

    use_partial_flow = bool(fast_mode and (is_remote_yt or is_kick) and dur_meta >= FAST_PARTIAL_MIN_DURATION_S)
    if use_partial_flow:
        # A previous job already downloaded the whole video: cut from it instead of
        # fetching sections again over the network.
        cache_id = source_cache_id(youtube_url)
        cached_full = cache_id and _existing_download(
            shared_video_cache_dir(), cache_id, _resolve_source_download_fmt(download_format, aspect_ratio)
        )
        if cached_full:
            print(f"[pipeline/fast] full video already cached, skipping section downloads: {cached_full}", flush=True)
            use_partial_flow = False
    is_stream = signals_on and _is_finished_stream(meta_info, is_kick)
    if is_stream and meta_info:
        chat_fetch = _ChatFetch(youtube_url, meta_info, is_kick, signal_cache_dir, cancel_event)
    if on_status:
        on_status("workflow_partial" if use_partial_flow else "workflow_full")

    if use_partial_flow:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        if on_status:
            on_status("checking_transcript")
        transcript = None if is_kick else fetch_native_transcript_only(
            youtube_url, out_dir=out_dir, language=language, on_status=None
        )
        has_native_subs = bool(transcript and transcript.get("segments"))
        if not has_native_subs:
            from .config import free_fast_mode as _is_free_fast, transcribe_provider as _tx_provider
            if _tx_provider() == "youtube":
                if _is_free_fast():
                    raise RuntimeError(
                        "No YouTube captions found for this video. Turn off Free & Fast Mode or switch "
                        "Transcription provider in Settings to transcribe audio."
                    )
                raise RuntimeError(
                    "No YouTube captions found for this video. Switch Transcription provider in Settings "
                    "to Auto (YouTube Captions First), Local Whisper, or a cloud speech-to-text provider."
                )
        has_heatmap = bool(meta_info.get("heatmap"))
        effective_zero_api = bool(zero_api) or (zero_api is None and llm_provider() == "local")
        need_audio = (
            (not has_native_subs)
            or (effective_zero_api and not has_heatmap and dur_meta <= 1800.0)
            # Streams: shouting and laughter are a signal of their own, whatever the length.
            or is_stream
        )
        if not has_native_subs:
            # Fail before downloading audio that nothing installed or configured can transcribe.
            unavailable = speech_to_text_unavailable_reason()
            if unavailable:
                raise RuntimeError(unavailable)
        if need_audio:
            if on_status:
                on_status("extracting_audio")
            try:
                audio_path = download_audio_only(youtube_url, out_dir=signal_cache_dir, progress_hook=progress_hook)
            except ActiveLivestreamError:
                raise
            except Exception as aud_err:
                print(f"[pipeline/fast] audio-only stream notice: {aud_err}", flush=True)
                audio_path = None
        if has_native_subs:
            if on_status:
                on_status("transcript_found")
        elif audio_path:
            tx_kw = {"cancel_event": cancel_event} if cancel_event is not None else {}
            transcript = transcribe_local(audio_path, video_url=youtube_url, language=language, on_status=on_status, **tx_kw)

        if not transcript or not transcript.get("segments"):
            # Fall back to standard full download if partial caption/audio path cannot produce a transcript
            use_partial_flow = False
            if on_status:
                on_status("workflow_full")
                on_status("downloading")

    source_download_fmt = _resolve_source_download_fmt(download_format, aspect_ratio)

    if not use_partial_flow:
        source_path = download_youtube_local(
            youtube_url, fmt=source_download_fmt, out_dir=out_dir, progress_hook=progress_hook
        )
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        tx_kw = {"cancel_event": cancel_event} if cancel_event is not None else {}
        transcript = transcribe_local(source_path, video_url=youtube_url, language=language, on_status=on_status, **tx_kw)

    if not transcript or not transcript.get("segments"):
        raise RuntimeError(
            "Whisper produced no segments. The video may have no detectable speech."
        )

    info = get_last_download_info() or meta_info
    heatmap = info.get("heatmap") or meta_info.get("heatmap") or []

    if signals_on and chat_fetch is None and not local_src and _is_finished_stream(info, is_kick):
        is_stream = True
        chat_fetch = _ChatFetch(youtube_url, {**meta_info, **info}, is_kick, signal_cache_dir, cancel_event)

    if needs_duration_precheck:
        resolved_dur = float(
            info.get("duration")
            or meta_info.get("duration")
            or transcript.get("duration")
            or 0.0
        )
        validate_clip_count_for_duration(num_clips, resolved_dur)

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")
    if on_status:
        on_status("ranking_highlights")

    if str(clip_duration_mode or "auto").strip().lower() == "custom":
        eff_min_clip_s = float(max(15, min(85, int(min_clip_sec))))
        eff_max_clip_s = float(max(int(eff_min_clip_s) + 5, min(90, int(max_clip_sec))))
    else:
        eff_min_clip_s = 20.0
        eff_max_clip_s = 70.0

    hl_kwargs: Dict = {
        "min_clip_s": eff_min_clip_s,
        "max_clip_s": eff_max_clip_s,
        "polish_boundaries": True,
    }
    if heatmap:
        hl_kwargs["heatmap"] = heatmap
    chapters = info.get("chapters") or meta_info.get("chapters") or []
    if chapters:
        hl_kwargs["chapters"] = chapters
    vtitle = info.get("title") or meta_info.get("title") or ""
    if vtitle:
        hl_kwargs["video_title"] = vtitle
    vchan = (
        info.get("channel")
        or info.get("uploader")
        or meta_info.get("channel")
        or meta_info.get("uploader")
        or ""
    )
    if vchan:
        hl_kwargs["video_channel"] = vchan
    if focus_prompt:
        hl_kwargs["focus_prompt"] = focus_prompt
    if compile_mode:
        hl_kwargs["compile_mode"] = True
    effective_zero_api = bool(zero_api) or (zero_api is None and llm_provider() == "local")
    if effective_zero_api:
        hl_kwargs["zero_api"] = True
    elif zero_api is False:
        hl_kwargs["zero_api"] = False
    analysis_media = audio_path or source_path
    if analysis_media:
        hl_kwargs["media_path"] = analysis_media

    stream_signals = None
    if signals_on:
        # Transcript donation cues work on any video; chat, audio and OCR only on finished streams.
        if on_status:
            on_status("reading_stream_signals")
        # build_stream_signals logs a hint when OCR is wanted but RapidOCR is not installed.
        use_ocr = bool(is_stream and source_path and mediashare_ocr_mode() != "off")
        chat_messages = chat_fetch.result() if chat_fetch is not None else []
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        try:
            stream_signals = build_stream_signals(
                duration=float(info.get("duration") or meta_info.get("duration") or transcript.get("duration") or 0.0),
                segments=transcript.get("segments") or [],
                chat_messages=chat_messages,
                media_path=analysis_media if is_stream else None,
                video_path=source_path if use_ocr else None,
                use_ocr=use_ocr,
                use_audio=is_stream,
                cancel_check=(cancel_event.is_set if cancel_event is not None else None),
            )
        except Exception as sig_err:
            print(f"[pipeline/signals] stream signals skipped: {sig_err}", flush=True)
            stream_signals = None
        if stream_signals is not None and stream_signals.has_any():
            print(f"[pipeline/signals] {stream_signals.summary()}", flush=True)
            hl_kwargs["signals"] = stream_signals
        if on_status:
            on_status("ranking_highlights")

    highlights_result = get_highlights(
        transcript,
        num_clips=num_clips,
        llm_fn=call_llm,
        clip_language=clip_language,
        cancel_event=cancel_event,
        **hl_kwargs,
    )
    all_highlights: List[Dict] = highlights_result.get("highlights", [])
    if not all_highlights:
        raise RuntimeError("Highlight generator returned zero clips.")

    top_sorted = sorted(all_highlights, key=_highlight_sort_key, reverse=True)[:num_clips]
    top = [{k: v for k, v in h.items() if k != "_rank_score"} for h in top_sorted]
    all_highlights = [{k: v for k, v in h.items() if k != "_rank_score"} for h in all_highlights]

    used_partial_sections = False
    if use_partial_flow and not source_path:
        if on_status:
            on_status("fetching_sections")

        def _on_section_progress(done: int, total: int):
            if on_status:
                on_status(f"fetching_sections_{done}_{total}")

        spans: List[Tuple[float, float]] = []
        for h in top:
            raw_segs = h.get("segments")
            if isinstance(raw_segs, list) and len(raw_segs) >= 2:
                spans.extend((float(s["start"]), float(s["end"])) for s in raw_segs)
            else:
                spans.append((float(h["start_time"]), float(h["end_time"])))
        try:
            sections = download_clip_sections(
                youtube_url,
                spans,
                fmt=source_download_fmt,
                out_dir=out_dir,
                duration=dur_meta,
                reference_audio_path=audio_path,
                progress_hook=None,
                cancel_event=cancel_event,
                on_section_progress=_on_section_progress,
            )
            top, all_covered = _attach_partial_sections(top, sections)
            if all_covered and sections:
                source_path = sections[0]["path"]
                used_partial_sections = True
            else:
                source_path = None
        except ActiveLivestreamError:
            raise
        except Exception as sec_err:
            if str(sec_err) == "CANCELLED_BY_USER":
                raise
            print(f"[pipeline/fast] section download fallback to full video: {sec_err}", flush=True)
            source_path = None

        if not source_path:
            if on_status:
                on_status("workflow_full")
                on_status("downloading")
            source_path = download_youtube_local(
                youtube_url, fmt=source_download_fmt, out_dir=out_dir, progress_hook=progress_hook
            )

    print(f"[pipeline] cropping {len(top)} of {len(all_highlights)} candidates", flush=True)

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")
    if on_status:
        on_status("rendering")

    def _on_clip_progress(done: int, total: int):
        if on_status:
            on_status(f"rendering_{done}_{total}")

    crop_kwargs: Dict = {}
    if framing_mode != "auto":
        crop_kwargs["framing_mode"] = framing_mode
    if download_format:
        crop_kwargs["target_quality"] = download_format
    if transcript.get("segments") or transcript.get("words"):
        crop_kwargs["sidecar_segments"] = transcript.get("segments") or []
        crop_kwargs["sidecar_words"] = transcript.get("words") or []

    shorts = crop_highlights_local(
        source_path,
        top,
        aspect_ratio=aspect_ratio,
        out_dir=out_dir,
        use_face_detect=use_face_detect,
        on_progress=_on_clip_progress,
        # Keep AI clips clean by default so Luna Studio stays the single non-destructive caption editor.
        transcript_segments=(transcript.get("segments") or []) if burn_captions else [],
        cancel_event=cancel_event,
        **crop_kwargs,
    )

    successful_shorts = [s for s in shorts if s.get("clip_url")]
    if not successful_shorts:
        errors = [s["error"] for s in shorts if s.get("error")]
        raise RuntimeError(f"All clips failed to render: {errors[0] if errors else 'unknown error'}")

    requested_clips = max(1, int(num_clips))
    generated_clips = len(successful_shorts)
    failed_clips = len(shorts) - generated_clips
    clip_count_note = ""
    if generated_clips < requested_clips:
        if failed_clips > 0:
            clip_count_note = (
                f"Generated {generated_clips} of {requested_clips} requested clips "
                f"({failed_clips} failed to render)."
            )
        else:
            clip_count_note = (
                f"Generated {generated_clips} of {requested_clips} requested clips "
                "(video duration or non-overlapping segment limits reached)."
            )

    final_info = get_last_download_info() or info or meta_info
    scoring_mode = "local" if effective_zero_api else llm_provider()
    return {
        "source_video_url": source_path,
        "transcript": transcript,
        "highlights": all_highlights,
        "shorts": shorts,
        "requested_clips": requested_clips,
        "generated_clips": generated_clips,
        "failed_clips": failed_clips,
        "clip_count_note": clip_count_note,
        "title": final_info.get("title", ""),
        "channel": final_info.get("channel") or final_info.get("uploader", ""),
        "transcribe_provider": transcript.get("provider", "YouTube Captions"),
        "scoring_mode": scoring_mode,
        "download_mode": "fast_partial" if used_partial_sections else "full",
        "framing_mode": framing_mode,
        "hook_5s": False,
        "burn_captions": bool(burn_captions),
        "heatmap": heatmap,
        "stream_signals": stream_signals.summary() if stream_signals is not None and stream_signals.has_any() else None,
    }
