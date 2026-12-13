# Copyright (C) 2026 Miqdad
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of Luna. See LICENSE and NOTICE at the repository root.

"""Pick the transcript stretches worth cutting into short clips.

The model sees numbered transcript segments and answers with segment numbers,
never timestamps. Every clip therefore starts and ends on a segment boundary,
which is where a sentence starts and ends, and the model cannot invent a time
that is not in the video. Long transcripts go to the model in windows.
"""
import bisect
import concurrent.futures
import json
import math
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from .config import clip_language as cfg_clip_language, llm_provider, normalize_clip_language
from .llm import GeminiFallbackExhaustedError, call_llm
from .local_scorer import (
    _collect_reaction_events,
    _extract_focus_terms,
    build_signal_anchor_candidates,
    compute_audio_signals,
    compute_heatmap_prominence,
    score_segments_locally,
)
from .signals import SIGNAL_PROMPT_RULE, StreamSignals
from .text_boundaries import (
    detect_content_type,
    refine_clip_segment_bounds,
    segment_topics_texttiling,
)

LLMFn = Callable[[str], str]

MIN_CLIP_SECONDS = 15.0
SOFT_MIN_CLIP_SECONDS = 20.0
MAX_CLIP_SECONDS = 60.0
SOFT_MAX_CLIP_SECONDS = 75.0
DEFAULT_AUTO_MIN_CLIP_SECONDS = 20.0
DEFAULT_AUTO_MAX_CLIP_SECONDS = 70.0
SOFT_GRACE_SECONDS = 8.0
WINDOW_CHARS = 16_000
WINDOW_OVERLAP_SEGMENTS = 16
ATTEMPTS = 3
LEAD_IN = 0.15
TAIL_OUT = 0.35

_REACTION_LABELS: Dict[str, str] = {
    "laugh": "LAUGH",
    "scream": "SCREAM",
    "cheer": "CHEER",
    "gasp": "GASP",
}

PROMPT = """You are a senior short-form viral video editor picking high-retention standalone clips from a transcript.

Each transcript line has: its segment number, its start time, optional audience/audio cues, then what was said.
Cues you may see:
{replay_legend}- `[LAUGH]`, `[SCREAM]`, `[CHEER]`, `[GASP]`: speaker or crowd reaction
- `[AUDIO SURGE]`: sudden vocal intensity jump or silence-to-burst moment
- `--- [TOPIC SHIFT] ---` / `--- [CHAPTER: ...] ---`: topic or chapter transition

Pick {count} distinct viral-potential clips spread across this section (return at least {target} non-overlapping clips whenever the section is long enough). Focus on MOMENTS that hook scrolling strangers:
- High-retention priority: unfiltered emotional reactions, funny banter/punchlines, bold hot takes, heated debates/conflict, surprising confessions, plot twists, tense gaming climaxes/fails, or vivid stories. Insights belong ONLY when anchored by a sharp hook and unexpected payoff (never dry lectures).
- Strictly REJECT: boring greetings/intros (especially 0:00-0:45 channel plugs or "welcome back"), sponsor reads, promo codes, "like & subscribe" reminders, or bland summaries.
- Open immediately on a hook, tension line, provocative question, or story turn (skip dead throat-clearing preamble).
- Deliver ONE complete moment/arc and close STRICTLY AFTER the payoff, answer, or punchline resolves (never stop on an unanswered question or right before a "tapi/karena/makanya/but/because" continuation).
- Match duration naturally to the moment within {low:.0f} to {high:.0f} seconds (hard min {min_s:.0f}s; soft cap {soft_high:.0f}s strictly to finish a punchline cleanly). Let snappy punchlines stay concise (20-35s) and full stories play out naturally (40-70s) without artificial padding.
{strategy_instruction}- Does not overlap another clip you pick.
{focus_instruction}
Score each clip honestly using four 0-25 sub-scores (`hook_score` first 3s scroll-stop power, `emotion_score` reaction/humor/tension/stakes, `payoff_score` strong resolution/twist, `standalone_score` understandable to a total stranger) and set `"score"` to their sum (0-100).
Set `"standalone": false` if a stranger needs prior video context to understand it, and `"story_complete": false` if it cuts off mid-explanation or before the payoff.
{language_instruction}
{context_header}
Answer with JSON only, in this shape:
{{"clips": [{{"first": <segment number>, "last": <segment number>, "peak": <optional climax segment number inside clip>, "moment_type": "<story|punchline|hot_take|conflict|revelation|climax|insight>", "hook_score": <0-25>, "emotion_score": <0-25>, "payoff_score": <0-25>, "standalone_score": <0-25>, "score": <0-100>, "title": "...", "caption": "...", "hook_opening": "<brief reason first 3s hooks viewer>", "payoff_closing": "<how clip lands/resolves cleanly>", "standalone": true, "story_complete": true}}]}}

Transcript:
{lines}
"""

TOPUP_PROMPT = """You previously selected {have} valid clip(s) from this transcript, so we still need {need} more non-overlapping viral clip(s).

Already selected time ranges (DO NOT repeat or overlap these):
{picked}

Pick {ask} NEW distinct viral moments from the unused parts of the transcript (each {low:.0f} to {high:.0f} seconds, up to {soft_high:.0f}s soft tolerance to finish the last sentence cleanly, complete standalone thoughts, never boring video intros or sponsors, non-overlapping, scored 0-100).
{strategy_instruction}{focus_instruction}{language_instruction}

Answer with JSON only, in this shape:
{{"clips": [{{"first": <segment number>, "last": <segment number>, "peak": <optional climax segment number inside clip>, "moment_type": "<story|punchline|hot_take|conflict|revelation|climax|insight>", "hook_score": <0-25>, "emotion_score": <0-25>, "payoff_score": <0-25>, "standalone_score": <0-25>, "score": <0-100>, "title": "...", "caption": "...", "hook_opening": "...", "payoff_closing": "...", "standalone": true, "story_complete": true}}]}}

Transcript:
{lines}
"""

GLOBAL_RANK_PROMPT = """You are the Head Editor making the final cut across ALL candidate clips from an entire video (content type: {content_type}{video_hint}).

Select up to {num_clips} BEST, non-overlapping, diverse viral clips from the candidate list below, ranked from strongest to weakest.
Rules:
- Read EVERY candidate's actual `transcript` text carefully. Judge by the real spoken words and audience signals (`replayed_pct`, `reactions`, `audio_peak`), NEVER blindly trust Stage 1 titles or scores.
- Prioritize irresistible opening hooks (strong first 1-2 lines), genuine emotion/humor/conflict/twists, high stakes, and complete satisfying endings.
- Ruthlessly drop candidates whose `transcript` turns out to be dull filler, slow small-talk, sponsor/promo plugs, generic channel intros, or cuts off before the payoff.
- Notice `source="audience_peak"` candidates are high-retention spikes detected directly from viewer replays/reactions: promote them if the transcript proves a real viral moment, or reject them if it is an ad/intro.
- Maximize variety: avoid picking two clips covering the same repeated point unless no better distinct moments remain.
{focus_rule}{language_instruction}

Answer with JSON only, using exact candidate `id` integers from the list:
{{"selected": [{{"id": <candidate id>, "score": <0-100>, "title": "...", "caption": "..."}}]}}

Candidates:
{candidates_json}
"""

RESCUE_PROMPT = """We need {need} more distinct non-overlapping viral clip(s) from the unused excerpts below so the user gets {target} complete clips total.

Already selected clips (DO NOT repeat or overlap these time ranges):
{picked}

Focus request: {focus_text}
Rules:
- Prioritize unused excerpts that match the focus request (directly OR closely related angles/stories from the same video if exact mentions are scarce).
- Every clip MUST be a complete, standalone viral moment targeting {low:.0f} to {high:.0f} seconds (minimum {min_s:.0f}s, up to {soft_high:.0f}s tolerance to finish the punchline/explanation cleanly).
- Never pick boring greetings/intros or cut off mid-sentence.
{language_instruction}

Answer with JSON only:
{{"clips": [{{"first": <segment number>, "last": <segment number>, "peak": <optional climax segment number>, "score": <0-100>, "title": "...", "caption": "...", "hook_opening": "...", "payoff_closing": "...", "standalone": true, "story_complete": true}}]}}

Unused Transcript Excerpts:
{lines}
"""

BOUNDARY_POLISH_PROMPT = """You are the Finishing Editor polishing exact start (`first`) and end (`last`) segment boundaries for {num_clips} selected short-form clips.

For each clip below, you are given:
- `[BEFORE]`: up to 6 segments right before the current start
- `[CLIP]`: the currently selected segments (marked `first`..`last`)
- `[AFTER]`: up to 10 segments right after the current end

Your ONLY job is to tighten or extend `first` and `last` so EVERY clip opens on an immediate scroll-stopping hook and finishes its thought/punchline completely:
1. OPENING (`first`): Look at the first 1-3 lines of `[CLIP]` and `[BEFORE]`.
   - If `[CLIP]` begins mid-sentence, with an orphan tail, or misses a 1-2 line question/setup/hook inside `[BEFORE]`, pull `first` earlier into `[BEFORE]`.
   - Conversely, if `[CLIP]` starts with dead throat-clearing or weak filler preamble ("jadi gini ya guys...", "oke lanjut...", "sebenarnya waktu itu kan...") right before the actual hook/conflict line inside `[CLIP]`, advance `first` forward so the clip opens straight on the sharp hook (keeping duration >= {min_s:.0f}s). Never pull in unrelated banter.
2. ENDING (`last`): If `[CLIP]` ends mid-explanation, on an unanswered question, on a short setup ("Oke.", "Semenit."), or right before `[AFTER]` delivers the "tapi/karena/makanya/but/because" payoff or punchline, extend `last` into `[AFTER]` until the speaker genuinely lands the point.
3. DURATION: Keep each clip between {low:.0f}s and {high:.0f}s (allowing up to {soft_high:.0f}s soft tolerance strictly so the final sentence/punchline completes naturally). Do not make clips shorter than {min_s:.0f}s.
4. Keep `first` and `last` strictly within the segment numbers shown for that clip. If the existing bounds are already crisp and complete, return the exact same `first` and `last`.

Answer with JSON only:
{{"polished": [{{"id": <clip id>, "first": <int>, "last": <int>}}]}}

Clips to polish:
{blocks}
"""

COMPILE_PROMPT = """You edit punchy short compilation videos (vertical or landscape reels).
From the numbered transcript lines below, collect ALL short, self-contained moments (each 2 to 14 seconds) that strongly match the requested theme so they can be stitched into one compilation.

Rules:
- Stay tightly aligned to the requested theme{focus_hint}. If the video mixes languages (e.g., Indonesian remarks in an English stream), match relevant spoken lines cleanly.
- Each snippet must start and end cleanly on complete thoughts without overlapping another snippet.
- Return up to {max_per_win} snippets for this window. If none match, return {{"clips": []}}.
{language_instruction}

Answer with JSON only:
{{"title": "<short compilation title>", "clips": [{{"first": <segment number>, "last": <segment number>, "score": <0-100>, "caption": "<3-7 word note>"}}]}}

Transcript:
{lines}
"""


def clip_language_instruction(lang: Optional[str] = None) -> str:
    """Build explicit title/caption output language guidance for 'id' or 'en'."""
    resolved = normalize_clip_language(lang) or cfg_clip_language()
    if resolved == "en":
        return (
            "Write every clip title (at most 8 words) and caption (1-2 plain sentences, "
            "no hashtags, no emoji) strictly in natural English. Even if parts of the "
            "transcript are in another language or non-Latin script, translate and adapt "
            "the title and caption cleanly into natural English."
        )
    return (
        "Write every clip title (at most 8 words) and caption (1-2 plain sentences, "
        "no hashtags, no emoji) strictly in natural, engaging Indonesian (Bahasa Indonesia). "
        "Even if the transcript is in English or uses non-Latin script, translate and adapt "
        "every clip title and caption cleanly into natural Indonesian."
    )

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF‍️⭐⭕⬛⬜⤴⤵]"
)
_HASHTAG = re.compile(r"(?<!\w)#\w+")
_DASH = re.compile(r"\s*[—–]\s*")


def clean_caption(caption: Optional[str]) -> str:
    """Strip emoji and hashtags, turn em and en dashes into commas."""
    if not caption:
        return ""
    text = _EMOJI.sub("", str(caption))
    text = _HASHTAG.sub("", text)
    text = _DASH.sub(", ", text)
    text = re.sub(r"([!?.,;:]),", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" ,;:")


def _windows(segments: List[Dict]) -> List[range]:
    """Split segment indexes into focused windows (adaptive up to 32k on multi-hour VODs), overlapping cleanly."""
    total_chars = sum(len(str(s.get("text") or "")) + 20 for s in segments)
    win_chars = (
        min(32_000, max(WINDOW_CHARS, math.ceil(total_chars / 6)))
        if total_chars > 96_000
        else WINDOW_CHARS
    )
    windows: List[range] = []
    start = 0
    while start < len(segments):
        size, end = 0, start
        while end < len(segments) and (end == start or size + len(segments[end]["text"]) + 16 <= win_chars):
            size += len(segments[end]["text"]) + 16
            end += 1
        windows.append(range(start, end))
        if end >= len(segments):
            break
        start = max(start + 1, end - WINDOW_OVERLAP_SEGMENTS)
    return windows


def _parse(raw: str) -> List[Dict]:
    """Read the model's JSON, tolerating code fences or text around it."""
    first, last = raw.find("{"), raw.rfind("}")
    if first < 0 or last < first:
        raise ValueError(f"no JSON object in the reply: {raw[:200]!r}")
    clips = json.loads(raw[first:last + 1]).get("clips")
    if not isinstance(clips, list):
        raise ValueError("the reply has no clips list")
    return [c for c in clips if isinstance(c, dict)]


def call_highlight_api(
    prompt: str,
    llm_fn: LLMFn = call_llm,
    cancel_event: Optional[threading.Event] = None,
) -> List[Dict]:
    """Ask the model, retrying parse/transient issues without multiplying full Gemini fallback cascades."""
    error: Optional[Exception] = None
    for attempt in range(ATTEMPTS):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        if attempt:
            time.sleep(2 * attempt)
        try:
            raw = llm_fn(prompt, cancel_event=cancel_event) if llm_fn is call_llm else llm_fn(prompt)
            return _parse(raw)
        except GeminiFallbackExhaustedError as e:
            # All Gemini fallback models already failed; do not multiply the entire cascade by ATTEMPTS.
            print(f"[highlights] Gemini fallback cascade exhausted: {e}", flush=True)
            raise RuntimeError(f"The AI model could not pick clips: {e}") from e
        except Exception as e:  # provider errors and bad JSON are both worth a retry
            if str(e) == "CANCELLED_BY_USER":
                raise
            error = e
            print(f"[highlights] attempt {attempt + 1}/{ATTEMPTS} failed: {e}", flush=True)
    raise RuntimeError(f"The AI model could not pick clips: {error}")


def _has_llm_credentials() -> bool:
    """Return True when the active LLM provider has a non-empty API key configured."""
    import os
    provider = llm_provider()
    if provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY", "").strip())
    if provider == "gemini":
        return bool(os.getenv("GEMINI_API_KEY", "").strip())
    return False


def _heatmap_max(heatmap: Optional[List[Dict]], start: float, end: float) -> float:
    if not heatmap:
        return 0.0
    best = 0.0
    for bucket in heatmap:
        bs = float(bucket.get("start", 0.0))
        be = float(bucket.get("end", 0.0))
        if be <= start or bs >= end:
            continue
        bv = float(bucket.get("value", 0.0))
        if bv > best:
            best = bv
    return best


def _heatmap_peak_time(heatmap: Optional[List[Dict]], start: float, end: float, hook_dur: float = 5.0) -> Optional[float]:
    if not heatmap or end <= start:
        return None
    best_v = 0.0
    best_mid: Optional[float] = None
    prefer_after = start + min(3.0, max(0.0, (end - start) * 0.25))
    for bucket in heatmap:
        bs = float(bucket.get("start", 0.0))
        be = float(bucket.get("end", 0.0))
        if be <= start or bs >= end:
            continue
        mid = 0.5 * (max(start, bs) + min(end, be))
        bv = float(bucket.get("value", 0.0))
        ranked = bv + (0.04 if mid >= prefer_after else 0.0)
        if bv >= 0.55 and ranked > best_v:
            best_v = ranked
            best_mid = mid
    if best_mid is None:
        return None
    hi = max(start, end - hook_dur)
    return round(max(start, min(hi, best_mid - hook_dur * 0.4)), 2)


def _is_explicit_false(value: object) -> bool:
    """True when an LLM boolean field explicitly marks a clip as False / 'false' / 'no'."""
    if value is False:
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "no", "0"):
        return True
    return False


def _strategy_instruction(content_type: str) -> str:
    if content_type == "gaming":
        return (
            "- picks genuine viral gameplay moments (tense chases, hilarious fails, clutch plays, unexpected twists, "
            "or explosive reactions) with 15-25s of setup lead-up before the climax plus aftermath reaction. "
            "`[REPLAYED XX%]` tags are ONLY an optional secondary hint; NEVER blindly pick intro/menu/sponsor spikes without real action or reaction\n"
        )
    if content_type == "listicle":
        return (
            "- keeps each clip focused on ONE complete list item or highlight between `--- [TOPIC SHIFT] ---` markers "
            "(never stitch the end of one item with the start of the next item)\n"
        )
    return (
        "- prioritizes high-retention viral moments (heated debates, funny banter, bold confessions, plot twists, "
        "shocking stories, sharp Q&A payoffs, or counter-intuitive takes), staying within `--- [TOPIC SHIFT] ---` boundaries unless the exact same story continues\n"
    )


def _to_highlight(
    clip: Dict,
    segments: List[Dict],
    window: range,
    duration: float,
    heatmap: Optional[List[Dict]] = None,
    *,
    content_type: str = "talk",
    allow_incomplete: bool = False,
    min_clip_s: float = MIN_CLIP_SECONDS,
    max_clip_s: float = MAX_CLIP_SECONDS,
    soft_max_s: float = SOFT_MAX_CLIP_SECONDS,
) -> Optional[Dict]:
    """Turn segment numbers into a clip on segment boundaries, inside the length limits."""
    if not allow_incomplete:
        if _is_explicit_false(clip.get("standalone")) or _is_explicit_false(clip.get("story_complete")):
            return None
    try:
        first, last = int(clip["first"]), int(clip["last"])
    except (KeyError, TypeError, ValueError):
        return None
    first, last = max(first, window.start), min(last, window.stop - 1)
    if first > last:
        return None
    # Snap start/end to clean complete sentences, avoiding mid-question/hanging cuts and blind chops.
    first, last = refine_clip_segment_bounds(
        segments,
        first,
        last,
        min_s=min_clip_s,
        target_max_s=max_clip_s,
        soft_max_s=soft_max_s,
        window_start=window.start,
        window_stop=window.stop,
    )
    # A little air around the words so the first and last syllables are not clipped,
    # while skipping clamp if neighbouring auto-captions intentionally overlap.
    start = max(0.0, segments[first]["start"] - LEAD_IN)
    if first > 0 and segments[first - 1]["end"] <= segments[first]["start"]:
        start = max(start, segments[first - 1]["end"])
    end = segments[last]["end"] + TAIL_OUT
    if last + 1 < len(segments) and segments[last + 1]["start"] >= segments[last]["end"]:
        end = min(end, segments[last + 1]["start"])
    if duration:
        end = min(end, duration)
    if end <= start + 0.5:
        return None
    try:
        sub_keys = ("hook_score", "emotion_score", "payoff_score", "standalone_score")
        sub_vals = [clip.get(k) for k in sub_keys]
        if all(v is not None for v in sub_vals):
            total_sub = sum(max(0.0, min(25.0, float(v))) for v in sub_vals)
            score = max(0, min(100, int(round(total_sub))))
        else:
            score = max(0, min(100, int(round(float(clip.get("score", 50))))))
    except (TypeError, ValueError):
        try:
            score = max(0, min(100, int(round(float(clip.get("score", 50))))))
        except (TypeError, ValueError):
            score = 50
    heat = _heatmap_max(heatmap, start, end)

    peak_time = _heatmap_peak_time(heatmap, start, end) if content_type == "gaming" else None
    if peak_time is None and clip.get("peak") is not None:
        try:
            pk = int(clip["peak"])
            if first <= pk <= last:
                peak_time = round(max(start, min(max(start, end - 5.0), segments[pk]["start"])), 2)
        except (TypeError, ValueError):
            pass
    if peak_time is None:
        peak_time = round(max(start, min(max(start, end - 5.0), start + (end - start) * 0.62)), 2)

    title = clean_caption(clip.get("title")) or "Highlight"
    open_txt = " ".join(str(segments[i]["text"]) for i in range(first, min(last + 1, first + 2)))[:220]
    close_txt = " ".join(str(segments[i]["text"]) for i in range(max(first, last - 1), last + 1))[:220]
    full_txt = " ".join(str(segments[i]["text"]) for i in range(first, last + 1)).strip()[:750]
    moment_type = str(clip.get("moment_type") or "").strip()[:32]
    return {
        "start_time": round(start, 2),
        "end_time": round(end, 2),
        "peak_time": peak_time,
        "heat_score": round(heat * 100),
        "score": score,
        "title": title,
        "caption": clean_caption(clip.get("caption")) or title,
        "_first_idx": first,
        "_last_idx": last,
        "_hook_opening": clean_caption(clip.get("hook_opening"))[:180],
        "_payoff_closing": clean_caption(clip.get("payoff_closing"))[:180],
        "_opening_text": open_txt,
        "_closing_text": close_txt,
        "_full_text": full_txt,
        "_moment_type": moment_type,
    }


def _anchor_to_stream_events(
    highlights: List[Dict],
    segments: List[Dict],
    signals: StreamSignals,
    *,
    soft_max_s: float,
) -> List[Dict]:
    """Pull a clip's start back to include the mediashare/donation it reacts to, and label its signals.

    The model and the boundary polish both cut on speech, so a clip often opens
    on the streamer's reaction and loses the viewer's video that caused it.
    """
    from .signals import MEDIASHARE_LEAD_IN_S

    starts = [float(seg["start"]) for seg in segments]
    out: List[Dict] = []
    for h in highlights:
        h = dict(h)
        s_t, e_t = float(h["start_time"]), float(h["end_time"])
        ev_start = signals.mediashare_start_before(s_t, e_t)
        if ev_start is not None:
            target = max(0.0, ev_start - MEDIASHARE_LEAD_IN_S)
            idx = max(0, bisect.bisect_right(starts, target) - 1)
            new_s = round(max(0.0, starts[idx] - LEAD_IN), 2)
            others = [o for o in highlights if o is not None and o.get("start_time") != h.get("start_time")]
            fits = (e_t - new_s) <= soft_max_s + 10.0
            clear = not any(float(o["end_time"]) > new_s and float(o["start_time"]) < s_t for o in others)
            if new_s < s_t and fits and clear:
                h["start_time"] = new_s
                if h.get("peak_time") is not None and float(h["peak_time"]) < new_s:
                    h["peak_time"] = new_s
        labels = signals.window_labels(float(h["start_time"]), e_t)
        if labels:
            existing = [t for t in (h.get("signal_tags") or []) if t not in labels]
            h["signal_tags"] = (labels + existing)[:3]
        out.append(h)
    return out


def _drop_overlaps(highlights: List[Dict]) -> List[Dict]:
    """Keep the higher-scored clip and reject any overlapping time ranges."""
    kept: List[Dict] = []
    for h in sorted(highlights, key=lambda h: h["score"], reverse=True):
        length = h["end_time"] - h["start_time"]
        if length <= 0:
            continue
        if all(
            min(h["end_time"], k["end_time"]) - max(h["start_time"], k["start_time"]) <= 0.0
            for k in kept
        ):
            kept.append(h)
    return kept


def _has_unused_span(highlights: List[Dict], duration: float, min_span_s: float = MIN_CLIP_SECONDS) -> bool:
    """True when there is at least one uncovered stretch long enough for a new clip."""
    if not highlights:
        return duration >= min_span_s
    cursor = 0.0
    for h in sorted(highlights, key=lambda item: item["start_time"]):
        if h["start_time"] - cursor >= min_span_s:
            return True
        cursor = max(cursor, h["end_time"])
    return (duration - cursor) >= min_span_s


def _format_ts(seconds: float) -> str:
    mins, secs = divmod(max(0.0, seconds), 60)
    return f"{int(mins):02d}:{secs:04.1f}"


def _heatmap_line_badge(
    heatmap: Optional[List[Dict]],
    start: float,
    end: float,
    *,
    content_type: str = "talk",
) -> str:
    """Return [REPLAYED XX%] inline cue using prominence filtering on talk videos and raw heat on gaming."""
    if not heatmap:
        return ""
    best_raw = 0.0
    best_eff = 0.0
    best_prom = 0.0
    for bucket in heatmap:
        bs = float(bucket.get("start", 0.0))
        be = float(bucket.get("end", 0.0))
        if be <= start or bs >= end:
            continue
        rv = float(bucket.get("value", 0.0))
        ev = float(bucket.get("eff", rv))
        pv = float(bucket.get("prom", rv))
        if rv > best_raw:
            best_raw = rv
        if ev > best_eff:
            best_eff = ev
            best_prom = pv
    if content_type == "gaming":
        return f" [REPLAYED {round(best_raw * 100)}%]" if best_raw >= 0.60 else ""
    many_buckets = len(heatmap) > 3
    if many_buckets and start < 20.0 and not (best_prom >= 0.62 and best_raw >= 0.88):
        return ""
    if (many_buckets and best_eff >= 0.60) or (not many_buckets and best_raw >= 0.60):
        return f" [REPLAYED {round(best_raw * 100)}%]"
    return ""


def _format_window_lines(
    segments: List[Dict],
    window: range,
    heatmap: Optional[List[Dict]] = None,
    *,
    include_replayed: bool = True,
    content_type: str = "talk",
    topic_boundaries: Optional[Set[int]] = None,
    chapter_starts: Optional[Dict[int, str]] = None,
    reaction_tags_by_seg: Optional[Dict[int, List[str]]] = None,
    audio_surge_segs: Optional[Set[int]] = None,
    signals: Optional[StreamSignals] = None,
) -> str:
    lines: List[str] = []
    seen_events: set = set()
    use_signals = signals is not None and signals.has_any()
    for i in window:
        if i > window.start:
            if chapter_starts and i in chapter_starts:
                lines.append(f"--- [CHAPTER: {chapter_starts[i]}] ---")
            elif topic_boundaries and i in topic_boundaries:
                lines.append("--- [TOPIC SHIFT] ---")
        seg = segments[i]
        badges: List[str] = []
        if include_replayed and heatmap:
            r_tag = _heatmap_line_badge(heatmap, seg["start"], seg["end"], content_type=content_type)
            if r_tag:
                badges.append(r_tag.strip())
        if reaction_tags_by_seg and i in reaction_tags_by_seg:
            for lbl in reaction_tags_by_seg[i][:2]:
                badges.append(f"[{lbl}]")
        if audio_surge_segs and i in audio_surge_segs:
            badges.append("[AUDIO SURGE]")
        if use_signals:
            sig_tag = signals.line_tags(seg["start"], seg["end"], seen_events=seen_events)
            if sig_tag:
                badges.append(sig_tag)
        tag_str = (" " + " ".join(badges)) if badges else ""
        lines.append(f"{i} [{_format_ts(seg['start'])}]{tag_str} {seg['text']}")
    return "\n".join(lines)


def _strip_internal_fields(items: List[Dict]) -> List[Dict]:
    return [{k: v for k, v in h.items() if not str(k).startswith("_")} for h in items]


def _global_rank_candidates(
    candidates: List[Dict],
    *,
    num_clips: int,
    content_type: str,
    clean_focus: str,
    lang_rule: str,
    llm_fn: LLMFn,
    cancel_event: Optional[threading.Event] = None,
    video_title: str = "",
    reaction_tags_by_seg: Optional[Dict[int, List[str]]] = None,
    audio_surge_segs: Optional[Set[int]] = None,
) -> List[Dict]:
    """Stage 2 Head-Editor ranking across all candidates reading full clip transcripts and signals."""
    if len(candidates) <= 1:
        return candidates
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")

    sorted_cands = sorted(candidates, key=lambda h: h["score"], reverse=True)
    pool_limit = max(20, num_clips * 3)
    pool = sorted_cands[:pool_limit]
    # Keep signal-anchored safety-net candidates visible to Stage 2 even when pool is full.
    pool_ids = {id(c) for c in pool}
    for extra in sorted_cands[pool_limit:]:
        if extra.get("_from_signal_anchor") and id(extra) not in pool_ids and len(pool) < pool_limit + 3:
            pool.append(extra)
            pool_ids.add(id(extra))

    compact = []
    for cid, h in enumerate(pool):
        f_idx = h.get("_first_idx")
        l_idx = h.get("_last_idx")
        rx_labels: List[str] = []
        has_aud_peak = bool(h.get("_audio_peak"))
        if isinstance(f_idx, int) and isinstance(l_idx, int):
            if reaction_tags_by_seg:
                seen_rx: Set[str] = set()
                for si in range(f_idx, l_idx + 1):
                    for lbl in reaction_tags_by_seg.get(si, ()):
                        if lbl not in seen_rx:
                            seen_rx.add(lbl)
                            rx_labels.append(lbl)
            if audio_surge_segs and not has_aud_peak:
                has_aud_peak = any(si in audio_surge_segs for si in range(f_idx, l_idx + 1))

        transcript_body = h.get("_full_text") or " ... ".join(
            part for part in (h.get("_opening_text") or "", h.get("_closing_text") or "") if part
        )
        entry: Dict = {
            "id": cid,
            "time": f"{_format_ts(h['start_time'])}-{_format_ts(h['end_time'])}",
            "duration_s": round(h["end_time"] - h["start_time"], 1),
            "stage1_score": h["score"],
            "source": "audience_peak" if h.get("_from_signal_anchor") else "llm",
            "title": h.get("title", ""),
            "transcript": transcript_body,
        }
        if h.get("_moment_type"):
            entry["moment_type"] = h["_moment_type"]
        if h.get("heat_score"):
            entry["replayed_pct"] = h["heat_score"]
        if rx_labels:
            entry["reactions"] = rx_labels[:4]
        if has_aud_peak:
            entry["audio_peak"] = True
        if h.get("_stream_signals"):
            entry["stream_signals"] = list(h["_stream_signals"])
        compact.append(entry)

    focus_rule = (
        f"- STRICT MOMENT FOCUS: Keep ONLY candidates directly relevant to: {clean_focus}. "
        "Reject off-topic candidates even if their stage1_score is high.\n"
        if clean_focus
        else ""
    )
    if any("stream_signals" in c for c in compact):
        focus_rule += (
            "- `stream_signals` mark moments the live audience reacted to (Mediashare = streamer reacting to a "
            "viewer's paid media, Donation = paid alert, Chat Spike = chat exploded). Prefer them over "
            "similar candidates without signals.\n"
        )
    video_hint = f", title: {video_title[:80]}" if video_title else ""
    prompt = GLOBAL_RANK_PROMPT.format(
        content_type=content_type,
        video_hint=video_hint,
        num_clips=num_clips,
        focus_rule=focus_rule,
        language_instruction=lang_rule,
        candidates_json=json.dumps(compact, ensure_ascii=False),
    )
    try:
        raw = llm_fn(prompt, cancel_event=cancel_event) if llm_fn is call_llm else llm_fn(prompt)
        first, last_brace = raw.find("{"), raw.rfind("}")
        if first < 0 or last_brace < first:
            return pool[:num_clips]
        payload = json.loads(raw[first : last_brace + 1])
        selected = payload.get("selected")
        if not isinstance(selected, list) or not selected:
            return pool[:num_clips]
        reranked: List[Dict] = []
        seen_ids: Set[int] = set()
        for item in selected:
            if not isinstance(item, dict):
                continue
            try:
                cid = int(item["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if cid < 0 or cid >= len(pool) or cid in seen_ids:
                continue
            seen_ids.add(cid)
            chosen = dict(pool[cid])
            if item.get("score") is not None:
                try:
                    chosen["score"] = max(0, min(100, int(round(float(item["score"])))))
                except (TypeError, ValueError):
                    pass
            if item.get("title"):
                chosen["title"] = clean_caption(item.get("title")) or chosen["title"]
            if item.get("caption"):
                chosen["caption"] = clean_caption(item.get("caption")) or chosen["caption"]
            reranked.append(chosen)
            if len(reranked) >= num_clips:
                break
        if reranked:
            if not clean_focus and len(reranked) < num_clips:
                for cid, cand in enumerate(pool):
                    if len(reranked) >= num_clips:
                        break
                    if cid in seen_ids:
                        continue
                    cs, ce = cand["start_time"], cand["end_time"]
                    if any(cs < h["end_time"] and h["start_time"] < ce for h in reranked):
                        continue
                    reranked.append(dict(cand))
            reranked.sort(key=lambda x: x["score"], reverse=True)
            return reranked
    except Exception as exc:
        if str(exc) == "CANCELLED_BY_USER":
            raise
        print(f"[highlights/stage2] global rank fallback to stage 1: {exc}", flush=True)
    return pool[:num_clips]


def _rescue_missing_highlights(
    segments: List[Dict],
    existing: List[Dict],
    *,
    target: int,
    duration: float,
    clean_focus: str,
    content_type: str,
    lang_rule: str,
    llm_fn: LLMFn,
    heatmap: Optional[List[Dict]],
    min_clip_s: float,
    max_clip_s: float,
    soft_max_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> List[Dict]:
    """Post-Stage-2 rescue pass when Stage 2 / focus filtering left fewer clips than requested."""
    need = target - len(existing)
    if need <= 0 or not _has_unused_span(existing, duration, min_span_s=min_clip_s):
        return existing
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")

    n = len(segments)
    used_ranges = [(float(h["start_time"]), float(h["end_time"])) for h in existing]

    def _overlaps_used(s_t: float, e_t: float) -> bool:
        return any(min(e_t, ue) - max(s_t, us) > 0.0 for us, ue in used_ranges)

    # Gather unused segment indices, prioritizing neighborhoods around focus keyword/stem hits
    focus_terms = _extract_focus_terms(clean_focus) if clean_focus else []
    anchor_idxs: List[int] = []
    if focus_terms:
        for i, seg in enumerate(segments):
            if _overlaps_used(float(seg["start"]), float(seg["end"])):
                continue
            low = str(seg.get("text") or "").lower()
            if any(term in low for term in focus_terms):
                if not anchor_idxs or float(seg["start"]) - float(segments[anchor_idxs[-1]]["start"]) >= 35.0:
                    anchor_idxs.append(i)

    excerpt_ranges: List[Tuple[int, int]] = []
    for a_idx in anchor_idxs[:12]:
        anchor_t = float(segments[a_idx]["start"])
        lo = a_idx
        while lo > 0 and anchor_t - float(segments[lo - 1]["start"]) <= 45.0:
            if _overlaps_used(float(segments[lo - 1]["start"]), float(segments[lo - 1]["end"])):
                break
            lo -= 1
        hi = a_idx
        while hi + 1 < n and float(segments[hi + 1]["end"]) - anchor_t <= 55.0:
            if _overlaps_used(float(segments[hi + 1]["start"]), float(segments[hi + 1]["end"])):
                break
            hi += 1
        if float(segments[hi]["end"]) - float(segments[lo]["start"]) >= min_clip_s * 0.85:
            excerpt_ranges.append((lo, hi))

    # If few or no direct keyword neighborhoods exist, add broad unused stretches across the video
    if len(excerpt_ranges) < need + 1:
        seg_cursor = 0
        while seg_cursor < n and len(excerpt_ranges) < max(6, need * 3):
            while seg_cursor < n and _overlaps_used(float(segments[seg_cursor]["start"]), float(segments[seg_cursor]["end"])):
                seg_cursor += 1
            if seg_cursor >= n:
                break
            lo = seg_cursor
            hi = lo
            while hi + 1 < n and not _overlaps_used(float(segments[hi + 1]["start"]), float(segments[hi + 1]["end"])):
                if float(segments[hi + 1]["end"]) - float(segments[lo]["start"]) > 150.0:
                    break
                hi += 1
            if float(segments[hi]["end"]) - float(segments[lo]["start"]) >= min_clip_s:
                excerpt_ranges.append((lo, hi))
            seg_cursor = hi + 1

    if not excerpt_ranges:
        return existing

    # Merge overlapping excerpt index spans and cap total prompt size cleanly
    excerpt_ranges.sort()
    merged_ex: List[Tuple[int, int]] = []
    for lo, hi in excerpt_ranges:
        if merged_ex and lo <= merged_ex[-1][1] + 2:
            merged_ex[-1] = (merged_ex[-1][0], max(merged_ex[-1][1], hi))
        else:
            merged_ex.append((lo, hi))

    lines_parts: List[str] = []
    char_budget = 0
    for lo, hi in merged_ex:
        block = _format_window_lines(segments, range(lo, hi + 1), heatmap=None, include_replayed=False)
        if char_budget + len(block) > WINDOW_CHARS and lines_parts:
            break
        lines_parts.append(block)
        char_budget += len(block)

    picked_lines = "\n".join(
        f"- {_format_ts(h['start_time'])} - {_format_ts(h['end_time'])}: {h.get('title', 'Highlight')}"
        for h in sorted(existing, key=lambda item: item["start_time"])
    ) or "(none)"

    prompt = RESCUE_PROMPT.format(
        need=need,
        target=target,
        picked=picked_lines,
        focus_text=clean_focus or "Most viral moments from this video",
        low=min_clip_s,
        high=max_clip_s,
        min_s=min_clip_s,
        soft_high=soft_max_s,
        language_instruction=lang_rule,
        lines="\n--- [EXCERPT BREAK] ---\n".join(lines_parts),
    )
    try:
        rescued_raw = call_highlight_api(prompt, llm_fn=llm_fn, cancel_event=cancel_event)
    except Exception as exc:
        if str(exc) == "CANCELLED_BY_USER":
            raise
        print(f"[highlights/rescue] skipped ({exc})", flush=True)
        return existing

    full_win = range(0, n)
    combined = list(existing)
    for rc in rescued_raw:
        hl = _to_highlight(
            rc,
            segments,
            full_win,
            duration,
            heatmap=heatmap,
            content_type=content_type,
            allow_incomplete=True,
            min_clip_s=min_clip_s,
            max_clip_s=soft_max_s,
            soft_max_s=soft_max_s,
        )
        if hl and (hl["end_time"] - hl["start_time"]) >= min_clip_s * 0.85:
            combined.append(hl)
    deduped = _drop_overlaps(combined)
    deduped.sort(key=lambda h: h["score"], reverse=True)
    return deduped[:target]


def _polish_clip_boundaries(
    highlights: List[Dict],
    segments: List[Dict],
    *,
    duration: float,
    min_clip_s: float,
    max_clip_s: float,
    soft_max_s: float,
    llm_fn: LLMFn,
    cancel_event: Optional[threading.Event] = None,
) -> List[Dict]:
    """Stage 3 Finishing Editor pass: inspect 6 segs before + 10 segs after each clip to nail exact bounds."""
    if not highlights or not segments:
        return highlights
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("CANCELLED_BY_USER")

    n = len(segments)
    blocks: List[str] = []
    indexed_bounds: List[Tuple[int, int]] = []
    for cid, h in enumerate(highlights):
        orig_first = h.get("_first_idx")
        orig_last = h.get("_last_idx")
        if orig_first is None or orig_last is None:
            # Recover approximate segment indices from start_time/end_time if missing
            s_t = float(h["start_time"])
            e_t = float(h["end_time"])
            orig_first = min(range(n), key=lambda i: abs(float(segments[i]["start"]) - s_t))
            orig_last = min(range(n), key=lambda i: abs(float(segments[i]["end"]) - e_t))
        orig_first = max(0, min(n - 1, int(orig_first)))
        orig_last = max(orig_first, min(n - 1, int(orig_last)))
        indexed_bounds.append((orig_first, orig_last))

        ctx_lo = max(0, orig_first - 6)
        ctx_hi = min(n - 1, orig_last + 10)
        lines: List[str] = [
            f"=== CLIP id={cid} (current first={orig_first}, last={orig_last}, dur={h['end_time'] - h['start_time']:.1f}s) ==="
        ]
        if ctx_lo < orig_first:
            lines.append("[BEFORE]")
            for i in range(ctx_lo, orig_first):
                lines.append(f"{i} [{_format_ts(segments[i]['start'])}] {segments[i]['text']}")
        lines.append("[CLIP]")
        for i in range(orig_first, orig_last + 1):
            lines.append(f"{i} [{_format_ts(segments[i]['start'])}] {segments[i]['text']}")
        if orig_last < ctx_hi:
            lines.append("[AFTER]")
            for i in range(orig_last + 1, ctx_hi + 1):
                lines.append(f"{i} [{_format_ts(segments[i]['start'])}] {segments[i]['text']}")
        blocks.append("\n".join(lines))

    prompt = BOUNDARY_POLISH_PROMPT.format(
        num_clips=len(highlights),
        low=min_clip_s,
        high=max_clip_s,
        min_s=min_clip_s,
        soft_high=soft_max_s,
        blocks="\n\n".join(blocks),
    )
    try:
        raw = llm_fn(prompt, cancel_event=cancel_event) if llm_fn is call_llm else llm_fn(prompt)
        b0, b1 = raw.find("{"), raw.rfind("}")
        if b0 < 0 or b1 < b0:
            return highlights
        payload = json.loads(raw[b0 : b1 + 1])
        polished_items = payload.get("polished")
        if not isinstance(polished_items, list):
            return highlights
    except Exception as exc:
        if str(exc) == "CANCELLED_BY_USER":
            raise
        print(f"[highlights/stage3] boundary polish fallback to stage 2 ({exc})", flush=True)
        return highlights

    updates: Dict[int, Tuple[int, int]] = {}
    for item in polished_items:
        if not isinstance(item, dict):
            continue
        try:
            cid = int(item["id"])
            nf = int(item["first"])
            nl = int(item["last"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= cid < len(highlights):
            orig_f, orig_l = indexed_bounds[cid]
            nf = max(max(0, orig_f - 6), min(min(n - 1, orig_l), nf))
            nl = max(nf, min(min(n - 1, orig_l + 10), nl))
            updates[cid] = (nf, nl)

    if not updates:
        return highlights

    polished_out = [dict(h) for h in highlights]
    for cid, (nf, nl) in updates.items():
        # Run linguistic safety net so Stage 3 never introduces a hanging ending or exceeds soft_max_s
        rf, rl = refine_clip_segment_bounds(
            segments,
            nf,
            nl,
            min_s=min_clip_s,
            target_max_s=max_clip_s,
            soft_max_s=soft_max_s,
            window_start=0,
            window_stop=n,
        )
        new_start = max(0.0, float(segments[rf]["start"]) - LEAD_IN)
        if rf > 0 and float(segments[rf - 1]["end"]) <= float(segments[rf]["start"]):
            new_start = max(new_start, float(segments[rf - 1]["end"]))
        new_end = float(segments[rl]["end"]) + TAIL_OUT
        if rl + 1 < n and float(segments[rl + 1]["start"]) >= float(segments[rl]["end"]):
            new_end = min(new_end, float(segments[rl + 1]["start"]))
        if duration:
            new_end = min(new_end, duration)
        if new_end - new_start < min_clip_s * 0.75 or new_end - new_start > soft_max_s + 1.5:
            continue
        # Reject edit if it would overlap any other selected clip
        collides = any(
            oid != cid
            and min(new_end, float(polished_out[oid]["end_time"]))
            - max(new_start, float(polished_out[oid]["start_time"]))
            > 0.0
            for oid in range(len(polished_out))
        )
        if collides:
            continue
        polished_out[cid]["start_time"] = round(new_start, 2)
        polished_out[cid]["end_time"] = round(new_end, 2)
        polished_out[cid]["_first_idx"] = rf
        polished_out[cid]["_last_idx"] = rl
        old_peak = float(polished_out[cid].get("peak_time") or new_start)
        if not (new_start <= old_peak <= new_end):
            polished_out[cid]["peak_time"] = round(
                max(new_start, min(max(new_start, new_end - 5.0), new_start + (new_end - new_start) * 0.62)),
                2,
            )
    return polished_out


def _get_compile_highlights(
    segments: List[Dict],
    windows: List[range],
    duration: float,
    lang_rule: str,
    llm_fn: LLMFn,
    heatmap: Optional[List[Dict]],
    focus_prompt: Optional[str],
    cancel_event: Optional[threading.Event],
) -> List[Dict]:
    """Gather tight 2-14s snippets matching focus_prompt and combine chronologically."""
    clean_focus = " ".join(str(focus_prompt or "").split())[:240]
    focus_hint = f" ({clean_focus})" if clean_focus else ""
    max_per_win = max(4, min(10, 12 // max(1, len(windows)) + 2))
    snips: List[Dict] = []
    titles: List[str] = []
    err: Optional[Exception] = None

    for window in windows:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        prompt = COMPILE_PROMPT.format(
            focus_hint=focus_hint,
            max_per_win=max_per_win,
            language_instruction=lang_rule,
            lines=_format_window_lines(segments, window, heatmap=heatmap),
        )
        try:
            raw = llm_fn(prompt, cancel_event=cancel_event) if llm_fn is call_llm else llm_fn(prompt)
            first, last_brace = raw.find("{"), raw.rfind("}")
            payload = json.loads(raw[first : last_brace + 1]) if first >= 0 and last_brace >= first else {}
            if isinstance(payload.get("title"), str) and payload["title"].strip():
                titles.append(clean_caption(payload["title"]) or payload["title"].strip())
            clips = payload.get("clips") or []
        except Exception as exc:
            if str(exc) == "CANCELLED_BY_USER":
                raise
            err = exc
            continue

        for c in clips:
            if not isinstance(c, dict):
                continue
            try:
                a, b = int(c["first"]), int(c["last"])
            except (KeyError, TypeError, ValueError):
                continue
            a, b = max(a, window.start), min(b, window.stop - 1)
            if a > b:
                continue
            while b > a and segments[b]["end"] - segments[a]["start"] > 14.0:
                b -= 1
            s = max(0.0, segments[a]["start"] - 0.15)
            e = min(duration, segments[b]["end"] + 0.25)
            if e - s < 1.8:
                continue
            try:
                sc = max(0, min(100, int(round(float(c.get("score", 70))))))
            except (TypeError, ValueError):
                sc = 70
            hv = _heatmap_max(heatmap, s, e)
            blended = min(100, int(round(sc * 0.85 + hv * 100.0 * 0.15))) if hv >= 0.55 else sc
            note = clean_caption(c.get("caption")) or segments[a]["text"][:60]
            snips.append({"start": round(s, 2), "end": round(e, 2), "score": blended, "heat": hv, "note": note})

    if not snips and err:
        raise RuntimeError(f"The AI model could not build compilation clips: {err}") from err
    if not snips:
        return []

    snips.sort(key=lambda x: x["score"], reverse=True)
    picked: List[Dict] = []
    acc = 0.0
    for sp in snips:
        if any(not (sp["end"] <= o["start"] or sp["start"] >= o["end"]) for o in picked):
            continue
        picked.append(sp)
        acc += sp["end"] - sp["start"]
        if len(picked) >= 12 or acc >= 55.0:
            break
    picked.sort(key=lambda x: x["start"])
    merged: List[Dict] = []
    for sp in picked:
        if merged and sp["start"] - merged[-1]["end"] < 1.2 and sp["end"] - merged[-1]["start"] <= 16.0:
            merged[-1]["end"] = sp["end"]
            merged[-1]["score"] = max(merged[-1]["score"], sp["score"])
            merged[-1]["heat"] = max(merged[-1]["heat"], sp["heat"])
        else:
            merged.append(dict(sp))

    avg_sc = int(round(sum(x["score"] for x in merged) / len(merged)))
    best_p = max(merged, key=lambda x: (x["heat"], x["score"]))
    title = titles[0] if titles else (clean_focus[:56] if clean_focus else "Compilation Highlight")
    return [{
        "start_time": merged[0]["start"],
        "end_time": merged[-1]["end"],
        "peak_time": best_p["start"],
        "score": avg_sc,
        "title": title,
        "caption": f"{len(merged)} segments ({round(acc)}s)",
        "segments": [{"start": x["start"], "end": x["end"], "note": x["note"]} for x in merged],
        "is_compilation": True,
    }]


def get_highlights(
    transcript: Dict,
    num_clips: int = 3,
    llm_fn: Optional[LLMFn] = None,
    clip_language: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    heatmap: Optional[List[Dict]] = None,
    focus_prompt: Optional[str] = None,
    compile_mode: bool = False,
    media_path: Optional[str] = None,
    zero_api: Optional[bool] = None,
    min_clip_s: Optional[float] = None,
    max_clip_s: Optional[float] = None,
    polish_boundaries: bool = False,
    video_title: Optional[str] = None,
    video_channel: Optional[str] = None,
    chapters: Optional[List[Dict]] = None,
    signals: Optional[StreamSignals] = None,
) -> Dict:
    """Return {"highlights": [...]} sorted by score, using LLM or Zero-API local scoring."""
    if signals is not None and not signals.has_any():
        signals = None
    resolved_llm_fn = llm_fn or call_llm
    lang_code = normalize_clip_language(clip_language) or cfg_clip_language()
    lang_rule = clip_language_instruction(lang_code)
    segments = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": str(s.get("text", "")).strip()}
        for s in transcript.get("segments", [])
        if str(s.get("text", "")).strip()
    ]
    if not segments:
        return {"highlights": []}
    duration = float(transcript.get("duration") or segments[-1]["end"])
    topic_bounds = segment_topics_texttiling(segments)
    topic_bound_set = set(topic_bounds)
    content_type = detect_content_type(segments, duration, heatmap=heatmap, topic_boundaries=topic_bounds)

    # Compute optional local acoustic signals once if media file is already available (0 extra downloads)
    audio_signals: Optional[Tuple[List[float], List[float], List[float]]] = None
    if media_path and os.path.isfile(media_path):
        audio_signals = compute_audio_signals(media_path, duration)

    # Resolve target clip duration window (+8s soft grace for finishing sentences/punchlines cleanly)
    explicit_bounds = min_clip_s is not None or max_clip_s is not None
    if explicit_bounds:
        req_min = float(min_clip_s if min_clip_s is not None else DEFAULT_AUTO_MIN_CLIP_SECONDS)
        req_max = float(max_clip_s if max_clip_s is not None else DEFAULT_AUTO_MAX_CLIP_SECONDS)
        eff_min_s = min(req_min, max(12.0, duration * 0.70)) if duration > 0 else req_min
        eff_max_s = max(eff_min_s + 5.0, req_max)
        eff_soft_max_s = min(98.0, eff_max_s + SOFT_GRACE_SECONDS)
    else:
        eff_min_s = MIN_CLIP_SECONDS
        eff_max_s = MAX_CLIP_SECONDS
        eff_soft_max_s = SOFT_MAX_CLIP_SECONDS

    # Use local Zero-API engine when explicitly requested, configured as LLM_PROVIDER=local, or when no API key is set
    use_zero_api = bool(zero_api) or (
        zero_api is None and resolved_llm_fn is call_llm and (llm_provider() == "local" or not _has_llm_credentials())
    )
    if use_zero_api:
        local_min_s = eff_min_s if explicit_bounds else DEFAULT_AUTO_MIN_CLIP_SECONDS
        local_max_s = eff_max_s if explicit_bounds else DEFAULT_AUTO_MAX_CLIP_SECONDS
        print(
            f"[highlights/zero-api] Scoring highlights locally (type={content_type}, "
            f"target={local_min_s:.0f}-{local_max_s:.0f}s, topics={len(topic_bounds)})",
            flush=True,
        )
        local_picks = score_segments_locally(
            segments,
            duration=duration,
            num_clips=num_clips,
            min_clip_s=local_min_s,
            max_clip_s=local_max_s,
            heatmap=heatmap,
            media_path=media_path,
            focus_prompt=focus_prompt,
            compile_mode=compile_mode,
            clip_language=lang_code,
            reactions=transcript.get("reactions"),
            chapters=chapters,
            audio_signals=audio_signals,
            signals=signals,
        )
        return {"highlights": local_picks, "mode": "zero_api", "content_type": content_type}

    windows = _windows(segments)
    if compile_mode:
        compiled = _get_compile_highlights(
            segments, windows, duration, lang_rule, resolved_llm_fn, heatmap, focus_prompt, cancel_event
        )
        return {"highlights": compiled, "mode": "compile", "content_type": content_type}

    target = min(num_clips, max(1, int(duration // max(12.0, eff_min_s))))
    wanted = min(28, max(num_clips * 2 + 2, 8))
    clean_focus = " ".join(str(focus_prompt or "").split())[:240]
    focus_instruction = f"- MUST focus specifically on moments matching: {clean_focus}\n" if clean_focus else ""
    strategy_rule = _strategy_instruction(content_type)
    if signals is not None:
        strategy_rule += SIGNAL_PROMPT_RULE
    include_replayed = bool(heatmap) and content_type != "listicle"
    enriched_heatmap = compute_heatmap_prominence(heatmap) if include_replayed else []
    prompt_low = eff_min_s if explicit_bounds else (SOFT_MIN_CLIP_SECONDS if duration >= 28.0 else MIN_CLIP_SECONDS)
    prompt_high = eff_max_s if explicit_bounds else DEFAULT_AUTO_MAX_CLIP_SECONDS
    prompt_soft_high = eff_soft_max_s

    # Map chapters, reaction markers, and vocal audio surges to segment indexes for LLM cues
    seg_starts = [float(s["start"]) for s in segments]
    n_segs = len(segments)
    chapter_starts: Dict[int, str] = {}
    if chapters:
        for ch in chapters:
            cs = float(ch.get("start", 0.0))
            ct = " ".join(str(ch.get("title") or "").split()).strip()[:80]
            if ct and cs >= 1.0 and n_segs > 0:
                idx = max(0, min(n_segs - 1, bisect.bisect_right(seg_starts, cs) - 1))
                chapter_starts.setdefault(idx, ct)

    reaction_tags_by_seg: Dict[int, List[str]] = {}
    rx_events = _collect_reaction_events(segments, transcript.get("reactions"))
    if rx_events and n_segs > 0:
        for ts, kind, _w in rx_events:
            lbl = _REACTION_LABELS.get(kind)
            if not lbl:
                continue
            si = max(0, min(n_segs - 1, bisect.bisect_right(seg_starts, ts) - 1))
            if ts <= float(segments[si]["end"]) + 1.5:
                bucket = reaction_tags_by_seg.setdefault(si, [])
                if lbl not in bucket:
                    bucket.append(lbl)

    audio_surge_segs: Set[int] = set()
    if audio_signals is not None:
        loud, excite, burst = audio_signals
        if any(v > 0.0 for v in loud) or any(v > 0.0 for v in burst):
            n_aud = min(len(loud), len(excite), len(burst))
            scored_aud: List[Tuple[float, int]] = []
            for si, seg in enumerate(segments):
                lo = max(0, int(math.floor(float(seg["start"]))))
                hi = min(n_aud, max(lo + 1, int(math.ceil(float(seg["end"])))))
                if lo >= hi:
                    continue
                peak_combo = max(0.50 * loud[k] + 0.25 * excite[k] + 0.25 * burst[k] for k in range(lo, hi))
                peak_burst = max(burst[k] for k in range(lo, hi))
                if peak_combo >= 0.65 or peak_burst >= 0.72:
                    scored_aud.append((max(peak_combo, peak_burst), si))
            scored_aud.sort(reverse=True)
            for _sc, si in scored_aud[: max(6, int(n_segs * 0.08))]:
                audio_surge_segs.add(si)

    context_lines: List[str] = []
    clean_vtitle = " ".join(str(video_title or "").split()).strip()[:120]
    clean_vchan = " ".join(str(video_channel or "").split()).strip()[:80]
    if clean_vtitle or clean_vchan:
        meta_parts = []
        if clean_vtitle:
            meta_parts.append(f"Title: {clean_vtitle}")
        if clean_vchan:
            meta_parts.append(f"Channel: {clean_vchan}")
        meta_parts.append(f"Content type: {content_type}")
        context_lines.append("Video context: " + " | ".join(meta_parts))
    if chapters:
        chap_summary = ", ".join(
            f"{_format_ts(float(c.get('start', 0.0)))} {str(c.get('title') or '')[:35]}"
            for c in chapters[:15]
        )
        if chap_summary:
            context_lines.append(f"Chapters: {chap_summary}")
    context_header = ("\n".join(context_lines) + "\n") if context_lines else ""

    def _run_stage1_window(win_idx: int, window: range):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("CANCELLED_BY_USER")
        span = segments[window.stop - 1]["end"] - segments[window.start]["start"]
        count = wanted if len(windows) == 1 else min(14, max(4, math.ceil(wanted * span / max(duration, 1)) + 1))
        win_target = target if len(windows) == 1 else min(count, max(2, math.ceil(target * span / max(duration, 1))))
        lines = _format_window_lines(
            segments,
            window,
            heatmap=enriched_heatmap if include_replayed else None,
            include_replayed=include_replayed,
            content_type=content_type,
            topic_boundaries=topic_bound_set if content_type != "gaming" else None,
            chapter_starts=chapter_starts or None,
            reaction_tags_by_seg=reaction_tags_by_seg or None,
            audio_surge_segs=audio_surge_segs or None,
            signals=signals,
        )
        replay_legend = (
            "- `[REPLAYED XX%]`: Most Replayed viewer spike on YouTube\n"
            if include_replayed
            else ""
        )
        prompt = PROMPT.format(
            replay_legend=replay_legend,
            count=count,
            target=win_target,
            low=prompt_low,
            high=prompt_high,
            min_s=eff_min_s,
            soft_high=prompt_soft_high,
            strategy_instruction=strategy_rule,
            focus_instruction=focus_instruction,
            language_instruction=lang_rule,
            context_header=context_header,
            lines=lines,
        )
        clips = call_highlight_api(prompt, llm_fn=resolved_llm_fn, cancel_event=cancel_event)
        strict = [
            h
            for h in (
                _to_highlight(
                    c, segments, window, duration, heatmap=heatmap, content_type=content_type,
                    min_clip_s=eff_min_s, max_clip_s=eff_max_s, soft_max_s=eff_soft_max_s,
                )
                for c in clips
            )
            if h
        ]
        fallback = [
            h
            for h in (
                _to_highlight(
                    c, segments, window, duration, heatmap=heatmap, content_type=content_type,
                    allow_incomplete=True, min_clip_s=eff_min_s, max_clip_s=eff_max_s, soft_max_s=eff_soft_max_s,
                )
                for c in clips
            )
            if h
        ]
        return win_idx, window, strict, fallback

    found: List[Dict] = []
    fallback_pool: List[Dict] = []
    succeeded_windows: List[range] = []
    error: Optional[Exception] = None

    if len(windows) <= 1:
        for wi, window in enumerate(windows):
            try:
                _, w_obj, strict_hits, fb_hits = _run_stage1_window(wi, window)
                succeeded_windows.append(w_obj)
                found.extend(strict_hits)
                fallback_pool.extend(fb_hits)
            except RuntimeError as e:
                if str(e) == "CANCELLED_BY_USER":
                    raise
                error = e
    else:
        max_workers = min(5, len(windows))
        win_results: Dict[int, tuple] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_run_stage1_window, wi, w): wi for wi, w in enumerate(windows)}
            for fut in concurrent.futures.as_completed(futures):
                wi = futures[fut]
                try:
                    win_results[wi] = fut.result()
                except RuntimeError as e:
                    if str(e) == "CANCELLED_BY_USER":
                        raise
                    error = e
        for wi in sorted(win_results.keys()):
            _, w_obj, strict_hits, fb_hits = win_results[wi]
            succeeded_windows.append(w_obj)
            found.extend(strict_hits)
            fallback_pool.extend(fb_hits)

    if not found and fallback_pool:
        # Only fall back if every single clip in the transcript was flagged incomplete.
        found = fallback_pool
    if not found and error:
        raise error
    highlights = _drop_overlaps(found)

    # Top up once if the model returned fewer non-overlapping clips than requested
    # and the transcript still has at least one unused stretch >= eff_min_s.
    if 0 < len(highlights) < target and succeeded_windows and _has_unused_span(highlights, duration, min_span_s=eff_min_s):
        for window in succeeded_windows:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("CANCELLED_BY_USER")
            missing = target - len(highlights)
            if missing <= 0:
                break
            picked_lines = "\n".join(
                f"- {_format_ts(h['start_time'])} - {_format_ts(h['end_time'])}: {h.get('title', 'Highlight')}"
                for h in sorted(highlights, key=lambda item: item["start_time"])
            )
            topup_prompt = TOPUP_PROMPT.format(
                have=len(highlights),
                need=missing,
                ask=min(12, missing + 2),
                picked=picked_lines,
                low=prompt_low,
                high=prompt_high,
                soft_high=prompt_soft_high,
                strategy_instruction=strategy_rule,
                focus_instruction=focus_instruction,
                language_instruction=lang_rule,
                lines=_format_window_lines(
                    segments,
                    window,
                    heatmap=enriched_heatmap if include_replayed else None,
                    include_replayed=include_replayed,
                    content_type=content_type,
                    topic_boundaries=topic_bound_set if content_type != "gaming" else None,
                    chapter_starts=chapter_starts or None,
                    reaction_tags_by_seg=reaction_tags_by_seg or None,
                    audio_surge_segs=audio_surge_segs or None,
                    signals=signals,
                ),
            )
            try:
                extra_clips = call_highlight_api(topup_prompt, llm_fn=resolved_llm_fn, cancel_event=cancel_event)
            except RuntimeError as e:
                if str(e) == "CANCELLED_BY_USER":
                    raise
                continue
            found += [
                h
                for h in (
                    _to_highlight(
                        c, segments, window, duration, heatmap=heatmap, content_type=content_type,
                        min_clip_s=eff_min_s, max_clip_s=eff_max_s, soft_max_s=eff_soft_max_s,
                    )
                    for c in extra_clips
                )
                if h
            ]
            highlights = _drop_overlaps(found)

    # Hybrid Signal-Anchored Safety Net (0 extra LLM calls):
    # inject top uncovered Most Replayed / Reaction spikes into Stage 2 so missed viral moments compete fairly.
    if not clean_focus and polish_boundaries and len(segments) >= 8 and (heatmap or transcript.get("reactions")):
        safety_cands = build_signal_anchor_candidates(
            segments,
            duration,
            highlights,
            heatmap=heatmap,
            reactions=transcript.get("reactions"),
            min_clip_s=eff_min_s,
            max_clip_s=eff_max_s,
            limit=3,
        )
        if safety_cands:
            highlights.extend(safety_cands)

    if signals is not None:
        for h in highlights:
            labels = signals.window_labels(h["start_time"], h["end_time"])
            if labels:
                h["_stream_signals"] = labels

    # Stage 2 Global Head-Editor Ranking: read full clip transcripts and real audience signals
    if (
        len(highlights) > num_clips
        or (clean_focus and len(highlights) >= 2)
        or (polish_boundaries and len(highlights) >= 2 and any(h.get("_from_signal_anchor") for h in highlights))
    ):
        highlights = _global_rank_candidates(
            highlights,
            num_clips=num_clips,
            content_type=content_type,
            clean_focus=clean_focus,
            lang_rule=lang_rule,
            llm_fn=resolved_llm_fn,
            cancel_event=cancel_event,
            video_title=clean_vtitle,
            reaction_tags_by_seg=reaction_tags_by_seg or None,
            audio_surge_segs=audio_surge_segs or None,
        )

    # Post-Stage-2 Focused Rescue Pass: if Stage 2 / focus filtering left too few clips (e.g. Gemini-A2 1 clip),
    # scan unused focused excerpts across the whole transcript so the user gets full non-overlapping clips.
    if polish_boundaries and 0 < len(highlights) < target and _has_unused_span(highlights, duration, min_span_s=eff_min_s):
        highlights = _rescue_missing_highlights(
            segments,
            highlights,
            target=target,
            duration=duration,
            clean_focus=clean_focus,
            content_type=content_type,
            lang_rule=lang_rule,
            llm_fn=resolved_llm_fn,
            heatmap=heatmap,
            min_clip_s=eff_min_s,
            max_clip_s=eff_max_s,
            soft_max_s=eff_soft_max_s,
            cancel_event=cancel_event,
        )

    # Top up from fallback_pool if strict filtering left fewer clips than target
    if 0 < len(highlights) < target and fallback_pool:
        for fb in sorted(fallback_pool, key=lambda h: h["score"], reverse=True):
            if len(highlights) >= target:
                break
            fs, fe = fb["start_time"], fb["end_time"]
            if any(fs < h["end_time"] and h["start_time"] < fe for h in highlights):
                continue
            highlights.append(fb)

    # Stage 3 Dedicated Boundary Polish: 1 compact finishing pass inspecting 6 segs before + 10 segs after each clip
    if polish_boundaries and highlights:
        highlights = _polish_clip_boundaries(
            highlights,
            segments,
            duration=duration,
            min_clip_s=eff_min_s,
            max_clip_s=eff_max_s,
            soft_max_s=eff_soft_max_s,
            llm_fn=resolved_llm_fn,
            cancel_event=cancel_event,
        )

    if signals is not None and highlights:
        highlights = _anchor_to_stream_events(highlights, segments, signals, soft_max_s=eff_soft_max_s)

    clean_highlights = _strip_internal_fields(highlights)
    print(
        f"[highlights] {len(clean_highlights)} clips from {len(windows)} window(s), "
        f"type={content_type}, target={eff_min_s:.0f}-{eff_max_s:.0f}s, {duration:.0f}s",
        flush=True,
    )
    return {"highlights": clean_highlights, "content_type": content_type}
