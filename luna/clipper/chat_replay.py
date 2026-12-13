# Copyright (C) 2026 Miqdad
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of Luna. See LICENSE and NOTICE at the repository root.

"""Fetch the chat replay of a finished livestream (YouTube or Kick).

Both fetchers are best effort: a stream without a replay, a network error or a
changed API returns an empty list and the clipper carries on without chat.
"""
from __future__ import annotations

import concurrent.futures
import glob
import os
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from .config import network_proxy
from .signals import ChatMessage, load_youtube_live_chat, parse_kick_messages

KICK_CHAT_URL = "https://kick.com/api/v2/channels/{channel_id}/messages"
# Kick serves chat history in short slices around ``start_time``; sampling a slice
# every few seconds is enough to see the rate change, and caps the request count.
KICK_MAX_REQUESTS = 1500
KICK_MIN_STEP_S = 5.0
KICK_WORKERS = 6


def is_kick_url(url: str) -> bool:
    from urllib.parse import urlparse

    try:
        host = (urlparse(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "kick.com" or host.endswith(".kick.com")


def fetch_youtube_live_chat(
    video_url: str,
    out_dir: str,
    video_id: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[ChatMessage]:
    """Download the ``live_chat`` replay of a finished YouTube stream through yt-dlp."""
    from .downloader import _apply_clip_cookie_opt, _import_ytdlp
    from .fast_http import create_youtube_dl

    os.makedirs(out_dir, exist_ok=True)
    if video_id:
        cached = os.path.join(out_dir, f"chat_{video_id}.live_chat.json")
        if os.path.isfile(cached) and os.path.getsize(cached) > 0:
            return load_youtube_live_chat(cached)

    yt_dlp = _import_ytdlp()
    ydl_opts: Dict = {
        "skip_download": True,
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],
        "outtmpl": os.path.join(out_dir, "chat_%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "playlist_items": "1",
    }
    _apply_clip_cookie_opt(ydl_opts)
    if cancel_event is not None:
        def _hook(_d):
            if cancel_event.is_set():
                raise RuntimeError("CANCELLED_BY_USER")
        ydl_opts["progress_hooks"] = [_hook]
    try:
        with create_youtube_dl(ydl_opts, ytdlp_mod=yt_dlp) as ydl:
            info = ydl.extract_info(video_url, download=True) or {}
    except Exception as exc:
        if str(exc) == "CANCELLED_BY_USER":
            raise
        print(f"[chat/youtube] no chat replay: {exc}", flush=True)
        return []
    vid = str(info.get("id") or video_id or "")
    pattern = os.path.join(out_dir, f"chat_{glob.escape(vid)}*.live_chat.json") if vid else os.path.join(out_dir, "chat_*.live_chat.json")
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not files:
        return []
    messages = load_youtube_live_chat(files[0])
    print(f"[chat/youtube] {len(messages)} chat messages from replay", flush=True)
    return messages


def _kick_session():
    proxy = network_proxy()
    proxies = {"http": proxy, "https": proxy} if proxy else None
    try:
        from curl_cffi import requests as cf_requests  # type: ignore

        # Kick sits behind Cloudflare, which rejects plain Python TLS fingerprints.
        return cf_requests.Session(impersonate="chrome", proxies=proxies, timeout=15), True
    except Exception:
        import requests

        sess = requests.Session()
        if proxies:
            sess.proxies.update(proxies)
        sess.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        return sess, False


def fetch_kick_chat(
    channel_id: str,
    vod_start_ts: float,
    duration: float,
    *,
    cancel_check: Optional[Callable[[], bool]] = None,
    time_budget_s: float = 240.0,
    session=None,
) -> List[ChatMessage]:
    """Sample Kick's chat history across a VOD's time range."""
    if not channel_id or not vod_start_ts or duration <= 0:
        return []
    step = max(KICK_MIN_STEP_S, float(duration) / KICK_MAX_REQUESTS)
    offsets = [i * step for i in range(int(duration // step) + 1)]
    sess = session
    if sess is None:
        sess, _ = _kick_session()
    url = KICK_CHAT_URL.format(channel_id=channel_id)
    started = time.monotonic()
    failures = {"count": 0, "ok": 0}
    lock = threading.Lock()

    def _one(offset: float) -> Optional[Dict]:
        if cancel_check and cancel_check():
            return None
        if time.monotonic() - started > time_budget_s:
            return None
        with lock:
            # A blocked network or a changed API fails every call; stop early instead of 1500 times.
            if failures["ok"] == 0 and failures["count"] >= 6:
                return None
        stamp = datetime.fromtimestamp(vod_start_ts + offset, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        try:
            resp = sess.get(url, params={"start_time": stamp})
            if getattr(resp, "status_code", 0) != 200:
                raise RuntimeError(f"HTTP {getattr(resp, 'status_code', '?')}")
            payload = resp.json()
            with lock:
                failures["ok"] += 1
            return payload
        except Exception:
            with lock:
                failures["count"] += 1
            return None

    pages: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=KICK_WORKERS) as pool:
        for page in pool.map(_one, offsets):
            if page:
                pages.append(page)
    if not pages:
        print(f"[chat/kick] no chat history ({failures['count']} failed requests)", flush=True)
        return []
    messages = parse_kick_messages(pages, vod_start_ts)
    print(f"[chat/kick] {len(messages)} chat messages from {len(pages)} history slices", flush=True)
    return messages
