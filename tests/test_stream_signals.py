"""Livestream signals: chat replay, mediashare/donation detection, Kick and the proxy setting.

No network: chat pages, yt-dlp and OCR results are all faked.
"""
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from luna.clipper import chat_replay, config, signals
from luna.clipper.highlights import get_highlights
from luna.clipper.local_scorer import score_segments_locally
from luna.clipper.signals import ChatMessage, StreamEvent, StreamSignals


def _yt_line(offset_ms, renderer, body):
    return json.dumps({
        "replayChatItemAction": {
            "actions": [{"addChatItemAction": {"item": {renderer: body}}}],
            "videoOffsetTimeMsec": str(offset_ms),
        }
    })


def _transcript(n, seconds=5.0, text="kita lanjut main lagi ya"):
    segs = [{"start": i * seconds, "end": i * seconds + seconds - 0.5, "text": f"{text} {i}."} for i in range(n)]
    return {"duration": n * seconds, "segments": segs}


def _busy_chat(duration, spike_at, spike_len=10, base_every=4.0, spike_per_s=6):
    """Quiet chat with one burst of laughing right after ``spike_at``."""
    msgs = []
    t = 0.0
    while t < duration:
        msgs.append(ChatMessage(t=t, text="halo bang", author="viewer"))
        t += base_every
    for s in range(spike_len):
        for k in range(spike_per_s):
            msgs.append(ChatMessage(t=spike_at + s + k / 10.0, text="WKWKWK KEKW", author=f"v{k}"))
    return sorted(msgs, key=lambda m: m.t)


class TestChatParsing(unittest.TestCase):
    def test_youtube_live_chat_lines_become_timed_messages(self):
        lines = [
            _yt_line(12_500, "liveChatTextMessageRenderer", {
                "authorName": {"simpleText": "andi"},
                "message": {"runs": [{"text": "ngakak "}, {"emoji": {"shortcuts": [":face-with-tears-of-joy:"]}}]},
            }),
            _yt_line(30_000, "liveChatPaidMessageRenderer", {
                "authorName": {"simpleText": "budi"},
                "purchaseAmountText": {"simpleText": "IDR 50.000"},
                "message": {"runs": [{"text": "bang baca dong"}]},
            }),
            "not json",
            json.dumps({"something": "else"}),
        ]
        msgs = signals.parse_youtube_live_chat(lines)
        self.assertEqual([(m.t, m.kind) for m in msgs], [(12.5, "msg"), (30.0, "paid")])
        self.assertEqual(msgs[0].text, "ngakak :face-with-tears-of-joy:")
        self.assertEqual(msgs[1].amount, "IDR 50.000")
        events = signals.chat_events(msgs)
        self.assertEqual([(e.kind, e.who, e.amount) for e in events], [("superchat", "budi", "IDR 50.000")])

    def test_donation_bot_announcing_a_mediashare_is_a_mediashare_event(self):
        msgs = [
            ChatMessage(t=100.0, text="Rina mengirim Rp20.000 via Saweria (mediashare): tonton ini bang", author="SaweriaBot"),
            ChatMessage(t=101.0, text="rp 20 rb doang wkwk", author="viewer"),  # a viewer, not an alert
        ]
        events = signals.chat_events(msgs)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, "mediashare")
        self.assertEqual(events[0].who, "")  # the bot is not the donor
        self.assertIn("Rp20.000", events[0].amount)

    def test_kick_history_pages_are_deduplicated_and_timed_from_vod_start(self):
        start = 1_700_000_000.0
        page = {"data": {"messages": [
            {"id": "a", "created_at": "2023-11-14T22:13:30Z", "content": "LUL", "sender": {"username": "x"}, "type": "message"},
            {"id": "b", "created_at": "2023-11-14T22:13:40Z", "content": "", "sender": {"username": "y"},
             "type": "gift", "metadata": json.dumps({"amount": 100})},
        ]}}
        msgs = signals.parse_kick_messages([page, page], start)
        self.assertEqual([round(m.t) for m in msgs], [10, 20])
        self.assertEqual(msgs[1].kind, "paid")
        self.assertEqual(msgs[1].amount, "100 KICKS")

    def test_kick_fetch_samples_history_and_stops_when_every_call_fails(self):
        ok = MagicMock()
        ok.status_code = 200
        ok.json.return_value = {"data": {"messages": [
            {"id": 1, "created_at": "2023-11-14T22:13:30Z", "content": "hi", "sender": {"username": "x"}},
        ]}}
        sess = MagicMock()
        sess.get.return_value = ok
        msgs = chat_replay.fetch_kick_chat("668", 1_700_000_000.0, 60.0, session=sess)
        self.assertEqual(len(msgs), 1)  # same id on every page
        self.assertGreaterEqual(sess.get.call_count, 10)
        url = sess.get.call_args[0][0]
        self.assertEqual(url, "https://kick.com/api/v2/channels/668/messages")
        self.assertIn("start_time", sess.get.call_args[1]["params"])

        bad = MagicMock()
        bad.status_code = 403
        dead = MagicMock()
        dead.get.return_value = bad
        self.assertEqual(chat_replay.fetch_kick_chat("668", 1_700_000_000.0, 7200.0, session=dead), [])
        self.assertLess(dead.get.call_count, 60)

    def test_youtube_live_chat_fetch_reads_the_file_yt_dlp_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake_ydl(opts, ytdlp_mod=None):
                self.assertEqual(opts["subtitleslangs"], ["live_chat"])
                self.assertTrue(opts["skip_download"])
                ydl = MagicMock()
                ydl.__enter__.return_value = ydl

                def extract(url, download):
                    with open(os.path.join(tmp, "chat_vid123.live_chat.json"), "w", encoding="utf-8") as fh:
                        fh.write(_yt_line(5000, "liveChatTextMessageRenderer", {
                            "authorName": {"simpleText": "a"}, "message": {"runs": [{"text": "wkwk"}]},
                        }) + "\n")
                    return {"id": "vid123"}

                ydl.extract_info.side_effect = extract
                return ydl

            with patch("luna.clipper.fast_http.create_youtube_dl", side_effect=fake_ydl), \
                    patch("luna.clipper.downloader._import_ytdlp", return_value=MagicMock()):
                msgs = chat_replay.fetch_youtube_live_chat("https://www.youtube.com/watch?v=vid123", tmp)
            self.assertEqual([(m.t, m.text) for m in msgs], [(5.0, "wkwk")])


class TestSignalDetection(unittest.TestCase):
    def test_chat_spike_is_tagged_on_the_line_before_viewers_react(self):
        chat = _busy_chat(600.0, spike_at=305.0)
        sig = signals.build_stream_signals(duration=600.0, chat_messages=chat, use_audio=False)
        self.assertIn("[CHAT x", sig.line_tags(298.0, 302.0))
        self.assertIn("LOL", sig.line_tags(298.0, 302.0))
        self.assertEqual(sig.line_tags(100.0, 104.0), "")

    def test_spoken_donation_cues_in_the_transcript(self):
        segs = [
            {"start": 10.0, "end": 14.0, "text": "oke makasih bang Rizky saweria nya 50 ribu"},
            {"start": 40.0, "end": 44.0, "text": "kita lanjut main"},
            {"start": 80.0, "end": 84.0, "text": "wih ada mediashare nih, coba kita lihat"},
        ]
        events = signals.transcript_events(segs)
        self.assertEqual([(e.start, e.kind) for e in events], [(10.0, "donation"), (80.0, "mediashare")])

    def test_overlay_text_classifier(self):
        ev = signals.classify_overlay_text(["Budi baru saja memberikan Rp50.000", "MEDIASHARE via Saweria", "bang reaksi video ini dong"])
        self.assertEqual((ev.kind, ev.who, ev.amount, ev.text), ("mediashare", "Budi", "Rp50.000", "bang reaksi video ini dong"))
        self.assertIsNone(signals.classify_overlay_text(["GG WP", "Round 3", "Score 12-4"]))

    def test_overlay_alert_with_amount_dari_name_is_a_donation(self):
        # Real alert text from a stream overlay: no platform name, just "<amount> dari <name>".
        ev = signals.classify_overlay_text(["Banyakin kebaikan di dunia ya guys", "IDR 30.000 dari DanzAuliaSiJawa"])
        self.assertEqual(
            (ev.kind, ev.who, ev.amount, ev.text),
            ("donation", "DanzAuliaSiJawa", "IDR 30.000", "Banyakin kebaikan di dunia ya guys"),
        )
        self.assertIsNone(signals.classify_overlay_text(["Rank 1,688,055", "Kills 12 from 20 rounds"]))

    def test_long_ocr_alert_becomes_mediashare(self):
        step = 9.5
        short = StreamEvent(start=100.0, end=100.0 + step * 1.5, kind="donation", source="ocr")
        long_ = StreamEvent(start=300.0, end=300.0 + step * 2.5, kind="donation", source="ocr")
        chat = StreamEvent(start=500.0, end=530.0, kind="donation", source="chat")
        out = signals.label_long_alerts([short, long_, chat], step)
        self.assertEqual([e.kind for e in out], ["donation", "mediashare", "donation"])

    def test_missing_ocr_engine_logs_a_hint_instead_of_failing(self):
        with patch.object(signals, "ocr_available", return_value=False), \
                patch("builtins.print") as fake_print:
            sig = signals.build_stream_signals(duration=60.0, video_path="/nope.mp4", use_ocr=True, use_audio=False)
        self.assertNotIn("ocr", sig.sources)
        self.assertTrue(any("RapidOCR is not installed" in str(c) for c in fake_print.call_args_list))

    def test_ocr_and_audio_are_skipped_quietly_without_inputs(self):
        self.assertEqual(signals.ocr_overlay_events(None, 100.0), [])
        loud, excite = signals.compute_audio_timeline_chunked("/nope.mp4", 10.0)
        self.assertEqual((len(loud), max(loud)), (10, 0.0))

    def test_events_from_several_sources_merge_into_one(self):
        sig = StreamSignals(duration=200.0, events=signals._merge_events([
            StreamEvent(start=50.0, end=80.0, kind="mediashare", source="ocr", who="Budi", text="lihat ini"),
            StreamEvent(start=52.0, end=64.0, kind="donation", source="chat", amount="Rp10.000"),
        ]))
        self.assertEqual(len(sig.events), 1)
        self.assertEqual(sig.events[0].source, "ocr+chat")
        self.assertEqual(sig.events[0].amount, "Rp10.000")
        self.assertIn("[MEDIASHARE Rp10.000 from Budi: \"lihat ini\"]", sig.line_tags(55.0, 58.0))


class TestHighlightsUseSignals(unittest.TestCase):
    def _signals(self):
        return StreamSignals(
            duration=400.0,
            events=[StreamEvent(start=100.0, end=130.0, kind="mediashare", source="ocr", who="Budi", text="bang lihat")],
        )

    def test_llm_sees_signal_rule_and_tags_and_clip_is_pulled_back_to_the_mediashare(self):
        seen = {}

        def llm(prompt):
            seen["prompt"] = prompt
            # The model picks the reaction (segment 22 = 110s) and misses the setup.
            return json.dumps({"clips": [{"first": 22, "last": 30, "score": 80, "title": "T", "caption": "C"}]})

        out = get_highlights(_transcript(80), llm_fn=llm, signals=self._signals())
        self.assertIn("LIVESTREAM SIGNALS", seen["prompt"])
        self.assertIn('20 [01:40.0] [MEDIASHARE from Budi: "bang lihat"]', seen["prompt"])
        h = out["highlights"][0]
        self.assertLess(h["start_time"], 100.0)
        self.assertGreaterEqual(h["start_time"], 100.0 - signals.MEDIASHARE_LEAD_IN_S - 5.0)
        self.assertIn("Mediashare", h["signal_tags"])

    def test_without_signals_prompt_is_unchanged(self):
        seen = {}

        def llm(prompt):
            seen["prompt"] = prompt
            return json.dumps({"clips": []})

        get_highlights(_transcript(20), llm_fn=llm, signals=StreamSignals(duration=100.0))
        self.assertNotIn("LIVESTREAM SIGNALS", seen["prompt"])

    def test_zero_api_ranks_the_mediashare_reaction_first(self):
        t = _transcript(120)
        sig = StreamSignals(
            duration=600.0,
            events=[StreamEvent(start=400.0, end=430.0, kind="mediashare", source="chat")],
        )
        picks = score_segments_locally(t["segments"], duration=600.0, num_clips=1, signals=sig)
        self.assertTrue(picks)
        top = picks[0]
        self.assertLessEqual(top["start_time"], 405.0)
        self.assertGreater(top["end_time"], 400.0)
        self.assertIn("Mediashare", top["signal_tags"])


class TestProxyAndKick(unittest.TestCase):
    def test_proxy_normalize_and_mask(self):
        self.assertEqual(config.normalize_proxy_url(" socks5://127.0.0.1:1080 "), "socks5://127.0.0.1:1080")
        self.assertEqual(config.normalize_proxy_url(""), "")
        self.assertIsNone(config.normalize_proxy_url("ftp://x"))
        self.assertIsNone(config.normalize_proxy_url("http://a\nb"))
        self.assertEqual(config.mask_proxy_url("http://me:secret@proxy.local:8080"), "http://me:****@proxy.local:8080")
        self.assertEqual(config.mask_proxy_url("http://proxy.local:8080"), "http://proxy.local:8080")

    def test_every_yt_dlp_instance_gets_the_proxy(self):
        from luna.clipper.fast_http import create_youtube_dl

        mod = MagicMock()
        with patch.dict(os.environ, {"LUNA_PROXY": "socks5://127.0.0.1:1080"}):
            create_youtube_dl({"quiet": True}, ytdlp_mod=mod)
            mod.YoutubeDL.assert_called_with({"quiet": True, "proxy": "socks5://127.0.0.1:1080"})
            create_youtube_dl({"proxy": ""}, ytdlp_mod=mod)  # an explicit choice wins
            mod.YoutubeDL.assert_called_with({"proxy": ""})
        with patch.dict(os.environ, {"LUNA_PROXY": ""}):
            create_youtube_dl({"quiet": True}, ytdlp_mod=mod)
            mod.YoutubeDL.assert_called_with({"quiet": True})

    def test_kick_is_a_platform_for_ai_clipper_only(self):
        from fastapi.testclient import TestClient
        import luna.app as app_module

        self.assertEqual(app_module.detect_platform("https://kick.com/xqc/videos/01a0251f-ef48-702d-9289-d66922da0e84"), "kick")
        self.assertTrue(chat_replay.is_kick_url("https://www.kick.com/x/videos/y"))
        self.assertFalse(chat_replay.is_kick_url("https://kick.com.evil.example/x"))

        client = TestClient(app_module.app)
        with patch.object(app_module, "external_url_problem", return_value=None):
            res = client.post("/api/process", json={"url": "https://kick.com/xqc", "action": "type_yt_ai_clip", "zero_api": True})
            self.assertEqual(res.status_code, 400)
            self.assertIn("Kick VOD", res.json()["detail"])
            res = client.post("/api/process", json={"url": "https://kick.com/xqc/videos/abc", "action": "type_yt_video"})
            self.assertEqual(res.status_code, 400)
            self.assertIn("AI Clipper only", res.json()["detail"])

    def test_blocked_dns_is_allowed_through_a_configured_proxy(self):
        import socket

        import luna.app as app_module

        with patch.object(app_module.socket, "getaddrinfo", side_effect=socket.gaierror("blocked")):
            with patch.dict(os.environ, {"LUNA_PROXY": ""}):
                self.assertIn("Could not reach", app_module.external_url_problem("https://kick.com/x/videos/y"))
            with patch.dict(os.environ, {"LUNA_PROXY": "http://127.0.0.1:8080"}):
                self.assertIsNone(app_module.external_url_problem("https://kick.com/x/videos/y"))
                # Unsupported hosts are still refused before DNS.
                self.assertIn("Only YouTube", app_module.external_url_problem("https://example.com/v"))

    def test_settings_save_and_mask_proxy(self):
        from fastapi.testclient import TestClient
        import luna.app as app_module

        client = TestClient(app_module.app)
        with tempfile.TemporaryDirectory() as tmp, patch("luna.app.BASE_DIR", tmp), patch.dict(os.environ):
            bad = client.post("/api/settings", json={"network_proxy": "not a proxy"})
            self.assertEqual(bad.status_code, 400)
            ok = client.post("/api/settings", json={"network_proxy": "http://me:pw@127.0.0.1:8080"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(os.environ.get("LUNA_PROXY"), "http://me:pw@127.0.0.1:8080")
            shown = client.get("/api/settings").json()["network_proxy"]
            self.assertEqual(shown, "http://me:****@127.0.0.1:8080")
            # Re-saving the masked value keeps the real password.
            client.post("/api/settings", json={"network_proxy": shown})
            self.assertEqual(os.environ.get("LUNA_PROXY"), "http://me:pw@127.0.0.1:8080")
            client.post("/api/settings", json={"network_proxy": ""})
            self.assertEqual(os.environ.get("LUNA_PROXY"), "")


class TestPipelineStreamDetection(unittest.TestCase):
    def test_finished_stream_detection(self):
        from luna.clipper.pipeline import _is_finished_stream

        self.assertTrue(_is_finished_stream({"live_status": "was_live"}, False))
        self.assertFalse(_is_finished_stream({"live_status": "not_live"}, False))
        self.assertFalse(_is_finished_stream({}, False))
        self.assertTrue(_is_finished_stream({}, True))


if __name__ == "__main__":
    unittest.main()


class TestRepeatJobsReuseCache(unittest.TestCase):
    def test_cache_id_for_youtube_and_kick(self):
        from luna.clipper.downloader import source_cache_id

        self.assertEqual(source_cache_id("https://www.youtube.com/live/1MDilTLcBwc?si=x"), "1MDilTLcBwc")
        self.assertEqual(
            source_cache_id("https://kick.com/xqc/videos/01A0251F-ef48-702d-9289-d66922da0e84"),
            "01a0251f-ef48-702d-9289-d66922da0e84",
        )
        self.assertIsNone(source_cache_id("https://kick.com/xqc"))
        self.assertIsNone(source_cache_id("https://example.com/videos/01a0251f-ef48-702d-9289-d66922da0e84"))

    def test_kick_chat_is_cached_between_jobs(self):
        from luna.clipper import pipeline

        url = "https://kick.com/xqc/videos/01a0251f-ef48-702d-9289-d66922da0e84"
        info = {"channel_id": "668", "timestamp": 1_700_000_000, "duration": 60}
        msgs = [ChatMessage(t=1.0, text="LUL", author="a"), ChatMessage(t=2.0, text="", author="b", kind="paid", amount="5 KICKS")]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(pipeline, "fetch_kick_chat", return_value=msgs) as first:
                self.assertEqual(pipeline._ChatFetch(url, info, True, tmp, None).result(), msgs)
            first.assert_called_once()
            with patch.object(pipeline, "fetch_kick_chat") as second:
                again = pipeline._ChatFetch(url, info, True, tmp, None).result()
            second.assert_not_called()
            self.assertEqual([(m.t, m.kind, m.amount) for m in again], [(1.0, "msg", ""), (2.0, "paid", "5 KICKS")])

    def test_cached_full_video_skips_section_downloads(self):
        from luna.clipper import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "_cache")
            os.makedirs(cache)
            src = os.path.join(cache, "source_abcdefghijk_1080p.mp4")
            with open(src, "wb") as fh:
                fh.write(b"x")
            segs = [{"start": i * 5.0, "end": i * 5.0 + 4.5, "text": f"kalimat {i}."} for i in range(200)]
            stages = []
            with patch.object(pipeline, "shared_video_cache_dir", return_value=cache), \
                    patch.object(pipeline, "probe_youtube_metadata", return_value={"id": "abcdefghijk", "duration": 1000, "live_status": "not_live"}), \
                    patch.object(pipeline, "fetch_native_transcript_only") as native, \
                    patch.object(pipeline, "download_clip_sections") as sections, \
                    patch.object(pipeline, "download_youtube_local", return_value=src) as full, \
                    patch.object(pipeline, "get_last_download_info", return_value={"id": "abcdefghijk", "duration": 1000}), \
                    patch.object(pipeline, "transcribe_local", return_value={"segments": segs, "duration": 1000.0}), \
                    patch.object(pipeline, "crop_highlights_local", side_effect=lambda s, top, **kw: [{**h, "clip_url": "/x.mp4"} for h in top]):
                pipeline.generate_shorts(
                    "https://www.youtube.com/watch?v=abcdefghijk", num_clips=1, fast_mode=True, zero_api=True,
                    out_dir=os.path.join(tmp, "job"), on_status=stages.append,
                )
            native.assert_not_called()
            sections.assert_not_called()
            full.assert_called_once()
            self.assertNotIn("fetching_sections", stages)
