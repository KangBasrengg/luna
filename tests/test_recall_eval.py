import json
import os
import tempfile
import unittest
from unittest.mock import patch

from luna import eval_clips
from luna.clipper import highlights, llm as llm_mod, local_scorer, pipeline


def _build_segments(count: int, *, seg_s: float = 8.0, gap_s: float = 0.2, text_pad: str = "") -> list:
    segs = []
    t = 0.0
    for i in range(count):
        base_txt = (
            f"Gila banget momen ke {i} ini beneran bikin kaget semua orang di studio!"
            if i % 4 == 1
            else f"Cerita lanjut bagian ke {i} yang menjelaskan konteks lengkap kejadian hari ini."
        )
        if text_pad:
            base_txt = f"{base_txt} {text_pad}"
        segs.append({"start": round(t, 2), "end": round(t + seg_s, 2), "text": base_txt})
        t += seg_s + gap_s
    return segs


class TestRecallTraceContract(unittest.TestCase):
    def test_get_highlights_gemini_trace_identical_output_and_stages(self):
        segs = _build_segments(30)
        transcript = {
            "duration": segs[-1]["end"],
            "segments": segs,
            "provider": "YouTube Captions",
            "reactions": [{"time": 20.0, "kind": "laugh"}],
        }
        heatmap = [
            {"start": float(k * 25), "end": float((k + 1) * 25), "value": 0.9 if k == 4 else 0.1}
            for k in range(10)
        ]

        def fake_llm(prompt: str) -> str:
            if "Finishing Editor polishing" in prompt:
                return json.dumps({"polished": []})
            if "Head Editor" in prompt:
                return json.dumps({
                    "selected": [
                        {"id": 0, "score": 92, "title": "Moment Satu", "caption": "Caption satu."}
                    ]
                })
            return json.dumps({
                "clips": [
                    {
                        "first": 1,
                        "last": 5,
                        "peak": 2,
                        "score": 90,
                        "title": "Clip Lolos",
                        "caption": "Cerita lengkap.",
                        "standalone": True,
                        "story_complete": True,
                    },
                    {
                        "first": 8,
                        "last": 12,
                        "peak": 10,
                        "score": 88,
                        "title": "Clip Kena Flag",
                        "caption": "Kurang konteks.",
                        "standalone": False,
                        "story_complete": True,
                    },
                    {
                        "first": 16,
                        "last": 20,
                        "peak": 18,
                        "score": 82,
                        "title": "Clip Kedua",
                        "caption": "Lengkap juga.",
                        "standalone": True,
                        "story_complete": True,
                    },
                    {
                        "first": 23,
                        "last": 27,
                        "peak": 25,
                        "score": 78,
                        "title": "Clip Ketiga",
                        "caption": "Kandidat ketiga.",
                        "standalone": True,
                        "story_complete": True,
                    },
                ]
            })

        fake_llm.get_last_call_meta = lambda: {"model_used": "gemini-test-model", "finish_reason": "STOP"}

        res_plain = highlights.get_highlights(
            transcript,
            num_clips=2,
            llm_fn=fake_llm,
            heatmap=heatmap,
            polish_boundaries=True,
            zero_api=False,
        )
        tr: dict = {}
        res_traced = highlights.get_highlights(
            transcript,
            num_clips=2,
            llm_fn=fake_llm,
            heatmap=heatmap,
            polish_boundaries=True,
            zero_api=False,
            trace=tr,
        )

        self.assertEqual(res_plain, res_traced)
        self.assertEqual(len(tr["stage1_raw"]), 4)
        self.assertEqual(len(tr["after_flag_filter"]), 4)
        self.assertEqual(tr["after_drop_overlaps"][0][2], 90)
        self.assertGreaterEqual(len(tr["stage2_pool"]), 4)
        self.assertGreaterEqual(len(tr["stage2_selected"]), 1)
        self.assertEqual(len(tr["final"]), len(res_traced["highlights"]))
        self.assertEqual(tr["windows_total"], 1)
        self.assertEqual(tr["windows_failed"], 0)
        self.assertEqual(tr["windows"][0]["model_used"], "gemini-test-model")
        self.assertEqual(tr["windows"][0]["finish_reason"], "STOP")
        self.assertEqual(tr["coverage_pct"], 100.0)
        self.assertEqual(tr["audio_signal"], "none")
        self.assertTrue(tr["heatmap_present"])
        self.assertEqual(tr["reactions_count"], 1)
        self.assertEqual(tr["transcript_provider"], "YouTube Captions")

    def test_get_highlights_multiwindow_failed_window_trace(self):
        # >40k chars forces >= 2 windows on Step 3c
        segs = _build_segments(
            140,
            seg_s=9.0,
            gap_s=0.3,
            text_pad=("Tambahan kalimat agak panjang biar lewat batas window. " * 5).strip(),
        )
        transcript = {"duration": segs[-1]["end"], "segments": segs, "provider": "Whisper"}

        def fake_multi_llm(prompt: str) -> str:
            if "Finishing Editor" in prompt:
                return json.dumps({"polished": []})
            if "Head Editor" in prompt:
                return json.dumps({"selected": [{"id": 0, "score": 91, "title": "Win 0 Pick"}]})
            # Fail only the late window so window 0 still succeeds cleanly
            if "120 [" in prompt:
                raise RuntimeError("transient quota 429")
            return json.dumps({
                "clips": [
                    {"first": 2, "last": 6, "peak": 4, "score": 91, "title": "Win 0 Pick", "standalone": True, "story_complete": True}
                ]
            })

        with patch("luna.clipper.highlights.time.sleep"):
            res_plain = highlights.get_highlights(
                transcript,
                num_clips=1,
                llm_fn=fake_multi_llm,
                polish_boundaries=True,
                zero_api=False,
                failed_window_retry_delay_s=0.0,
            )
            tr: dict = {}
            res_traced = highlights.get_highlights(
                transcript,
                num_clips=1,
                llm_fn=fake_multi_llm,
                polish_boundaries=True,
                zero_api=False,
                trace=tr,
                failed_window_retry_delay_s=0.0,
            )

        self.assertEqual(res_plain, res_traced)
        self.assertGreaterEqual(tr["windows_total"], 2)
        self.assertEqual(tr["windows_failed"], 1)
        self.assertLess(tr["coverage_pct"], 100.0)
        failed_rows = [w for w in tr["windows"] if w["status"] == "failed"]
        self.assertEqual(len(failed_rows), 1)
        self.assertIn("quota", failed_rows[0]["error"])

    def test_local_scorer_and_zero_api_trace_identical(self):
        segs = _build_segments(45, seg_s=7.0, gap_s=0.2)
        dur = segs[-1]["end"]
        plain_ls = local_scorer.score_segments_locally(segs, duration=dur, num_clips=3)
        tr_ls: dict = {}
        traced_ls = local_scorer.score_segments_locally(segs, duration=dur, num_clips=3, trace=tr_ls)

        self.assertEqual(plain_ls, traced_ls)
        self.assertGreaterEqual(len(tr_ls["candidates"]), len(tr_ls["chosen"]))
        self.assertEqual(len(tr_ls["chosen"]), len(traced_ls))

        transcript = {"duration": dur, "segments": segs, "provider": "YouTube Captions"}
        plain_hl = highlights.get_highlights(transcript, num_clips=3, zero_api=True)
        tr_hl: dict = {}
        traced_hl = highlights.get_highlights(transcript, num_clips=3, zero_api=True, trace=tr_hl)

        self.assertEqual(plain_hl, traced_hl)
        self.assertEqual(tr_hl["windows_total"], 0)
        self.assertEqual(tr_hl["windows_failed"], 0)
        self.assertEqual(tr_hl["audio_signal"], "none")
        self.assertEqual(tr_hl["transcript_provider"], "YouTube Captions")
        self.assertEqual(len(tr_hl["chosen"]), len(traced_hl["highlights"]))


class TestRecallHarnessTooling(unittest.TestCase):
    def test_step5c_should_fetch_audio_up_to_2h_ignoring_heatmap(self):
        self.assertTrue(pipeline.should_fetch_audio(False, False, True, 20000.0))
        self.assertTrue(pipeline.should_fetch_audio(True, True, False, 7200.0))
        self.assertTrue(pipeline.should_fetch_audio(True, True, True, 7200.0))
        self.assertFalse(pipeline.should_fetch_audio(True, True, False, 7201.0))
        self.assertFalse(pipeline.should_fetch_audio(True, False, False, 900.0))

    def _write_video_cache(self, cache_root: str, vid_id: str, segs: list, *, provider: str = "YouTube Captions") -> None:
        vid_dir = os.path.join(cache_root, "videos", vid_id)
        os.makedirs(vid_dir, exist_ok=True)
        dur = float(segs[-1]["end"])
        with open(os.path.join(vid_dir, "transcript.json"), "w", encoding="utf-8") as f:
            json.dump({"duration": dur, "segments": segs, "provider": provider}, f)
        with open(os.path.join(vid_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "id": vid_id,
                    "video": f"https://www.youtube.com/watch?v={vid_id}",
                    "title": f"Title {vid_id}",
                    "channel": "Channel",
                    "duration": dur,
                    "heatmap": [{"start": 0.0, "end": dur, "value": 0.2}],
                    "chapters": [],
                    "provider": provider,
                    "has_native_subs": True,
                },
                f,
            )

    def test_eval_clips_recall_local_and_out_files(self):
        segs = _build_segments(45, seg_s=7.0, gap_s=0.2)
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = os.path.join(tmp, "cache")
            out_dir = os.path.join(tmp, "out")
            self._write_video_cache(cache_root, "vidlocal1", segs)
            truth_path = os.path.join(tmp, "recall.json")
            with open(truth_path, "w", encoding="utf-8") as f:
                json.dump(
                    [{
                        "id": "vidlocal1",
                        "video": "https://www.youtube.com/watch?v=vidlocal1",
                        "num_clips": 2,
                        "moments": [
                            {"start": 7.0, "end": 42.0, "note": "momen awal"},
                            {"start": 150.0, "end": 185.0, "note": "momen tengah"},
                        ],
                    }],
                    f,
                )

            rep = eval_clips.recall(
                truth_path,
                mode="local",
                n_mult="1,2",
                audio_mode="none",
                out_dir=out_dir,
                cache_root=cache_root,
            )
            self.assertEqual(rep["mode"], "local")
            self.assertEqual(rep["aggregate"]["live_calls"], 0)
            self.assertEqual(rep["aggregate"]["total_moments"], 2)
            self.assertIn("1", rep["aggregate"]["recall_by_mult"])
            self.assertIn("2", rep["aggregate"]["recall_by_mult"])
            for row in rep["videos"][0]["moment_stages"]:
                self.assertIn(row["last_stage"], ("chosen", "candidates", "missed_candidates"))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "recall_report.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "recall_report.md")))

    def test_eval_clips_recall_gemini_record_replay_pin_and_failed_window(self):
        segs = _build_segments(
            140,
            seg_s=9.0,
            gap_s=0.3,
            text_pad=("Tambahan kalimat agak panjang biar lewat batas window. " * 5).strip(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = os.path.join(tmp, "cache")
            self._write_video_cache(cache_root, "vidgem1", segs)
            self._write_video_cache(cache_root, "vidskip", _build_segments(10))
            truth_path = os.path.join(tmp, "recall.json")
            with open(truth_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {
                            "id": "vidgem1",
                            "video": "https://www.youtube.com/watch?v=vidgem1",
                            "num_clips": 2,
                            "moments": [
                                {"start": float(segs[2]["start"]), "end": float(segs[6]["end"]), "note": "lolos"},
                                {"start": float(segs[14]["start"]), "end": float(segs[18]["end"]), "note": "kena flag"},
                                {"start": float(segs[122]["start"]), "end": float(segs[126]["end"]), "note": "di window gagal"},
                            ],
                        },
                        {
                            "id": "vidskip",
                            "video": "https://www.youtube.com/watch?v=vidskip",
                            "num_clips": 1,
                            "moments": [{"start": 0.0, "end": 16.0, "note": "skip"}],
                        },
                    ],
                    f,
                )

            orig_fb = llm_mod.GEMINI_FALLBACK_MODELS
            orig_disc = llm_mod._discover_gemini_flash_models

            def fake_call(prompt: str) -> dict:
                self.assertEqual(llm_mod.GEMINI_FALLBACK_MODELS, ())
                self.assertEqual(llm_mod._discover_gemini_flash_models(None, set()), [])
                if "Finishing Editor" in prompt:
                    return {"text": json.dumps({"polished": []}), "model_used": "gemini-pin-1", "finish_reason": "STOP"}
                if "Head Editor" in prompt:
                    return {
                        "text": json.dumps({"selected": [{"id": 0, "score": 93, "title": "Picked"}]}),
                        "model_used": "gemini-pin-1",
                        "finish_reason": "STOP",
                    }
                if "120 [" in prompt:
                    raise RuntimeError("transient 429 window failure")
                return {
                    "text": json.dumps({
                        "clips": [
                            {"first": 2, "last": 6, "peak": 4, "score": 92, "title": "Win0", "standalone": True, "story_complete": True},
                            {"first": 14, "last": 18, "peak": 16, "score": 89, "title": "Flagged", "standalone": False, "story_complete": True},
                            {"first": 24, "last": 28, "peak": 26, "score": 85, "title": "Win0B", "standalone": True, "story_complete": True},
                        ]
                    }),
                    "model_used": "gemini-pin-1",
                    "finish_reason": "STOP",
                }

            with patch.dict(os.environ, {"LUNA_FAILED_WINDOW_RETRY_DELAY_S": "0"}), \
                    patch("luna.clipper.highlights.time.sleep"):
                rep_record = eval_clips.recall(
                    truth_path,
                    mode="gemini",
                    only=["vidgem1"],
                    llm_cache="record",
                    pin_model=True,
                    min_interval=0.0,
                    audio_mode="none",
                    cache_root=cache_root,
                    llm_call_fn=fake_call,
                )
                self.assertEqual(llm_mod.GEMINI_FALLBACK_MODELS, orig_fb)
                self.assertIs(llm_mod._discover_gemini_flash_models, orig_disc)
                self.assertEqual(len(rep_record["videos"]), 1)
                self.assertGreater(rep_record["aggregate"]["live_calls"], 0)
                self.assertEqual(rep_record["videos"][0]["windows_failed"], 1)
                stages = [r["last_stage"] for r in rep_record["videos"][0]["moment_stages"]]
                self.assertEqual(stages[0], "final")
                self.assertEqual(stages[1], "stage2_pool")
                self.assertEqual(stages[2], "failed_window")

                rep_replay = eval_clips.recall(
                    truth_path,
                    mode="gemini",
                    only=["vidgem1"],
                    llm_cache="replay",
                    pin_model=True,
                    min_interval=0.0,
                    audio_mode="none",
                    cache_root=cache_root,
                    llm_call_fn=lambda _p: (_ for _ in ()).throw(AssertionError("Replay should not call live API")),
                )
                self.assertEqual(rep_replay["aggregate"]["live_calls"], 0)
                self.assertGreater(rep_replay["aggregate"]["cache_hits"], 0)
                self.assertEqual(rep_replay["aggregate"]["recall_by_mult"], rep_record["aggregate"]["recall_by_mult"])
                self.assertEqual(rep_replay["aggregate"]["death_counts"], rep_record["aggregate"]["death_counts"])

                with tempfile.TemporaryDirectory() as empty_cache:
                    self._write_video_cache(empty_cache, "vidgem1", segs)
                    with self.assertRaises(RuntimeError) as ctx:
                        eval_clips.recall(
                            truth_path,
                            mode="gemini",
                            only=["vidgem1"],
                            llm_cache="replay",
                            audio_mode="none",
                            cache_root=empty_cache,
                        )
                    self.assertIn("replay cache miss", str(ctx.exception))

    def test_eval_clips_fetch_cache_respects_allow_transcribe(self):
        from luna.clipper import downloader, transcriber

        segs = _build_segments(10, seg_s=5.0, gap_s=0.1)
        entry = {"id": "nocapvid", "video": "https://www.youtube.com/watch?v=nocapvid123", "num_clips": 1, "moments": []}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(downloader, "probe_youtube_metadata", return_value={"id": "nocapvid123", "duration": 50.0, "heatmap": [], "chapters": [], "title": "NoCap", "channel": "Ch"}), \
                    patch.object(transcriber, "fetch_native_transcript_only", return_value=None):
                with self.assertRaises(RuntimeError) as ctx:
                    eval_clips._load_or_fetch_video_cache(entry, os.path.join(tmp, "videos"), mode="local", audio_mode="none", allow_transcribe=False)
                self.assertIn("--allow-transcribe", str(ctx.exception))

            def fake_dl_aud(_url, out_dir=None, **_kw):
                p = os.path.join(out_dir or tmp, "tmp_aud.m4a")
                with open(p, "wb") as f:
                    f.write(b"0")
                return p

            with patch.object(downloader, "probe_youtube_metadata", return_value={"id": "nocapvid123", "duration": 50.0, "heatmap": [], "chapters": [], "title": "NoCap", "channel": "Ch"}), \
                    patch.object(transcriber, "fetch_native_transcript_only", return_value=None), \
                    patch.object(downloader, "download_audio_only", side_effect=fake_dl_aud) as mock_dl, \
                    patch.object(transcriber, "transcribe_local", return_value={"duration": 50.0, "segments": segs, "provider": "Whisper"}) as mock_tx:
                tx1, meta1, _ = eval_clips._load_or_fetch_video_cache(entry, os.path.join(tmp, "videos"), mode="local", audio_mode="none", allow_transcribe=True)
                self.assertEqual(mock_tx.call_count, 1)
                self.assertEqual(mock_dl.call_count, 1)
                self.assertFalse(meta1["has_native_subs"])
                self.assertEqual(len(tx1["segments"]), 10)
                # Second load uses cache cleanly with 0 network calls
                tx2, _meta2, _ = eval_clips._load_or_fetch_video_cache(entry, os.path.join(tmp, "videos"), mode="local", audio_mode="none", allow_transcribe=False)
                self.assertEqual(mock_tx.call_count, 1)
                self.assertEqual(tx2["segments"], tx1["segments"])

    def test_stage2_sees_ending_and_scales_pool_limit(self):
        # Build a 70s long opening clip (>1300 chars) followed by 28 non-overlapping filler clips
        long_open = [
            {"start": 0.0, "end": 12.0, "text": "PEMBUKA CERITA PENTING YANG SANGAT MENARIK DI AWAL VIDEO INI."}
        ]
        for k in range(1, 6):
            long_open.append({
                "start": float(k * 12.0),
                "end": float((k + 1) * 12.0 - 0.1),
                "text": (
                    f"Penjelasan tengah bagian ke {k} membahas detail panjang lebar mengenai konteks latar "
                    "belakang peristiwa sebelum kejutan besar terjadi di akhir kalimat nanti teman teman "
                    "semuanya agar durasi teks melewati batas seribu seratus karakter di Stage Dua."
                ),
            })
        long_open.append({
            "start": 60.0,
            "end": 70.0,
            "text": "Dan akhirnya keluar PUNCHLINE AKHIR PENENTU YANG WAJIB TERBACA.",
        })
        filler_segs = []
        base_t = 80.0
        for idx in range(28):
            for sub in range(3):
                filler_segs.append({
                    "start": base_t,
                    "end": base_t + 8.0,
                    "text": f"Cerita pengisi nomor {idx} bagian {sub} selesai dengan jelas.",
                })
                base_t += 8.2
            base_t += 2.0

        segs = long_open + filler_segs
        seen_payload = []

        def fake_llm(prompt: str) -> str:
            if "Finishing Editor" in prompt:
                return json.dumps({"polished": []})
            if "Head Editor" in prompt:
                payload = json.loads(prompt.split("Candidates:\n", 1)[1].strip())
                seen_payload.extend(payload)
                return json.dumps({
                    "selected": [{"id": 0, "score": 95, "title": "Punchline Caught"}]
                })
            clips = [{
                "first": 0,
                "last": 6,
                "peak": 6,
                "score": 95,
                "title": "Long Clip",
                "standalone": True,
                "story_complete": True,
            }]
            for j in range(28):
                f_i = 7 + j * 3
                clips.append({
                    "first": f_i,
                    "last": f_i + 2,
                    "peak": f_i + 1,
                    "score": 88 - (j % 15),
                    "title": f"Extra {j}",
                    "standalone": True,
                    "story_complete": True,
                })
            return json.dumps({"clips": clips})

        res = highlights.get_highlights(
            {"duration": base_t, "segments": segs},
            num_clips=7,
            min_clip_s=20.0,
            max_clip_s=70.0,
            llm_fn=fake_llm,
            zero_api=False,
        )
        self.assertEqual(len(seen_payload), 28)
        long_entry = seen_payload[0]["transcript"]
        self.assertIn("PEMBUKA CERITA PENTING", long_entry)
        self.assertIn(" [...] ", long_entry)
        self.assertIn("PUNCHLINE AKHIR PENENTU YANG WAJIB TERBACA.", long_entry)
        self.assertGreaterEqual(len(res["highlights"]), 1)

    def test_step2_flags_penalize_and_tag_stage2_instead_of_dropping(self):
        segs = _build_segments(30, seg_s=7.0, gap_s=0.2)
        stage2_prompts = []
        stage2_payloads = []

        def fake_llm(prompt: str) -> str:
            if "Finishing Editor" in prompt:
                return json.dumps({"polished": []})
            if "Head Editor" in prompt:
                stage2_prompts.append(prompt)
                payload = json.loads(prompt.split("Candidates:\n", 1)[1].strip())
                stage2_payloads.extend(payload)
                return json.dumps({
                    "selected": [{"id": 1, "score": 94, "title": "Flagged Moment Promoted"}]
                })
            return json.dumps({
                "clips": [
                    {
                        "first": 1,
                        "last": 4,
                        "peak": 2,
                        "score": 90,
                        "title": "Clean Moment",
                        "standalone": True,
                        "story_complete": True,
                    },
                    {
                        "first": 10,
                        "last": 13,
                        "peak": 11,
                        "score": 88,
                        "title": "Flagged Needs Context",
                        "standalone": False,
                        "story_complete": False,
                    },
                    {
                        "first": 18,
                        "last": 21,
                        "peak": 19,
                        "score": 5,
                        "title": "Low Score Floor Clamp",
                        "standalone": False,
                        "story_complete": False,
                    },
                ]
            })

        tr: dict = {}
        res = highlights.get_highlights(
            {"duration": segs[-1]["end"], "segments": segs},
            num_clips=1,
            llm_fn=fake_llm,
            zero_api=False,
            trace=tr,
        )
        self.assertEqual(len(tr["after_flag_filter"]), len(tr["stage1_raw"]))
        self.assertEqual(len(stage2_payloads), 3)
        by_title = {item["title"]: item for item in stage2_payloads}
        self.assertEqual(by_title["Clean Moment"]["stage1_score"], 90)
        self.assertNotIn("needs_context", by_title["Clean Moment"])
        self.assertNotIn("may_cut_early", by_title["Clean Moment"])
        self.assertEqual(by_title["Flagged Needs Context"]["stage1_score"], 72)
        self.assertTrue(by_title["Flagged Needs Context"].get("needs_context"))
        self.assertTrue(by_title["Flagged Needs Context"].get("may_cut_early"))
        self.assertEqual(by_title["Low Score Floor Clamp"]["stage1_score"], 0)
        self.assertIn("mild negatives, not grounds for rejection", stage2_prompts[0])
        self.assertIn("Flagged Moment Promoted", res["highlights"][0]["title"])

    def test_step3b_mid_run_failure_reports_and_resumes_from_stage1_cache(self):
        segs = _build_segments(
            140,
            seg_s=9.0,
            gap_s=0.3,
            text_pad=("Tambahan kalimat agak panjang biar lewat batas window. " * 5).strip(),
        )
        tx = {"duration": segs[-1]["end"], "segments": segs}
        stage1_calls = []

        with tempfile.TemporaryDirectory() as s1_cache, patch("luna.clipper.highlights.time.sleep"):
            def run1_llm(prompt: str) -> str:
                if "Finishing Editor" in prompt:
                    return json.dumps({"polished": []})
                if "Head Editor" in prompt:
                    return json.dumps({"selected": [{"id": 0, "score": 91, "title": "Win 0 Pick"}]})
                if "Already selected time ranges" in prompt:
                    return json.dumps({"clips": []})
                stage1_calls.append(prompt[:40])
                if "120 [" in prompt:
                    raise RuntimeError("transient quota 429")
                return json.dumps({
                    "clips": [
                        {"first": 2, "last": 6, "peak": 4, "score": 91, "title": "Win 0 Pick", "standalone": True, "story_complete": True}
                    ]
                })

            res1 = highlights.get_highlights(
                tx,
                num_clips=1,
                llm_fn=run1_llm,
                polish_boundaries=True,
                zero_api=False,
                stage1_cache_dir=s1_cache,
                failed_window_retry_delay_s=0.0,
            )
            self.assertEqual(res1["windows_total"], 2)
            self.assertEqual(res1["windows_failed"], 1)
            self.assertLess(res1["coverage_pct"], 100.0)
            self.assertEqual(len(os.listdir(s1_cache)), 1)
            # Pass 1 hits win0 + win1 (failx3), retry hits win1 once (failx3)
            self.assertGreaterEqual(len(stage1_calls), 4)

            stage1_calls.clear()

            def run2_llm(prompt: str) -> str:
                if "Finishing Editor" in prompt:
                    return json.dumps({"polished": []})
                if "Head Editor" in prompt:
                    return json.dumps({
                        "selected": [
                            {"id": 0, "score": 91, "title": "Win 0 Pick"},
                            {"id": 1, "score": 90, "title": "Win 1 Pick"},
                        ]
                    })
                stage1_calls.append(prompt[:40])
                if "120 [" in prompt:
                    return json.dumps({
                        "clips": [
                            {"first": 120, "last": 124, "peak": 122, "score": 90, "title": "Win 1 Pick", "standalone": True, "story_complete": True}
                        ]
                    })
                raise AssertionError("Window 0 should be loaded from Stage 1 disk cache, not called again")

            res2 = highlights.get_highlights(
                tx,
                num_clips=2,
                llm_fn=run2_llm,
                polish_boundaries=True,
                zero_api=False,
                stage1_cache_dir=s1_cache,
                failed_window_retry_delay_s=0.0,
            )
            self.assertEqual(res2["windows_total"], 2)
            self.assertEqual(res2["windows_failed"], 0)
            self.assertEqual(res2["coverage_pct"], 100.0)
            self.assertEqual(len(stage1_calls), 1)
            self.assertEqual(len(os.listdir(s1_cache)), 2)

    def test_step3b_concurrency_and_rate_limiter(self):
        import threading
        import time

        segs = _build_segments(
            140,
            seg_s=9.0,
            gap_s=0.3,
            text_pad=("Tambahan kalimat agak panjang biar lewat batas window. " * 5).strip(),
        )
        tx = {"duration": segs[-1]["end"], "segments": segs}
        lock = threading.Lock()
        in_flight = 0
        max_seen = 0

        def tracking_llm(prompt: str) -> str:
            nonlocal in_flight, max_seen
            if "Finishing Editor" in prompt or "Head Editor" in prompt:
                return json.dumps({"polished": [], "selected": [{"id": 0, "score": 90, "title": "Ok"}]})
            with lock:
                in_flight += 1
                max_seen = max(max_seen, in_flight)
            try:
                time.sleep(0.02)
                return json.dumps({
                    "clips": [
                        {"first": 1, "last": 4, "peak": 2, "score": 90, "title": "Ok", "standalone": True, "story_complete": True}
                    ]
                })
            finally:
                with lock:
                    in_flight -= 1

        with patch.dict(os.environ, {"LLM_CONCURRENCY": "1"}):
            highlights.get_highlights(tx, num_clips=1, llm_fn=tracking_llm, zero_api=False)
        self.assertEqual(max_seen, 1)

        llm_mod.reset_llm_rate_limiter()
        try:
            with patch.dict(os.environ, {"LLM_MIN_INTERVAL_S": "0.05"}):
                t0 = time.monotonic()
                llm_mod._enforce_llm_rate_limit()
                llm_mod._enforce_llm_rate_limit()
                elapsed = time.monotonic() - t0
                self.assertGreaterEqual(elapsed, 0.04)
        finally:
            llm_mod.reset_llm_rate_limiter()

    def test_step3b_gemini_per_minute_429_retries_same_model_once(self):
        import types

        llm_mod.reset_gemini_quota_cooldowns()
        calls = []

        class _FakeModels:
            def list(self):
                return []

            def generate_content(self, *, model, contents, config):
                calls.append(model)
                if model == "gemini-3.5-flash" and calls.count("gemini-3.5-flash") == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED PerMinute limit, retryDelay: '1s'")
                return types.SimpleNamespace(text='{"clips": []}', model_version=model)

        fake_client = types.SimpleNamespace(models=_FakeModels())
        try:
            with patch.object(llm_mod, "gemini_model", return_value="gemini-3.5-flash"), \
                    patch("luna.clipper.llm.time.sleep") as mock_sleep:
                resp = llm_mod.gemini_generate_with_fallback(fake_client, contents="hi", config={})
            self.assertEqual(resp.text, '{"clips": []}')
            self.assertEqual(calls, ["gemini-3.5-flash", "gemini-3.5-flash"])
            self.assertTrue(any(abs(c.args[0] - 1.0) < 0.01 for c in mock_sleep.call_args_list if c.args))
        finally:
            llm_mod.reset_gemini_quota_cooldowns()

    def test_step5d_elongation_normalization_for_hook_matching(self):
        self.assertEqual(local_scorer._normalize_elongations("Gilaaa parahhh"), "Gila parah")
        self.assertEqual(local_scorer._normalize_elongations("anjirrr biggest terrifying"), "anjir biggest terrifying")
        self.assertAlmostEqual(
            local_scorer._segment_excitement_score("Gilaaa parahhh!", "id"),
            local_scorer._segment_excitement_score("Gila parah!", "id"),
        )
        self.assertGreater(local_scorer._segment_excitement_score("Gilaaa parahhh!", "id"), 1.0)

        segs = [
            {"start": float(i * 6.0), "end": float(i * 6.0 + 5.8), "text": "Gilaaa parahhh anjirrr kaget banget!!"}
            if i in (2, 3, 4)
            else {"start": float(i * 6.0), "end": float(i * 6.0 + 5.8), "text": f"Penjelasan tenang ke {i} selesai."}
            for i in range(25)
        ]
        orig_texts = [s["text"] for s in segs]
        picks = local_scorer.score_segments_locally(segs, duration=150.0, num_clips=1)
        self.assertEqual([s["text"] for s in segs], orig_texts)
        self.assertGreaterEqual(len(picks), 1)

    def test_step5a_spacing_and_soft_jaccard_penalty(self):
        # 600s video with two top adjacent moments separated by only 12s (old target_min_gap was 75s)
        segs = []
        for i in range(60):
            s_t, e_t = float(i * 10.0), float(i * 10.0 + 9.5)
            if 12 <= i <= 14:
                txt = "Anjir gila parah kaget banget rekor bitcoin meledak triliunan hari ini!!"
            elif 16 <= i <= 18:
                txt = "Astaga kocak ngakak sumpah cerita warung bakso tetangga mendadak viral!!"
            else:
                txt = f"Pembahasan rutin biasa bernomor {i} mengenai catatan administrasi harian."
            segs.append({"start": s_t, "end": e_t, "text": txt})

        picks = local_scorer.score_segments_locally(segs, duration=600.0, num_clips=2)
        self.assertEqual(len(picks), 2)
        starts = sorted(p["start_time"] for p in picks)
        self.assertTrue(95.0 <= starts[0] <= 135.0, f"unexpected first pick: {picks}")
        self.assertTrue(145.0 <= starts[1] <= 175.0, f"unexpected second adjacent pick: {picks}")

    def test_step5b_scene_gap_uses_6s_and_090_multiplier(self):
        def _run_with_gap(gap_s: float) -> float:
            segs = [
                {
                    "start": 0.0,
                    "end": 14.0,
                    "text": (
                        "Jujur gua kaget banget ternyata faktanya di lapangan berubah total saat "
                        "kami membahas laporan operasional dan strategi bisnis kuartal kemarin."
                    ),
                },
                {
                    "start": 14.0 + gap_s,
                    "end": 30.0,
                    "text": (
                        "Padahal sebelumnya semua manajer mengira anggaran tahun ini aman "
                        "sebelum keputusan mendadak ini mengubah arah perusahaan selamanya."
                    ),
                },
            ]
            tr: dict = {}
            local_scorer.score_segments_locally(segs, duration=31.0, num_clips=1, min_clip_s=20.0, max_clip_s=45.0, trace=tr)
            return tr["chosen"][0][2]

        rank_short = _run_with_gap(0.2)
        rank_dramatic = _run_with_gap(3.0)
        rank_scene = _run_with_gap(6.5)
        self.assertAlmostEqual(rank_short, rank_dramatic, places=5)
        self.assertAlmostEqual(rank_scene, round(rank_dramatic * 0.90, 6), places=4)

    def test_step5c_low_bitrate_audio_selector(self):
        from unittest.mock import MagicMock
        from luna.clipper import downloader

        captured_opts = []

        class _CaptureYdl:
            def __init__(self, opts):
                captured_opts.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def extract_info(self, url, download=True):
                raise RuntimeError("stop-after-capture")

        with tempfile.TemporaryDirectory() as tmp:
            fake_ytdlp = MagicMock()
            fake_ytdlp.YoutubeDL.side_effect = _CaptureYdl
            with patch.object(downloader, "_import_ytdlp", return_value=fake_ytdlp):
                with self.assertRaisesRegex(RuntimeError, "stop-after-capture"):
                    downloader.download_audio_only("https://www.youtube.com/watch?v=testvid999", out_dir=tmp, low_bitrate=True)
            self.assertEqual(captured_opts[0]["format"], "bestaudio[abr<=70]/worstaudio/bestaudio")

    def test_step4_refine_bounds_preserves_peak_and_drops_normal_trim_back(self):
        from luna.clipper.text_boundaries import refine_clip_segment_bounds

        # 1. Start guard must not drop orphan if peak_idx == first
        segs_orphan_peak = [
            {"start": 0.0, "end": 3.0, "text": "parah."},
            {"start": 3.2, "end": 13.0, "text": "Cerita berlanjut jelas sekali."},
            {"start": 13.2, "end": 23.0, "text": "Semua penonton kaget mendengar hasilnya."},
            {"start": 23.2, "end": 30.0, "text": "Kenapa bisa begitu karena"},
        ]
        f1, l1 = refine_clip_segment_bounds(
            segs_orphan_peak, 0, 3, min_s=15.0, target_max_s=60.0, soft_max_s=68.0, peak_idx=0
        )
        self.assertEqual(f1, 0)
        # Normal path (<= soft_max_s): bad end at 3 without room to extend must NOT trim back past orig_last=3
        self.assertEqual(l1, 3)

        # 2. Over soft_max_s ceiling must still preserve peak_idx and min(peak_idx + 1, orig_last)
        segs_long = [
            {"start": i * 8.0, "end": i * 8.0 + 7.8, "text": f"Segmen lengkap bagian ke {i}."}
            for i in range(12)
        ]
        # peak_idx = 6 ends at 55.8s, +1 ends at 63.8s (<= soft_max_s=68s); peak_idx=7 fits at 63.8s while +1=71.8s exceeds 68s
        for pk in (0, 2, 6, 7):
            rf, rl = refine_clip_segment_bounds(
                segs_long, 0, 11, min_s=15.0, target_max_s=45.0, soft_max_s=68.0, peak_idx=pk
            )
            self.assertLessEqual(rf, pk)
            self.assertLessEqual(pk, rl)
            if pk <= 6:
                self.assertGreaterEqual(rl, pk + 1)

        # 3. Unpunctuated ASR path (<= soft_max_s) preserves peak and orig_last when extension hits pause wall
        segs_unpunct = [
            {"start": 0.0, "end": 12.0, "text": "pembuka cerita yang menarik banget"},
            {"start": 12.1, "end": 24.0, "text": "inti kejutan utama di tengah cerita"},
            {"start": 24.1, "end": 32.0, "text": "penutup reaksi yang bikin ngakak"},
            {"start": 32.1, "end": 40.0, "text": "tapi lanjutannya masih menggantung"},
        ]
        fu, lu = refine_clip_segment_bounds(
            segs_unpunct, 0, 2, min_s=15.0, target_max_s=60.0, soft_max_s=68.0, window_stop=3, peak_idx=2
        )
        self.assertLessEqual(fu, 2)
        self.assertGreaterEqual(lu, 2)

    def test_step4_polish_marks_peak_and_preserves_bounds_invariant(self):
        segs = _build_segments(14, seg_s=7.0, gap_s=0.2)
        tx = {"duration": segs[-1]["end"], "segments": segs}
        hl = highlights._to_highlight(
            {"first": 1, "last": 6, "peak": 4, "score": 90, "title": "Peak Test"},
            segs,
            window=range(0, len(segs)),
            duration=tx["duration"],
        )
        self.assertIsNotNone(hl)
        assert hl is not None
        self.assertLessEqual(hl["_first_idx"], hl["_peak_idx"])
        self.assertLessEqual(hl["_peak_idx"], hl["_last_idx"])
        self.assertLessEqual(hl["start_time"], hl["peak_time"])
        self.assertLessEqual(hl["peak_time"], hl["end_time"])

        polish_prompts = []

        def sneaky_polish_llm(prompt: str) -> str:
            polish_prompts.append(prompt)
            # Deliberately try to drop segment 4 (the PEAK) by returning first=1, last=3
            return json.dumps({"polished": [{"id": 0, "first": 1, "last": 3}]})

        polished = highlights._polish_clip_boundaries(
            [hl],
            segs,
            duration=tx["duration"],
            min_clip_s=15.0,
            max_clip_s=60.0,
            soft_max_s=68.0,
            llm_fn=sneaky_polish_llm,
        )
        self.assertIn("<-- PEAK", polish_prompts[0])
        self.assertIn("PEAK line leaves the clip", polish_prompts[0])
        p0 = polished[0]
        self.assertLessEqual(p0["_first_idx"], p0["_peak_idx"])
        self.assertLessEqual(p0["_peak_idx"], p0["_last_idx"])
        self.assertGreaterEqual(p0["_last_idx"], 4)
        self.assertLessEqual(p0["start_time"], p0["peak_time"])
        self.assertLessEqual(p0["peak_time"], p0["end_time"])

    def test_step6_resolve_local_whisper_model(self):
        from luna.clipper import config as cfg_mod

        with patch.dict(os.environ, {"LOCAL_WHISPER_MODEL": "tiny"}):
            self.assertEqual(cfg_mod.resolve_local_whisper_model(1200.0, "cpu"), "tiny")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(12000.0, "cuda"), "tiny")

        with patch.dict(os.environ, {"LOCAL_WHISPER_MODEL": ""}):
            self.assertEqual(cfg_mod.resolve_local_whisper_model(1200.0, "cuda"), "medium")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(12000.0, "cuda"), "medium")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(1800.0, "cpu"), "small")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(5400.0, "cpu"), "small")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(5401.0, "cpu"), "base")
            self.assertEqual(cfg_mod.resolve_local_whisper_model(None, "cpu"), "base")

    def test_step6_whisper_chunk_locks_detected_language(self):
        from types import SimpleNamespace
        from luna.clipper import transcriber

        init_calls = []
        tx_langs = []

        class _ChunkModel:
            def __init__(self, name, device, compute_type):
                init_calls.append((name, device, compute_type))

            def transcribe(self, audio, **kwargs):
                tx_langs.append(kwargs.get("language"))
                seg = SimpleNamespace(
                    start=1.0,
                    end=3.0,
                    text="halo dunia",
                    words=[SimpleNamespace(word="halo", start=1.0, end=2.0)],
                )
                return iter([seg]), SimpleNamespace(duration=600.0, language="id", language_probability=0.92)

        with patch.dict(os.environ, {"LOCAL_WHISPER_MODEL": ""}), \
                patch.object(transcriber, "_probe_media_duration", return_value=1300.0), \
                patch.object(transcriber, "_run_ffmpeg", side_effect=lambda cmd, **_k: open(cmd[-1], "wb").close()):
            res = transcriber._run_whisper(_ChunkModel, "/fake/audio.m4a", "cpu", None, None)

        self.assertEqual(init_calls, [("small", "cpu", "int8")])
        self.assertEqual(tx_langs, [None, "id", "id"])
        self.assertEqual(len(res["segments"]), 3)

    def test_step6_unpunctuated_asr_preserves_extension_and_peak(self):
        from luna.clipper.text_boundaries import refine_clip_segment_bounds

        segs = [
            {"start": 0.0, "end": 8.0, "text": "awal cerita biasa"},
            {"start": 8.1, "end": 16.0, "text": "tapi bagian ini puncak paling lucu banget"},
            {"start": 16.1, "end": 23.0, "text": "dan lanjutannya ternyata masih nyambung"},
            {"start": 23.1, "end": 29.0, "text": "akhirnya semua orang tertawa lepas"},
            {"start": 30.2, "end": 37.0, "text": "topik baru berikutnya"},
        ]
        # seg 2 has gap_after 0.1s (<0.35s) into seg 3 which has pause valley 1.2s -> extends 2->3 and keeps peak 1
        rf, rl = refine_clip_segment_bounds(
            segs, 0, 2, min_s=20.0, target_max_s=60.0, soft_max_s=68.0, peak_idx=1
        )
        self.assertEqual((rf, rl), (0, 3))

    def test_step3c_windows_size_bounds_and_overlap(self):
        segs_36k = [{"text": "x" * 180} for _ in range(180)]  # 180 * 200 = 36k chars -> 1 window
        ws_1 = highlights._windows(segs_36k)
        self.assertEqual(len(ws_1), 1)
        self.assertEqual((ws_1[0].start, ws_1[0].stop), (0, 180))

        segs_100k = [{"text": "x" * 180} for _ in range(500)]  # 100k chars -> 3 windows at 40k
        ws_3 = highlights._windows(segs_100k)
        self.assertEqual(len(ws_3), 3)
        self.assertEqual(ws_3[1].start, ws_3[0].stop - highlights.WINDOW_OVERLAP_SEGMENTS)

        # ~1.1M chars -> adaptive win_chars up to 100_000, stays near MAX_STAGE1_WINDOWS (12)
        segs_vod = [{"text": "x" * 180} for _ in range(5500)]
        ws_vod = highlights._windows(segs_vod)
        self.assertLessEqual(len(ws_vod), highlights.MAX_STAGE1_WINDOWS + 1)
        self.assertGreaterEqual(len(ws_vod), 11)

    def test_step3c_parse_salvages_truncated_json_and_rejects_garbage(self):
        truncated = (
            '{"clips": ['
            '{"first": 1, "last": 4, "peak": 2, "moment_type": "punchline", "score": 91, "title": "First", "standalone": true, "story_complete": true}, '
            '{"first": 10, "last": 14, "peak": 12, "moment_type": "climax", "score": 88, "title": "Second", "standalone": false, "story_complete": true}, '
            '{"first": 20, "las'
        )
        salvaged = highlights._parse(truncated)
        self.assertEqual(len(salvaged), 2)
        self.assertEqual([c["title"] for c in salvaged], ["First", "Second"])

        # Same bug when closing brace exists inside last complete object before truncated object
        truncated_no_outer = (
            '{"clips": ['
            '{"first": 5, "last": 8, "score": 84, "title": "OnlyComplete"}, '
            '{"first": 12, "last": 16, "title": "CutOff'
        )
        salvaged2 = highlights._parse(truncated_no_outer)
        self.assertEqual(len(salvaged2), 1)
        self.assertEqual(salvaged2[0]["title"], "OnlyComplete")

        with self.assertRaisesRegex(ValueError, "no JSON object"):
            highlights._parse("not json")
        with self.assertRaises(ValueError):
            highlights._parse('{"clips": [{"first": 1')
        with self.assertRaisesRegex(ValueError, "has no clips list"):
            highlights._parse('{"clips": "invalid"}')

    def test_step3c_slim_prompts_non_spreading_and_num_clips_independence(self):
        for tpl in (highlights.PROMPT, highlights.TOPUP_PROMPT, highlights.RESCUE_PROMPT):
            for dropped in ("hook_score", "emotion_score", "payoff_score", "standalone_score", "hook_opening", "payoff_closing"):
                self.assertNotIn(dropped, tpl)
        self.assertNotIn("spread across", highlights.PROMPT.lower())
        self.assertNotIn("return at least", highlights.PROMPT.lower())
        self.assertIn("Pick between {min_count} and {count}", highlights.PROMPT)

        # Multi-window Stage 1 prompt must be byte-for-byte identical between num_clips=5 and num_clips=10
        segs = _build_segments(140, seg_s=9.0, gap_s=0.3, text_pad=("Tambahan kalimat panjang. " * 20).strip())
        tx = {"duration": segs[-1]["end"], "segments": segs}
        prompts_by_n = {}

        for n in (5, 10):
            captured = []

            def fake_llm(prompt: str, _bucket=captured) -> str:
                if "Head Editor" in prompt or "Finishing Editor" in prompt or "Already selected time ranges" in prompt:
                    return json.dumps({"selected": [], "polished": [], "clips": []})
                _bucket.append(prompt)
                return json.dumps({
                    "clips": [
                        {"first": 2 + k * 8, "last": 6 + k * 8, "score": 90, "title": f"Ok{k}", "standalone": True, "story_complete": True}
                        for k in range(10)
                    ]
                })

            highlights.get_highlights(tx, num_clips=n, llm_fn=fake_llm, zero_api=False)
            prompts_by_n[n] = captured

        self.assertGreaterEqual(len(prompts_by_n[5]), 2)
        self.assertEqual(prompts_by_n[5], prompts_by_n[10])

    def test_step3c_dynamic_timeout_and_token_trace(self):
        self.assertEqual(llm_mod.gemini_timeout_ms_for_prompt("a" * 24_000), 90_000)
        self.assertEqual(llm_mod.gemini_timeout_ms_for_prompt("a" * 24_001), 240_000)
        self.assertEqual(llm_mod.gemini_timeout_ms_for_prompt("a" * 70_000), 240_000)
        self.assertEqual(llm_mod.gemini_timeout_ms_for_prompt("a" * 70_001), 300_000)

        segs = _build_segments(20, seg_s=7.0, gap_s=0.2)

        def fake_llm(_prompt: str) -> str:
            return json.dumps({"clips": [{"first": 1, "last": 4, "peak": 2, "score": 88, "title": "Tok", "standalone": True, "story_complete": True}]})

        fake_llm.get_last_call_meta = lambda: {
            "model_used": "gemini-3.6-flash",
            "finish_reason": "STOP",
            "output_tokens": 512,
            "thoughts_tokens": 128,
        }
        tr: dict = {}
        highlights.get_highlights({"duration": segs[-1]["end"], "segments": segs}, num_clips=1, llm_fn=fake_llm, zero_api=False, trace=tr)
        self.assertEqual(tr["windows"][0]["output_tokens"], 512)
        self.assertEqual(tr["windows"][0]["thoughts_tokens"], 128)

    def test_step3c_gemini_json_config_thinking_fallback_and_max_tokens_cache_guard(self):
        from types import SimpleNamespace

        cfg3 = llm_mod.build_gemini_json_config("gemini-3.5-flash")
        self.assertEqual(cfg3["max_output_tokens"], 16384)
        self.assertEqual(cfg3["thinking_config"], {"thinking_level": "MEDIUM"})

        cfg25 = llm_mod.build_gemini_json_config("gemini-2.5-flash")
        self.assertEqual(cfg25["max_output_tokens"], 16384)
        self.assertEqual(cfg25["thinking_config"], {"thinking_budget": 4096})

        llm_mod.reset_gemini_quota_cooldowns()
        seen_cfgs = []

        class _RejectThinkingModels:
            def list(self):
                return []

            def generate_content(self, *, model, contents, config):
                seen_cfgs.append(dict(config))
                if "thinking_config" in config:
                    raise RuntimeError("400 INVALID_ARGUMENT: thinkingConfig is not supported by this model")
                return types_ns(text='{"clips": []}', model_version=model)

        types_ns = SimpleNamespace
        fake_client = SimpleNamespace(models=_RejectThinkingModels())
        try:
            with patch.object(llm_mod, "gemini_model", return_value="gemini-no-think"):
                resp = llm_mod.gemini_generate_with_fallback(fake_client, contents="hi", config=cfg3)
            self.assertEqual(resp.text, '{"clips": []}')
            self.assertEqual(len(seen_cfgs), 2)
            self.assertIn("thinking_config", seen_cfgs[0])
            self.assertNotIn("thinking_config", seen_cfgs[1])
        finally:
            llm_mod.reset_gemini_quota_cooldowns()

        with tempfile.TemporaryDirectory() as tmp:
            # Stage 1 cache skips MAX_TOKENS writes and ignores existing MAX_TOKENS files
            highlights._write_stage1_cache(
                tmp,
                "k_max",
                '{"clips": [{"first": 1, "last": 3, "score": 80}]}',
                {"model_used": "m", "finish_reason": "MAX_TOKENS"},
            )
            self.assertEqual(os.listdir(tmp), [])
            stale_path = os.path.join(tmp, "k_old_max.json")
            with open(stale_path, "w", encoding="utf-8") as f:
                json.dump({"created_at": 9999999999.0, "finish_reason": "MAX_TOKENS", "raw_text": '{"clips": []}'}, f)
            self.assertIsNone(highlights._read_stage1_cache(tmp, "k_old_max"))

            # EvalLLMHarness skips writing MAX_TOKENS and refreshes stale MAX_TOKENS entries on record
            eval_cache = os.path.join(tmp, "eval_llm")
            calls = []

            def fake_eval_fn(prompt: str) -> dict:
                calls.append(prompt)
                if len(calls) == 1:
                    return {"text": '{"clips": []}', "finish_reason": "MAX_TOKENS", "model_used": "m"}
                return {"text": '{"clips": [{"first": 1, "last": 2}]}', "finish_reason": "STOP", "model_used": "m"}

            harness = eval_clips._EvalLLMHarness(llm_cache="record", cache_dir=eval_cache, min_interval=0.0, call_fn=fake_eval_fn)
            harness("same prompt")
            self.assertFalse(os.path.exists(eval_cache))

            cpath = harness._cache_path("same prompt")
            os.makedirs(eval_cache, exist_ok=True)
            with open(cpath, "w", encoding="utf-8") as f:
                json.dump({"finish_reason": "MAX_TOKENS", "text": "stale"}, f)
            out2 = harness("same prompt")
            self.assertEqual(out2, '{"clips": [{"first": 1, "last": 2}]}')
            self.assertEqual(len(calls), 2)
            with open(cpath, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["finish_reason"], "STOP")


if __name__ == "__main__":
    unittest.main()
