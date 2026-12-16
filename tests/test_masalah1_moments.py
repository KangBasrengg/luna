import json
import os
import threading
import time
import unittest
from unittest.mock import patch

from luna.clipper import highlights, local_scorer
from luna.clipper.text_boundaries import (
    detect_content_type,
    group_utterances,
    segment_topics_texttiling,
)


def _make_listicle_segments():
    """Three distinct GitHub repo items (~35s each) with rich topic vocabulary."""
    items = [
        (
            "Number 1 is an insane Docker container visualizer for your terminal.",
            [
                "Every developer hates memorizing cryptic Docker CLI flags and container logs.",
                "This Docker dashboard shows CPU memory networks and live container stdout cleanly.",
                "You can restart broken Docker images with one keystroke right inside your terminal.",
                "That makes Docker debugging ten times faster for backend engineers.",
            ],
        ),
        (
            "Next up, number 2 is a local Rust compiler benchmark toolkit.",
            [
                "Compiling massive Rust crates usually burns minutes waiting for cargo builds.",
                "This Rust profiler traces every slow macro and generic monomorphization bottleneck.",
                "Engineers cut their Rust compile time in half after inspecting the flamegraph.",
                "It works offline with zero cloud telemetry on any Rust workspace.",
            ],
        ),
        (
            "Next up, number 3 is an open-source Postgres query optimizer.",
            [
                "Slow Postgres joins silently kill production API latency under traffic spikes.",
                "This Postgres analyzer inspects explain plans and suggests exact composite indexes.",
                "Teams reduced Postgres database load by seventy percent in one afternoon.",
                "Every backend team running Postgres should keep this analyzer handy.",
            ],
        ),
    ]
    segs = []
    t = 0.0
    for intro, lines in items:
        segs.append({"start": round(t, 2), "end": round(t + 6.5, 2), "text": intro})
        t += 7.0
        for ln in lines:
            segs.append({"start": round(t, 2), "end": round(t + 6.5, 2), "text": ln})
            t += 7.0
    return segs, t


class TestMasalah1Moments(unittest.TestCase):
    def test_utterance_grouping_merges_fragments_without_touching_complete_sentences(self):
        raw = [
            {"start": 0.0, "end": 1.4, "text": "Kalau lu mau sukses"},
            {"start": 1.5, "end": 3.1, "text": "lu harus mulai sekarang."},
            {"start": 3.3, "end": 6.5, "text": "Jangan tunggu sempurna dulu."},
            {"start": 7.5, "end": 9.0, "text": "Pause panjang memisahkan kalimat"},
            {"start": 9.2, "end": 11.0, "text": "baru setelah jeda."},
        ]
        grouped = group_utterances(raw)
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped[0]["text"], "Kalau lu mau sukses lu harus mulai sekarang.")
        self.assertEqual(grouped[1]["text"], "Jangan tunggu sempurna dulu.")
        self.assertEqual(grouped[2]["text"], "Pause panjang memisahkan kalimat baru setelah jeda.")

    def test_texttiling_and_content_type_detection(self):
        listicle_segs, listicle_dur = _make_listicle_segments()
        bounds = segment_topics_texttiling(listicle_segs)
        # Expect boundaries at 0, index 5 (Repo 2), index 10 (Repo 3)
        self.assertIn(0, bounds)
        self.assertIn(5, bounds)
        self.assertIn(10, bounds)
        self.assertEqual(
            detect_content_type(listicle_segs, listicle_dur, topic_boundaries=bounds),
            "listicle",
        )

        # Low-speech gaming video (< 65 wpm): 25 words in 120s -> 12.5 wpm
        gaming_segs = [
            {"start": 5.0, "end": 9.0, "text": "Waduh mobil polisi datang!"},
            {"start": 42.0, "end": 46.0, "text": "Anjir meledak parah!"},
            {"start": 88.0, "end": 93.0, "text": "Kabur cepat woy gila!"},
        ]
        self.assertEqual(detect_content_type(gaming_segs, 120.0), "gaming")

        # Dense podcast talk (> 100 wpm, single continuous story)
        talk_segs = [
            {
                "start": i * 5.0,
                "end": (i + 1) * 5.0 - 0.1,
                "text": (
                    "Waktu gua membangun bisnis sepatu dari nol bersama tim kecil, "
                    "tantangan terbesar adalah menjaga kualitas bahan baku setiap bulan."
                ),
            }
            for i in range(12)
        ]
        self.assertEqual(detect_content_type(talk_segs, 60.0), "talk")

    def test_gemini_two_stage_pipeline_filters_incomplete_and_runs_stage2_global_rank(self):
        listicle_segs, listicle_dur = _make_listicle_segments()
        heatmap = [{"start": 0.0, "end": 35.0, "value": 0.99}]
        prompts_seen = []

        def fake_llm(prompt: str) -> str:
            prompts_seen.append(prompt)
            if "Head Editor" in prompt:
                # Stage 2 Global Ranking: promote Postgres clip (focus match) to #1
                return json.dumps({
                    "selected": [
                        {
                            "id": 1,
                            "score": 96,
                            "title": "Postgres Query Optimizer Cuts Load 70%",
                            "caption": "How one open-source analyzer fixes slow production SQL joins.",
                        }
                    ]
                })
            # Stage 1: return 1 incomplete clip (must be rejected) + 2 valid candidates
            return json.dumps({
                "clips": [
                    {
                        "first": 0,
                        "last": 3,
                        "score": 98,
                        "title": "Incomplete Cut",
                        "caption": "Needs prior context.",
                        "hook_opening": "Weak",
                        "payoff_closing": "Unfinished",
                        "standalone": False,
                        "story_complete": False,
                    },
                    {
                        "first": 0,
                        "last": 4,
                        "score": 88,
                        "title": "Docker Terminal Visualizer",
                        "caption": "Inspect Docker logs faster.",
                        "hook_opening": "Relatable Docker pain point",
                        "payoff_closing": "10x faster debugging",
                        "standalone": True,
                        "story_complete": True,
                    },
                    {
                        "first": 10,
                        "last": 14,
                        "score": 84,
                        "title": "Postgres Optimizer",
                        "caption": "Fix slow Postgres joins.",
                        "hook_opening": "Production latency killer",
                        "payoff_closing": "70% load drop",
                        "standalone": True,
                        "story_complete": True,
                    },
                ]
            })

        res = highlights.get_highlights(
            {"duration": listicle_dur, "segments": listicle_segs},
            num_clips=1,
            llm_fn=fake_llm,
            heatmap=heatmap,
            focus_prompt="Postgres database latency",
            clip_language="en",
            zero_api=False,
        )
        self.assertEqual(res.get("content_type"), "listicle")
        # Stage 1 must NOT inject [REPLAYED] on listicle/talk and MUST inject [TOPIC SHIFT]
        self.assertGreaterEqual(len(prompts_seen), 2)
        self.assertNotIn("[REPLAYED", prompts_seen[0])
        self.assertIn("--- [TOPIC SHIFT] ---", prompts_seen[0])
        self.assertIn("Head Editor", prompts_seen[-1])

        picks = res["highlights"]
        self.assertEqual(len(picks), 1)
        # Stage 2 selected the Postgres candidate and rejected the standalone=False clip
        self.assertIn("Postgres", picks[0]["title"])
        self.assertEqual(picks[0]["score"], 96)
        # Internal helper keys must be stripped before returning
        for k in picks[0].keys():
            self.assertFalse(k.startswith("_"))

    def test_stage1_multi_window_executes_in_parallel(self):
        # Build a transcript large enough to split into >= 2 windows (> 40,000 chars)
        big_segs = []
        t = 0.0
        for i in range(420):
            txt = (
                f"Segmen cerita panjang nomor {i} membahas strategi bisnis UMKM digital modern "
                f"dan pengelolaan arus kas operasional secara disiplin agar usaha terus tumbuh sehat."
            )
            big_segs.append({"start": t, "end": t + 4.0, "text": txt})
            t += 4.1

        active = 0
        max_concurrent = 0
        lock = threading.Lock()

        def slow_parallel_llm(prompt: str) -> str:
            nonlocal active, max_concurrent
            if "Head Editor" in prompt:
                return json.dumps({"selected": [{"id": 0, "score": 91, "title": "Strategi UMKM", "caption": "Ringkas."}]})
            with lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            time.sleep(0.08)
            with lock:
                active -= 1
            # Extract first valid segment index from prompt lines
            for line in prompt.splitlines():
                parts = line.split(" ", 1)
                if parts and parts[0].isdigit() and "[0" in line or (parts and parts[0].isdigit() and "[" in line):
                    idx = int(parts[0])
                    return json.dumps({
                        "clips": [{
                            "first": idx,
                            "last": idx + 5,
                            "score": 85,
                            "title": f"Clip {idx}",
                            "caption": "Cerita tuntas.",
                            "standalone": True,
                            "story_complete": True,
                        }]
                    })
            return json.dumps({"clips": []})

        with patch.dict(os.environ, {"LLM_CONCURRENCY": "3"}):
            res = highlights.get_highlights(
                {"duration": t, "segments": big_segs},
                num_clips=2,
                llm_fn=slow_parallel_llm,
                zero_api=False,
            )
        self.assertGreaterEqual(max_concurrent, 2, "Stage 1 multi-window LLM calls should run concurrently when LLM_CONCURRENCY > 1")
        self.assertGreaterEqual(len(res["highlights"]), 1)

        # Default LLM_CONCURRENCY=1 runs paced sequentially
        active = 0
        max_concurrent = 0
        with patch.dict(os.environ, {"LLM_CONCURRENCY": ""}):
            res_seq = highlights.get_highlights(
                {"duration": t, "segments": big_segs},
                num_clips=2,
                llm_fn=slow_parallel_llm,
                zero_api=False,
            )
        self.assertEqual(max_concurrent, 1)
        self.assertGreaterEqual(len(res_seq["highlights"]), 1)

    def test_local_scorer_respects_topic_boundaries_focus_and_gaming_leadup(self):
        # 1. Listicle topic boundary + strict Moment Focus
        listicle_segs, listicle_dur = _make_listicle_segments()
        picks = local_scorer.score_segments_locally(
            listicle_segs,
            duration=listicle_dur,
            num_clips=1,
            min_clip_s=20.0,
            max_clip_s=55.0,
            focus_prompt="Postgres query optimizer",
            clip_language="en",
        )
        self.assertEqual(len(picks), 1)
        # Repo 3 starts at segment 10 (t=70.0s); clip must stay cleanly inside Repo 3 without crossing into Repo 2
        self.assertGreaterEqual(picks[0]["start_time"], 69.5)
        self.assertLessEqual(picks[0]["end_time"], listicle_dur + 0.5)

        # 2. Gaming lead-up peak strategy (15-25s before peak + 8-12s tail after)
        gaming_segs = []
        for i in range(30):
            s = i * 5.0
            e = s + 4.5
            txt = "Anjir meledak parah banget!" if i == 15 else f"Jalan pelan {i}."
            gaming_segs.append({"start": s, "end": e, "text": txt})
        heatmap = [{"start": 74.0, "end": 78.0, "value": 0.98}]
        g_picks = local_scorer.score_segments_locally(
            gaming_segs,
            duration=150.0,
            num_clips=1,
            min_clip_s=20.0,
            max_clip_s=55.0,
            heatmap=heatmap,
            clip_language="id",
        )
        self.assertEqual(len(g_picks), 1)
        # Peak is ~76s; clip should open roughly 15-25s before peak (around 50-62s) and include aftermath (>= 80s)
        self.assertLessEqual(g_picks[0]["start_time"], 64.0)
        self.assertGreaterEqual(g_picks[0]["start_time"], 45.0)
        self.assertGreaterEqual(g_picks[0]["end_time"], 80.0)

    def test_100min_transcript_texttiling_and_local_scorer_speed_benchmark(self):
        # Synthetic 100-minute (6000s) transcript with 1,500 utterance segments across 20 topics
        topics = [
            "keuangan investasi saham obligasi reksadana tabungan darurat",
            "kesehatan olahraga lari tidur nutrisi protein vitamin otot",
            "teknologi pemrograman python server database cloud jaringan",
            "bisnis pemasaran pelanggan penjualan margin operasional produk",
            "pendidikan beasiswa riset kuliah kurikulum skripsi perpustakaan",
            "kuliner masakan rempah kopi resep restoran katering bahan",
            "otomotif mesin motor listrik baterai suspensi ban bengkel",
            "fotografi kamera lensa cahaya studio komposisi warna potret",
        ]
        long_segs = []
        for i in range(1500):
            vocab = topics[(i // 75) % len(topics)]
            s = i * 4.0
            long_segs.append({
                "start": s,
                "end": s + 3.7,
                "text": f"Pembahasan menarik tentang {vocab} nomor {i}.",
            })

        t0 = time.perf_counter()
        bounds = segment_topics_texttiling(long_segs)
        tt_elapsed = time.perf_counter() - t0
        self.assertGreaterEqual(len(bounds), 5)
        self.assertLess(tt_elapsed, 0.40, f"TextTiling took {tt_elapsed:.3f}s on 100m transcript")

        t1 = time.perf_counter()
        picks = local_scorer.score_segments_locally(
            long_segs,
            duration=6000.0,
            num_clips=5,
            clip_language="id",
        )
        sc_elapsed = time.perf_counter() - t1
        self.assertEqual(len(picks), 5)
        self.assertLess(sc_elapsed, 1.5, f"Local scorer took {sc_elapsed:.3f}s on 100m transcript")


if __name__ == "__main__":
    unittest.main()
