# Recall Final Report (`fix/recall` @ `e130bb9`) vs Baseline `v3.1.2` (`bce02bc`)

- Branch: `fix/recall` (10 commits on top of `v3.1.2` `bce02bc`)
- Pinned Gemini config model: `gemini-3.5-flash` (served as `gemini-3.6-flash` via `model_version`)
- Audio policy in Local mode (`--audio cache`): `audio=full` (`low_bitrate`, `<=70 kbps`) for all 4 `<=2h` videos in `eval/recall.json`; `audio=none` for `>2h` `game-windah-long` in `eval/recall_long.json`
- CI verification on `e130bb9`: `ruff check luna tests tests_browser` (`All checks passed!`), `unittest discover -v` (`410/410 OK` in `78.621s`, with `FREE_FAST_MODE=0`)

## Ringkasan Perbandingan Baseline vs Final (Template 0c)

| Suite / Langkah | Mode | Recall N | Recall 2N | Momen mati di (S1 / failed / flag-ov / pool-trunc / S2 / final) | windows_failed | Panggilan LLM |
|---|---|---|---|---|---|---|
| 0c Baseline `v3.1.2` (`recall.json`, 41) | local | 26.8% (11/41) | 46.3% (19/41) | `missed_candidates:1 / candidates:29 / chosen:11` | 0 | 0 |
| Final `e130bb9` (`recall.json`, 41) | local | **34.2% (14/41)** | **51.2% (21/41)** | `missed_candidates:1 / candidates:26 / chosen:14` | 0 | 0 |
| 0c Baseline `v3.1.2` (`recall_long.json`, 14) | local | 14.3% (2/14) | 21.4% (3/14) | `candidates:12 / chosen:2` | 0 | 0 |
| Final `e130bb9` (`recall_long.json`, 14) | local | 14.3% (2/14) | 14.3% (2/14) | `candidates:12 / chosen:2` | 0 | 0 |
| 0c Baseline `v3.1.2` (`recall.json`, 41) | gemini | 36.6% (15/41) | - | `missed_in_s1:9 / failed_window:5 / after_flag_filter:3 / stage2_pool:9 / final:15` | 1 | 26 (23 cache + 3 live) |
| Final `e130bb9` (`recall.json`, 41) | gemini | 36.6% (15/41) | - | `missed_in_s1:7 / failed_window:0 / after_flag_filter:7 / after_drop_overlaps:1 / stage2_pool:11 / final:15` | **0** | **15** (12 cache + 3 live) |
| 0c Baseline `v3.1.2` (`recall_long.json`, 14) | gemini | 0.0% (0/14) | - | `missed_in_s1:12 / stage2_pool:2` | 0 | 7 (7 live) |
| Final `e130bb9` (`recall_long.json`, 14) | gemini | 0.0% (0/14) | - | `missed_in_s1:5 / after_drop_overlaps:5 / stage2_pool:4` | 0 | **4** (1 cache + 3 live) |

### Ringkasan Perubahan Utama di Trace

- **Mode Local (`recall.json`):** Recall `@ N` naik **+7,4 pp (`11/41 -> 14/41`, naik +27%)** dan `@ 2N` naik **+4,9 pp (`19/41 -> 21/41`)**. `pod-ferry` melonjak dari `2/11 -> 5/11`, `edu-timothy-1` naik dari `3/10 -> 4/10` (`8/10 @ 2N`), sementara audio penuh low-bitrate + elongasi (`\1`) + pelonggaran diversity + proteksi peak membawa `40/41` momen ke dalam `candidates`.
- **Mode Gemini (`recall.json`):**
  - `windows_failed` turun dari `1 -> 0` (coverage naik dari `48.86%` di `edu-timothy-1` menjadi `99.83%-99.99%` di semua video).
  - Deteksi Stage 1 (`after_flag_filter + after_drop_overlaps + stage2_pool + final`) melonjak dari **`27/41 (65.9%) -> 34/41 (82.9%)`**, dan `missed_in_s1` turun dari `9 -> 7`.
  - Panggilan LLM berkurang hampir separuh: **`26 -> 15` call** untuk 4 video, tanpa satu pun truncation `MAX_TOKENS` (`finish_reason = STOP` di semua 7 window Stage 1).
- **Mode Gemini (`recall_long.json` 2,5 jam):** Window Stage 1 turun dari `5 -> 2` (total panggilan `7 -> 4` call), deteksi Stage 1 melonjak hampir 5x lipat dari **`2/14 (14.3%) -> 9/14 (64.3%)`** (`missed_in_s1: 12 -> 5`), namun 5 momen tertahan di `pool_limit=40` (`after_drop_overlaps:5` dari 70 kandidat) dan 4 momen kalah ranking di `stage2_pool`.
- **Alasan recall final Gemini stagnan di `15/41` & `0/14` meski Stage 1 melonjak:** bottleneck utama kini bergeser murni ke hulu **seleksi Stage 2** (`stage2_pool`: `11/41` di `recall.json` + `4/14` di `recall_long.json`), **pruning overlap pra-Stage 2** (`after_flag_filter`: `7/41`), dan **`pool_limit = 40`** pada VOD panjang (`5/14` dari 70 kandidat).

## Per-Video Breakdown (`eval/recall.json`)

### Mode Local Final (`eval/runs/final_local`)
- **edu-timothy-1** (`dur=1258s`, `num_clips=10`, `coverage=100.0%`, `audio=full`, `candidates=70`): N=`4/10` (40.0%, vs baseline 30.0%), 2N=`8/10` (80.0%, vs baseline 70.0%), `candidates:6, chosen:4`
- **pod-ferry** (`dur=3075s`, `num_clips=10`, `coverage=100.0%`, `audio=full`, `candidates=169`): N=`5/11` (45.5%, vs baseline 18.2%), 2N=`6/11` (54.5%, vs baseline 45.5%), `candidates:6, chosen:5`
- **pod-komedi** (`dur=3740s`, `num_clips=10`, `coverage=100.0%`, `audio=full`, `candidates=289`): N=`3/12` (25.0%, vs baseline 33.3%), 2N=`4/12` (33.3%, vs baseline 33.3%), `missed_candidates:1, candidates:8, chosen:3`
- **game-windah-1** (`dur=2231s`, `num_clips=8`, `coverage=100.0%`, `audio=full`, `candidates=216`): N=`2/8` (25.0%, vs baseline 25.0%), 2N=`3/8` (37.5%, vs baseline 37.5%), `candidates:6, chosen:2`

### Mode Gemini Final (`eval/runs/final_gemini`, `--pin-model`, `gemini-3.6-flash`)
- **edu-timothy-1** (`dur=1258s`, `num_clips=10`, `wins=1`, `coverage=99.98%`, `windows_failed=0`): N=`3/10` (30.0%, vs baseline 50.0% dengan win0 gagal)
  - Stage 1 (`STOP`, `out=2873`, `think=4386`): `s1_raw=32`, `after_ov=26`, `s2_pool=26`, menangkap 9/10 momen GT.
  - `[0.0-30.0]` `final`, `[92.0-127.0]` `stage2_pool`, `[267.0-302.0]` `after_flag_filter`, `[364.0-399.0]` `after_flag_filter`, `[540.0-575.0]` `stage2_pool`, `[628.0-663.0]` `stage2_pool`, `[821.0-856.0]` `final`, `[911.0-946.0]` `after_flag_filter`, `[1089.0-1124.0]` `final`, `[1166.0-1201.0]` `missed_in_s1`.
- **pod-ferry** (`dur=3075s`, `num_clips=10`, `wins=2`, `coverage=99.88%`, `windows_failed=0`): N=`3/11` (27.3%, vs baseline 18.2%)
  - Stage 1 (`STOP`, win0 `out=1660`/`think=11924` `n=25`, win1 `out=604`/`think=5358` `n=10`): `s1_raw=35`, `after_ov=25`, `s2_pool=25`, menangkap 9/11 momen GT.
  - `[140.0-175.0]` `final`, `[476.0-511.0]` `after_flag_filter`, `[1139.0-1174.0]` `after_flag_filter`, `[1420.0-1455.0]` `stage2_pool`, `[1645.0-1680.0]` `after_flag_filter`, `[1735.0-1770.0]` `final`, `[1938.0-1973.0]` `final`, `[2058.0-2093.0]` `missed_in_s1`, `[2150.0-2185.0]` `after_flag_filter`, `[2275.0-2310.0]` `missed_in_s1`, `[2680.0-2715.0]` `stage2_pool`.
- **pod-komedi** (`dur=3740s`, `num_clips=10`, `wins=3`, `coverage=99.99%`, `windows_failed=0`): N=`4/12` (33.3%, vs baseline 25.0%)
  - Stage 1 (`STOP`, win0 `out=1283`/`think=4003` `n=19`, win1 `out=1316`/`think=4900` `n=19`, win2 `out=257`/`think=2927` `n=4`): `s1_raw=42`, `after_ov=39`, `s2_pool=40`, menangkap 8/12 momen GT.
  - `[561.0-596.0]` `stage2_pool`, `[892.0-950.0]` `final`, `[1000.0-1035.0]` `final`, `[1070.0-1105.0]` `missed_in_s1`, `[1682.0-1717.0]` `final`, `[1994.0-2029.0]` `missed_in_s1`, `[2043.0-2078.0]` `missed_in_s1`, `[2089.0-2124.0]` `final`, `[2510.0-2545.0]` `stage2_pool`, `[2576.0-2611.0]` `stage2_pool`, `[3495.0-3530.0]` `missed_in_s1`, `[3565.0-3600.0]` `after_drop_overlaps`.
- **game-windah-1** (`dur=2231s`, `num_clips=8`, `wins=1`, `coverage=99.83%`, `windows_failed=0`): N=`5/8` (62.5%, vs baseline 62.5%)
  - Stage 1 (`STOP`, `out=1774`, `think=7803`): `s1_raw=26`, `after_ov=26`, `s2_pool=27`, menangkap **8/8 (100%)** momen GT.
  - `[429.0-464.0]` `stage2_pool`, `[708.0-743.0]` `stage2_pool`, `[777.0-812.0]` `stage2_pool`, `[866.0-901.0]` `final`, `[1246.0-1281.0]` `final`, `[1340.0-1375.0]` `final`, `[1417.0-1456.0]` `final`, `[1884.0-1919.0]` `final`.

## Per-Video Breakdown (`eval/recall_long.json`)

### Mode Local Final (`eval/runs/final_local_long`)
- **game-windah-long** (`dur=8843s`, `num_clips=10`, `coverage=100.0%`, `audio=none`, `candidates=431`): N=`2/14` (14.3%), 2N=`2/14` (14.3%, vs baseline 21.4%), `candidates:12, chosen:2` (`[2231-2266]` & `[8302-8337]` chosen; seluruh 14 momen masuk `candidates`).

### Mode Gemini Final (`eval/runs/step3c_gemini_long`, `--pin-model`, `gemini-3.6-flash`)
- **game-windah-long** (`dur=8843s`, `num_clips=10`, `wins=2`, `coverage=100.0%`, `windows_failed=0`, `4` pipeline calls): N=`0/14` (0.0%), `missed_in_s1:5 / after_drop_overlaps:5 / stage2_pool:4`.
  - Stage 1 (`STOP`, win0 `out=2668`/`think=6977` `n=43`, win1 `out=2278`/`think=6786` `n=33`): `s1_raw=76`, `after_ov=70`, `s2_pool=40` (`pool_limit=40` membuang 30 kandidat terbawah termasuk 5 momen GT dari `after_drop_overlaps`), menangkap **9/14 (64.3%)** momen GT vs baseline **2/14 (14.3%)**.
  - **Verifikasi langsung isi 10 klip final:** meski recall otomatis pada 14 momen sampel di `eval/recall_long.json` tercatat `0/14`, pemeriksaan 10 klip hasil Stage 2 menunjukkan seluruh 10 klip tersebut cocok dengan momen komentar nyata dari daftar ~90 timestamp user (`1:03:25` pengganggu #3 Adi `[h=100%]`, `42:07` Fadil `[h=49%]`, `43:34` Fadil berulah, `31:37` 5 bocil pengganggu, `1:52:12` buat Fadil, `53:27` toxicc, `21:24` ini lagi `[h=42%]`, `25:43` diganggu bocil, `32:49` alasan, dan `2:22:12` TAMATT).

## Riwayat Commit (`fix/recall`) & Temuan Negatif

- `3f81b24` `recall(step 0a): add per-stage trace to highlights and local scorer`
- `13e2fc9` `recall(step 0b): add eval_clips recall subcommand and harness`
- `459f982` `recall(step 0c): record v3.1.2 baseline for local and gemini`
- `718af76` `recall(step 1): expose full clip endings to Stage 2 and widen pool`
- `288cb38` `recall(step 2): turn standalone and story_complete flags into mild penalties`
- `2bd5ef0` `recall(step 3b): add pacing, 429 retry, Stage 1 disk cache, and failed-window reporting`
- `55dd17a` `recall(step 5): relax local diversity, fix gap penalty, audio policy, and elongation matching`
- `8e946e3` `recall(step 4): preserve peak segment across boundary refinement and polish`
- `86619f4` `recall(step 6): lock Whisper chunk language and adapt default model by duration and device`
- `e130bb9` `recall(step 3c): widen Stage 1 windows to 40k-100k, slim output, raise token cap, and tune Gemini 3 thinking`
- `39eac3e` `recall(eval): record final baseline vs fix/recall acceptance report`

**Eksperimen negatif yang sengaja tidak dipertahankan / di-revert:**
1. **Prompt Step 3 (`eval/runs/step3_gemini`, di-revert):** instruksi *"Return fewer... or an empty list"* membuat `gemini-3.6-flash` memangkas output `s1_raw` sebesar -26% (`65 -> 48`) dan sentinel turun `8/23 -> 7/23`.
2. **Window 64k tanpa batas bawah (`eval/runs/step3c_gemini`, diganti 40k):** `s1_raw` anjlok -52% (`65 -> 31`) dan `missed_in_s1` naik ke `13/23` (`7/23`).
3. **`max_output_tokens = 8192` + thinking tokens (`eval/runs/step3c_gemini_40k`):** pada `gemini-3.6-flash`, thinking tokens ikut masuk `8192` (`7862-7865` tokens), memotong JSON setelah 4 klip (`MAX_TOKENS`, `2/23`). Diperbaiki ke `16384`.
4. **`thinking_level = "LOW"` (`eval/runs/step3c_gemini_40k_v2`):** mematikan penalaran (`thoughts_tokens = None`), mendorong `stage2_pool` kematian di `pod-komedi` menjadi `5/12` (`6/23`). Diganti `"MEDIUM"`.
5. **Step 7 menunda `_drop_overlaps` ke Stage 2 (`eval/runs/step7_overlap_gemini`, di-revert):** menaikkan `pod-ferry` (`3/11 -> 4/11`, seluruh 4 kematian overlap pindah ke `stage2_pool`) namun menurunkan `pod-komedi` (`4/12 -> 3/12`), seri **`7/23 == 7/23`**. Di-revert karena gagal menembus syarat `>= +1` momen Step 7.

## Checklist Penerimaan & Item Manual Tersisa

1. Laporan perbandingan baseline vs final lengkap: **Selesai** (dokumen ini + [v3.1.2.md](v3.1.2.md)).
2. `windows_failed = 0` pada `recall.json` & `recall_long.json`: **Selesai** (`0` gagal di semua suite Final Local & Gemini).
3. `would_post` pada `grades.csv`: **Menunggu uji manual user** dengan merender klip di UI Luna.
4. Uji live Whisper video tanpa caption native (Langkah 6): **Baru teruji lewat unit test** (seluruh 5 video eval punya caption YouTube native dan `faster_whisper` tidak terpasang di venv lokal ini).
5. Celah opsional berikutnya berdasarkan trace final (untuk diskusi lanjutan bila diinginkan): `pool_limit = 40` di VOD panjang (`5/14` gugur di `after_drop_overlaps`) dan kualitas seleksi Stage 2 (`stage2_pool`: `11/41` di `recall.json`, `4/14` di `recall_long.json`).
