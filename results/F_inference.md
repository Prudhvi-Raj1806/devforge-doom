# Inference-time benchmark

**`F_r9_r6_r8` won the real-map benchmark at temperature 0.8.** It scored 445.02 ± 20.11 per 13-map pass and averaged two exits. The gain over the best single policy was 102.95 points, with a paired standard deviation of 69.25 points. The highest generated-map total was 1,251.00 from `F_r9_r8`.

**Recommendation.** Use `F_r9_t080` while the 5 ms wall-clock p99 limit is binding. It led the single-policy sweep on both map suites and measured 1.906 ms p99. The three-member ensemble is the higher-scoring real-map option if deployment timing confirms sufficient headroom.

| Candidate | Real score / pass (mean ± SD) | Real exits | Real sectors | Real deaths | Gen total | Gen exits / keys | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F_r9_t025` | 251.18 ± 18.29 | 1.00 | 118.00 | 8.67 | 891.85 | 1 / 11 | 1.628 |
| `F_r9_t050` | 333.75 ± 56.74 | 1.00 | 143.33 | 9.00 | 1039.70 | 1 / 5 | 2.881 |
| `F_r9_t080` | 342.07 ± 89.33 | 1.33 | 143.33 | 10.00 | 1106.10 | 2 / 8 | 1.906 |
| `F_r9_t100` | 317.47 ± 50.13 | 1.33 | 133.33 | 9.67 | 853.95 | 1 / 10 | 2.705 |
| `F_r9_r6` | 265.60 ± 100.89 | 1.00 | 130.00 | 9.00 | 1213.90 | 3 / 11 | 4.999 |
| **`F_r9_r6_r8`** | **445.02 ± 20.11** | **2.00** | 136.67 | 9.00 | 1012.15 | 2 / 8 | 5.120 |
| `F_r9_r8` | 364.48 ± 58.01 | 1.33 | 140.00 | 9.00 | **1251.00** | 3 / 5 | 5.703 |

Real metrics are means of the three seed totals. Each seed covers the same 13 maps. Gen metrics sum 40 episodes across `bench_d35/t1..t4` (five maps and two seeds per tier). Scores and counts come from the benchmark JSON `episodes` fields. Each scoring run used three workers at `nice -n 5`. The highest mean real score selected temperature 0.8 for every ensemble.

## Variation across seeds

The comparisons below had a mean real-score gap within one sample standard deviation of the three paired seed differences.

- `F_r9_t080` vs each of the other single policies. Its lead over the legacy 0.5 setting was 8.32 ± 95.11 points.
- `F_r9_t050` vs `F_r9_t100`.
- `F_r9_r6` vs each of the four single policies.
- `F_r9_r8` vs the 0.5, 0.8 and 1.0 single policies.

The three-member ensemble scored highest on each real seed (425.65, 465.80, 443.60), and each of its six pairwise gaps exceeded one paired standard deviation. Three seeds give a limited estimate of variability. The generated totals measure a separate map suite with two seeds and show a score tradeoff.

## Latency and raw outputs

The table reports wall-clock p99 for 2,000 single-thread CPU calls to `act()` after 100 warm-up calls, cycling through observations from Freedoom MAP03 on the Apple M4. The timing process used `nice -n 5` after the scoring workers finished and while both training jobs were live. The three-member ensemble measured **1.000 ms p50 and 5.120 ms p99** in that comparison. Its repeat reached **1.694 / 4.400 ms** p50/p99, its live MAP03 rollout reached **2.136 / 9.656 ms**, and an earlier preflight reached **2.524 / 22.319 ms**. Thread CPU p99 was below 5 ms in each of those samples. Wall-clock p99 exceeded the target in three of the four runs. [Raw latency measurements](/Users/sanskarkharya/Yugaantar/doom/results/F_latency.json)

Each candidate has one real episode file, `<candidate>.json`, and four generated episode files, `<candidate>_gen_t1.json` through `<candidate>_gen_t4.json`. [Raw benchmark files](/Users/sanskarkharya/Yugaantar/doom/results)
