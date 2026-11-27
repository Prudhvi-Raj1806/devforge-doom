# Can It Play DOOM?

**Yugaantar DevForge · Track 1 · Technical brief**

**Cheat during training, play fair at test.** We use engine state to teach exploration, then export a neural policy that plays from the official observations and its own recurrent state.

## Architecture

**Read the room.** Two circular 1-D convolutions encode 64 distance and hit-type rays. Circular padding makes ray 63 adjacent to ray 0, so an opening across the seam looks contiguous to the filter. A DeepSets encoder applies the same small network to each visible entity's distance, bearing, relative velocity and type. Masked max and mean pooling combine up to 32 slots into a fixed vector that is independent of their order.

**Remember and act.** The ray, entity and RGB embeddings, scaled vitals and previous action feed a 256-unit GRU. Memory resets at the start of each episode and can carry cues about objects after they leave view. The actor scores 20 fixed button combinations. An edge-trigger mask requires a release between USE presses or NEXT WEAPON presses. The submitted `f_cs_rgb` policy samples at temperature 0.8. Every action holds its buttons for four engine tics.

**Learn visual cues.** A small CNN reads the 60×80 RGB screen, which exposes exit switches and keycard colours. We warm-started from sensor-only PPO by zeroing the new fusion input columns. The RGB branch (r4 → r7_rgb → r8_rgb, r8_a lineage) continued for about 10 hours on the doom2 GitHub Codespace with mixed maps, learning rate 3e-4 and entropy 0.005→0.002. We harvested it at 05:20 IST after roughly 8M additional steps. The asymmetric critic uses extra engine state during training.

## Training and exploration

**Give credit before the exit.** The reward gives +1 per newly visited sector and +0.02 per new 64-unit cell. It also rewards keys, doors, locks, kills and exits, and penalizes damage, death and elapsed decisions. Sector novelty tracks the scorer's exploration objective and gives feedback long before a successful exit. A sector earns novelty once per episode. On teacher-free resets we attempt to teleport half the time, including on the 24 real Freedoom2 training levels, so the learner can practice beyond opening rooms.

**Control difficulty and learn from play.** Our procedural UDMF generator produces 600 training maps in four tiers, progressing from rooms and doorways to combat, keys and multiple locks. It builds both walk-over and switch exits. Full-density early runs died frequently and explored little. We set the monster spawn density multiplier to 0.35 and sample the real and generated groups separately, with 40% real on fresh map draws. Our PPO implementation starts from randomly initialized weights and learns from its own rollouts using generalized advantage estimation and clipped updates. Updates use 32-step sequences with saved starting GRU state. The selected policy continues that PPO training lineage.

## What we tried and dropped

**Fog-of-war DAgger.** A scripted teacher used exact pose and a walkability grid, pursuing observed goals or exploration frontiers. It labeled student-visited states while the student executed its own moves. The tested imitation runs transferred worse to the real suite than the PPO alternatives. A bug let some teacher USE labels through when the student mask forbade them, producing very large imitation losses. We fixed the mask check and dropped the teacher from the main run. The earlier comparisons leave the value of imitation open.

**Faster wrapper.** The training-only `fastenv` passed 12 parity checks and was only 1.07–1.17× faster. Engine stepping and state fetch dominated, so we kept the official wrapper.

## Evaluation and results

A real pass covers 13 held-out maps (eight Freedoom2, four ViZDoom scenarios and `two_rooms`). Generated tests use separate map seeds. The weighted proxy adds real ×1 and generated tiers 1–4 ×0.5, ×1, ×1.5 and ×2. We matched maps, WAD hashes, seeds and tick caps across candidates.

**Final submission at 05:56 IST.** `f_cs_rgb` ranked 1st of 228 on a fresh 5-seed AWS screen (1924 weighted points vs. 1491 for rank-61 `r11_1m`). The screen took 7.5 minutes across 34 instances. Two independent GitHub Actions panels confirmed the gain.

| Fresh panel | Weighted result vs. `r11_1m` | Real result vs. `r11_1m` |
| --- | ---: | ---: |
| GHA 6100–6109 | +494.6 [+353, +635] | +77.7 [+20, +142] |
| GHA 8000–8009 | +376.8 [+220, +573] | −39.2 [−105, +30] |
| AWS 9000+, 9 real and 6 per tier | 1647 vs. 1274 | 490 vs. 474 |

Brackets give paired 95% confidence intervals. The advantage came chiefly from generated tiers. The screen's runner-up, `aws_154173_0`, lost 74.7 and 122 real points on the fresh panels, with both intervals below zero. The fallback `r11_1m` averaged ≈470–490 real points per pass on earlier panels.

**Polish.** On matched GitHub Actions seeds 3000–3009, `r9_b` scored 419.4 ± 61.6. The paired gain from polish was **+73 points** (95% bootstrap CI **[+14, +134]**).

**Memory ablation.** On five fresh paired GitHub Actions seeds (2000–2004), wiping `r9_b`'s GRU state every decision reduced the score from 496 ± 54 to 406 ± 19. The paired change was **−90 points** (95% bootstrap CI **[−145, −39]**). On the generated suite over six seeds, the intact policy averaged 5.3 keys per pass vs 4.3 with memory wiped.

The [progression](figures/progression.png), [paired differences](figures/paired_differences.png) and [timeline](figures/experiment_timeline.png) charts show earlier runs. The final model is `f_cs_rgb`.

## Limitations and next steps

Official maps and weights are hidden. The fallback averaged about two exits and zero keys or unlocks per real pass on its two historical panels. Next, measure pickup-to-unlock and unlock-to-exit conversion. Final Docker latency (ms per decision, p50/p99) · 6.6 ms p50 / 14.3 ms p99 in the official Docker sandbox (1 CPU pinned; init 17.2 s, first act 722 ms, peak RAM 1.1 GB; exit reached on two_rooms).
