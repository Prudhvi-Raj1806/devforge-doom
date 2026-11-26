# Can It Play DOOM?

**Yugaantar DevForge · Track 1 · Technical brief**

**Cheat during training, play fair at test.** We use engine state to teach exploration, then export a neural policy that plays from the official observations and its own recurrent state.

## Architecture

**Read the room.** Two circular 1-D convolutions encode 64 distance and hit-type rays. Circular padding makes ray 63 adjacent to ray 0, so an opening across the seam looks contiguous to the filter. A DeepSets encoder applies the same small network to each visible entity's distance, bearing, relative velocity and type. Masked max and mean pooling combine up to 32 slots into a fixed vector that is independent of their order.

**Remember and act.** The ray and entity embeddings, scaled vitals and previous action feed a 256-unit GRU. Memory resets at the start of each episode and can carry cues about objects after they leave view. The actor scores 20 fixed button combinations. An edge-trigger mask requires a release between USE presses or NEXT WEAPON presses. The selected `r11_1m` policy samples at temperature 0.8. Every action holds its buttons for four engine tics.

**Add vision without an initial policy change.** An optional CNN consumes half-resolution RGB and learns cues like exit signs and switches. We warm-start it by copying the sensor-only fusion weights and setting the new input columns to zero. The initial logits matched on 50 checked frames. An asymmetric critic reads the GRU state plus time remaining, coverage and engine-derived health and key flags. The exported actor omits the critic. The submission uses the sensor-only path.

## Training and exploration

**Give credit before the exit.** The reward gives +1 per newly visited sector and +0.02 per new 64-unit cell. It also rewards keys, doors, locks, kills and exits, and penalizes damage, death and elapsed decisions. Sector novelty tracks the scorer's exploration objective and gives feedback long before a successful exit. A sector earns novelty once per episode. On teacher-free resets we attempt to teleport half the time, including on the 24 real Freedoom2 training levels, so the learner can practice beyond opening rooms.

**Control difficulty and learn from play.** Our procedural UDMF generator produces 600 training maps in four tiers, progressing from rooms and doorways to combat, keys and multiple locks. It builds both walk-over and switch exits. Full-density early runs died frequently and explored little. We set the monster spawn density multiplier to 0.35 and sample the real and generated groups separately, with 40% real on fresh map draws. Our PPO implementation starts from randomly initialized weights and learns from its own rollouts using generalized advantage estimation and clipped updates. Updates use 32-step sequences with saved starting GRU state. The selected policy continues that PPO training lineage.

## What we tried and dropped

**Fog-of-war DAgger.** A scripted teacher used exact pose and a walkability grid, pursuing observed goals or exploration frontiers. It labeled student-visited states while the student executed its own moves. The tested imitation runs transferred worse to the real suite than the PPO alternatives. A bug let some teacher USE labels through when the student mask forbade them, producing very large imitation losses. We fixed the mask check and dropped the teacher from the main run. The earlier comparisons leave the value of imitation open.

**Faster wrapper.** The training-only `fastenv` passed 12 parity checks and was only 1.07–1.17× faster. Engine stepping and state fetch dominated, so we kept the official wrapper.

## Evaluation and results

The held-out real suite contains eight Freedoom2 maps, four ViZDoom scenarios and `two_rooms`. Generated tests use separate map seeds. The density-0.35 suite covers five maps per tier over two play seeds, with a separate full-density suite available. Benchmarks use normal starts. We compare random, forward-biased random and v0, our earlier NumPy RNN. Promotion requires beating the incumbent on matched maps, WAD hashes, seeds and tick caps, with v0 as the submission floor. We inspect exits, keys, locks, coverage and deaths alongside the score and check the candidate with the validator.

**Current submission.** `r11_1m` is `r9_b` plus 1M PPO steps at learning rate 0.0001. It scores **≈470–490 per pass on held-out real maps**. Each pass covers all 13 maps. The table reports mean ± population SD across seeds.

| Policy | Play seeds | Proxy points / pass | Exits / pass |
| --- | --- | ---: | ---: |
| Random | 0–2, local | −16.8 ± 11.9 | 0.0 |
| v0 | 0–2, local | 58.4 ± 21.0 | 0.0 |
| r4 | 0–1, local | 198.4 ± 47.6 | 0.5 |
| r9_b | 0–2, local | 451.0 ± 37.4 | 2.0 |
| r11_1m | 3000–3009, GHA | **492.5 ± 61.4** | **1.9** |
| r11_1m | 4000–4009, GHA | **468.1 ± 78.9** | **1.8** |

**Polish.** On matched GitHub Actions seeds 3000–3009, `r9_b` scored 419.4 ± 61.6. The paired gain from polish was **+73 points** (95% bootstrap CI **[+14, +134]**).

**Memory ablation.** On five fresh paired GitHub Actions seeds (2000–2004), wiping `r9_b`'s GRU state every decision reduced the score from 496 ± 54 to 406 ± 19. The paired change was **−90 points** (95% bootstrap CI **[−145, −39]**). On the generated suite over six seeds, the intact policy averaged 5.3 keys per pass vs 4.3 with memory wiped.

Figures accompanying this brief: [progression](figures/progression.png), [paired differences](figures/paired_differences.png), [experiment timeline](figures/experiment_timeline.png).

## Limitations and next steps

The official weights and maps are hidden. These scores describe a local proxy. At roughly two exits per 13-map pass and zero keys or locks on the two real-suite batches, traversal is more reliable than finishing key-to-lock routes. Next, test training-only subgoal targets and harder generated curricula on fresh paired seeds. `r11_1m` passed the local validator and exited `two_rooms` (1.6 ms p50, 10.8 ms p99).
