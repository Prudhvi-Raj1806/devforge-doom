# Can It Play DOOM?

**Yugaantar DevForge · Track 1 · Technical brief**

**Cheat during training, play fair at test.** We use engine state to teach exploration, then export a neural policy that plays from the official observations and its own recurrent state.

## Architecture

**Read the room.** Two circular 1-D convolutions encode 64 distance and hit-type rays. Circular padding makes ray 63 adjacent to ray 0, so an opening across the seam looks contiguous to the filter. A DeepSets encoder applies the same small network to each visible entity's distance, bearing, relative velocity and type. Masked max and mean pooling combine up to 32 slots into a fixed vector that is independent of their order.

**Remember and act.** The ray and entity embeddings, scaled vitals and previous action feed a 256-unit GRU. Memory resets at the start of each episode and can carry cues about objects after they leave view. The actor scores 20 fixed button combinations. An edge-trigger mask requires a release between USE presses or NEXT WEAPON presses. The selected r9 policy samples at temperature 0.8. Every action holds its buttons for four engine tics.

**Add vision without an initial policy change.** An optional CNN consumes half-resolution RGB and learns cues like exit signs and switches. We warm-start it by copying the sensor-only fusion weights and setting the new input columns to zero. The initial logits matched on 50 checked frames. An asymmetric critic reads the GRU state plus time remaining, coverage and engine-derived health and key flags. The exported actor omits the critic. The selected r9 checkpoint uses the sensor-only path.

## Training and exploration

**Give credit before the exit.** The reward gives +1 per newly visited sector and +0.02 per new 64-unit cell. It also rewards keys, doors, locks, kills and exits, and penalizes damage, death and elapsed decisions. Sector novelty tracks the scorer's exploration objective and gives feedback long before a successful exit. A sector earns novelty once per episode. On teacher-free resets we attempt to teleport half the time, including on the 24 real Freedoom2 training levels, so the learner can practice beyond opening rooms.

**Control difficulty and learn from play.** Our procedural UDMF generator produces 600 training maps in four tiers, progressing from rooms and doorways to combat, keys and multiple locks. It builds both walk-over and switch exits. Full-density early runs died frequently and explored little. We set the monster spawn density multiplier to 0.35 and sample the real and generated groups separately, with 40% real on fresh map draws. Our PPO implementation starts from randomly initialized weights and learns from its own rollouts using generalized advantage estimation and clipped updates. Updates use 32-step sequences with saved starting GRU state. The selected policy continues that PPO training lineage.

## What we tried and dropped

**Fog-of-war DAgger.** A scripted teacher used exact pose and a walkability grid, pursuing observed goals or exploration frontiers. It labeled student-visited states while the student executed its own moves. The tested imitation runs transferred worse to the real suite than the PPO alternatives. A bug let some teacher USE labels through when the student mask forbade them, producing very large imitation losses. We fixed the mask check and dropped the teacher from the main run. The earlier comparisons leave the value of imitation open.

**Faster wrapper.** The training-only `fastenv` passed 12 parity checks and was only 1.07–1.17× faster. Engine stepping and state fetch dominated, so we kept the official wrapper.

## Evaluation and results

The held-out real suite contains eight Freedoom2 maps, four ViZDoom scenarios and `two_rooms`. Generated tests use separate map seeds. The density-0.35 suite covers five maps per tier over two play seeds, with a separate full-density suite available. Benchmarks use normal starts. We compare random, forward-biased random and v0, our earlier NumPy RNN. Promotion requires beating the incumbent on matched maps, WAD hashes, seeds and tick caps, with v0 as the submission floor. We inspect exits, keys, locks, coverage and deaths alongside the score and check the candidate with the validator.

**Local proxy scorer, held-out maps, mean over three seeds.** Each pass covers all 13 maps in the real suite.

| Policy | Points / pass | Exits / pass | Sectors / pass |
| --- | ---: | ---: | ---: |
| Random | -16.8 | 0.0 | 57 |
| v0 | 58.4 | 0.0 | 72 |
| Selected r9 (T=0.8) | **451.0 ± 37** | **2.0** | **155** |
| r9, GRU reset each decision (memory ablation) | 435.8 ± 102 | 1.67 | 156 |

**Memory ablation.** On 5 fresh paired seeds (2000–2004, never used in development, run on GitHub Actions), wiping the GRU state every decision drops the real-suite score from 496 ± 54 to 406 ± 19: a paired difference of −90 points, 95% bootstrap CI [−145, −39]. On the generated suite (6 seeds) the full agent also leads, 722 ± 199 vs 608 ± 192, with more keys (5.3 vs 4.3). The learned memory measurably matters.

The ± figure is the population standard deviation across seeds. The selected r9 also scored about 641 points per seed on the lighter generated suite and passed the local validator. The earlier logit-averaging ensemble reached 445.0 on the real suite. Ensembles of the newer checkpoints fell below the selected single policy. The newer RGB single scored 464.6 with a standard deviation of 141. We kept r9 as the current local selection.

## Limitations and next steps

Hidden scoring weights make the proxy an approximation, and three real-suite seeds leave substantial uncertainty. Two exits per pass still indicate limited progression across the suite. Generated benchmark episodes allow 525 decisions, half the teacher test budget, so those exit rates measure different conditions. The early RGB advantage at matched steps did not persist across later checkpoints. Next, reset the GRU every decision on the same seeds to isolate the value of recurrent state at inference. Compare RGB over more seeds, then use longer-horizon diagnostics to see where the policy loses the route from a key to its lock.
