# Can It Play DOOM? A judge Q&A guide for Sanskar

Yugaantar DevForge, Track 1 · Submission freezes at 09:00 IST on Friday, 27 November 2026.

## 1. The 30-second version

Our DOOM player learns by playing real Freedoom2 levels and custom maps. It reads official distance rays, visible objects and player stats. A small neural network remembers earlier decisions and picks a button combo. Engine data rewards progress during training. At test the player uses its observations and learned memory. Our local best, r4, scored 198.4 proxy points per 13-map pass. It explored more than v0, with one exit in 26 runs and zero keys or locks.

## 2. From maps to submission

```text
Generated maps ----+
                   +--> PPO --> checkpoint --> held-out benchmark
Real maps + warps -+                                |
                                             beats current best?
                                               yes --> promote --> submit
                                               no  --> keep best
```

1. **Build the map mix.** Generate 600 maps across four tiers. Keep separate seeds for held-out generated maps. PPO uses 24 real levels, MAP06, 08, 09, 11–14 and 16–32.
2. **Train with PPO.** Workers play both map groups. Where a teacher is absent, each reset has a 50% chance to attempt a random-start teleport. The learner updates the network and saves checkpoint weights.
3. **Benchmark checkpoints.** `training/eval_ckpt.sh` exports a candidate, runs two seeds on 13 held-out real-suite maps and one seed on five density-0.35 maps per tier, and saves JSON. The real suite is eight different Freedoom2 levels (01/02/03/04/05/07/10/15), four ViZDoom scenarios and `two_rooms`. A separate full-density suite uses seeds 101–105.
4. **Promote on evidence.** Match maps, seeds and tick caps. Compare individual events as well as totals.
5. **Submit the winner.** The evaluator reads the final default-branch commit. r4 is local. v0 is still in `submission/`.

## 3. What each part does and why

**Maps and starts** (`training/gen/layout.py`, `training/ppo.py`). The UDMF generator varies rooms, corridors, heights, textures and lighting. Its tiers add combat cover, longer routes, one key, then two or three locks and ambushes. Exits use walk-over triggers or USE switches. A 32-unit walkability grid guides the teacher. Each proposed monster spawns with probability 0.35 in the lighter corpus. Real levels add more varied geometry and fights. New map draws default to 40% real. The current environment is reused with 75% probability. A warp attempt checks sector interiors, at least 56 units of headroom and 16 units of clearance from blocking lines, then checks where the engine landed. This exposes the learner to more than opening rooms.

**Rays** (`training/model.py`). Each of 64 directions has eight inputs: distance, one minus distance and six hit-type indicators. The two circular 1-D convolutions use 8→32→32 channels, kernel 5, stride 2 and padding 2 each. Direction counts go 64→32→16. Average pooling by 2 leaves 32×8 values. A linear layer maps 256 to 128. Circular padding lets the filter see rays 63 and 0 as neighbors. Shared filters learn openings at different angles.

**Entities and vitals** (`training/model.py`). Each of up to 32 visible entities has five features (distance, sine and cosine of bearing, and two relative velocities) plus a 12-way type indicator. DeepSets applies the same 17→32→32 network to each. Masked maximum and mean pooling make 64 values, independent of slot order. Pooling handles variable counts. The 17 vitals use divisors of 100 for health and armor, 8 for weapon slot, 50 for five ammo values, 1 for six key flags and 20 for each velocity.

**Memory and actions** (`training/model.py`, `candidates/r4_1p4m/agent.py`). The ray, entity and vital vectors plus a 20-way previous-action indicator give 229 inputs. A linear layer with ReLU produces 256 values for a 256-unit GRU. Memory resets each episode and can carry cues beyond the current view. The actor maps the GRU to 20 action logits for fixed combinations of nine buttons. The 512 raw combinations shrink to useful moves like turning while firing. The mask blocks consecutive USE presses and consecutive NEXT WEAPON presses. Both need a release before pressing again. At test, r4 samples from softmax at temperature 0.5 to reduce repetitive loops. Training samples at temperature 1. v0 uses a simpler NumPy RNN, hand-built ray and nearest-entity features, and 13 combos.

**Reward and critic** (`training/ppo.py`, `training/scoring.py`, `training/model.py`). Training gives +1 per new sector, +0.02 per new 64-unit grid cell, +3 per key, +1 per ordinary door, +3 per lock, +15 per exit and +1 per kill. It takes away 0.02 per HP of damage, 5 per death and 0.001 per decision. Lock events are subtracted from ordinary doors before weighting. These signals give the learner feedback before it finds an exit. The asymmetric critic adds ten inputs to the 256 memory values: time left as a fraction, health divided by 100, six key flags, fraction of sectors visited and visited cells divided by 256. Its layers are 266→128→1. More context helps it estimate future reward. The actor uses the shared GRU output.

**PPO** (`training/ppo.py`). Each worker collects up to 512 decisions with the student. Generalized advantage estimation uses gamma 0.995 and lambda 0.95 to estimate how much better an action turned out than expected. It uses the critic at a rollout boundary and ends the return at death, exit or timeout. Training uses 32-step chunks of experience with saved initial memory and resets inside a chunk. It runs three shuffled passes in batches of up to 12 chunks. Adam uses learning rate 0.0003. PPO clips the probability ratio in its objective to 0.8–1.2, caps gradient norm at 0.5, and weights squared value error by 0.5. The entropy bonus keeps options open. The default is 0.01. r6 decays linearly from 0.006 to 0.002. Collection overlaps the learner update with one update of lag. The ratio uses the probabilities that actually generated the actions.

**Teacher** (`training/teacher.py`, `training/ppo.py`). The script uses position, heading and the generator's grid. It marks visible cells with rays, then searches them for routes to known goals or a frontier. It aims, times USE and backs out when stuck. Fog of war keeps its demonstrations closer to what the student can infer. The DAgger-style experiment labels student-visited states using the closest action combo by button mismatch count. The student acts. Training adds cross-entropy on labeled steps with an optional linear weight decay. The main run now uses zero teacher weight.

**RGB branch** (`training/model.py`, `training/ppo.py`). r7 adds color pixels to look for cues like exit signs or switches. The 120×160 image is halved to 60×80 and divided by 255. The convolutions are 3→8 (kernel 5, stride 4, padding 2) and 8→16 (kernel 3, stride 2, padding 1). Pooling to 3×4 gives 192 values, projected to 32. The old 229 input columns are copied and the 32 new columns start at zero. This preserves initial action scores while letting the learner discover pixel cues.

**Measurement and replay** (`training/benchmark.py`, `training/scoring.py`, `training/record.py`, `training/status_clips.sh`). The benchmark validates moves, times inference and matches map hashes before comparison. The tracker checks sector outlines and counts a door once after a 40-unit ceiling rise. The proxy awards 100 for an exit plus health and time bonuses, 15 per key, 5 per door, another 15 per lock, 2 per sector and 3 per kill. It subtracts 0.05 per HP and 20 for a death before halfway or 5 later. The official weights are hidden. Replays show first-person view, a spectator trail and stats. Five-minute status clips rotate maps and cap footage at 240 decisions, half size.

## 4. What the experiments showed

- **r1 and density.** With roughly 96% original generated maps, r1 was stopped around 222k per STATUS. Deaths ran near one per episode and coverage was about two sectors. The teacher exited 24/60 original maps. Tier 4 had 50–68 monsters and 100% teacher deaths. At density 0.35, teacher exit rates were 93%, 87%, 80% and 0% for tiers 1–4. Deaths were at most 7% in tiers 1–3. STATUS attributes the remaining tier-4 failure to route length against 1,050 decisions.
- **r2 vs r3.** At 650k, r2 with a starting imitation weight of 1.0 scored 87.1 per real-suite pass and visited about 61 sectors. Pure PPO r3 at 410k scored 143.7 and visited 100. r2 died less often (5 vs 9). Worker counts and training budgets also differed.
- **r4 vs r5.** Both started from r3_410k. Pure PPO r4 at 1.4M scored 198.4, with 107 sectors and 7.5 doors per pass. v0 averaged 58.4 over three seeds, or 61.8 on the same two seeds as r4. On the lighter generated suite, r4 scored 85.2 total vs v0's 52.9. Tier 4 alone favored v0, 50.7 vs r4's −39.6. r5's 0.3→0 imitation run scored −8.1 at 640k, with 42 sectors and one door per pass.
- **Speed and next branches.** STATUS reports 12/12 parity checks for fastenv but only 1.07–1.17× speedup against a 2× target. Engine stepping and state fetch dominated. We kept the official wrapper. Nine-worker r6 continues pure PPO from r4 latest. Three-worker r7 adds RGB. STATUS reports zero maximum logit difference across 50 warm-start frames. Logs show both training, with no saved held-out results yet.

## 5. Tonight's decision

Compare r6 and r7 at equal added steps. Check exits first, then full results against r4. Promote only if a checkpoint beats the current best on matched held-out maps. Sanskar calls the push after it clears v0. If neither branch beats r4, r4 remains the local choice. Stop risky changes after 08:00 IST and target the final push by 08:30 IST.

## 6. Fair play

Training rules allow custom maps, warps, privileged rewards, extra critic inputs and scripts. Local scoring and replay use ground truth outside the agent. The evaluator runs unseen maps in a separate, unmodified engine. The candidate loads local weights and selects actions through trained parameters and an allowed release mask. Memory resets each map. Each action holds nine binary buttons for four tics. r4 averaged 0.733 ms per decision locally on CPU. The official compute allowance is 40 ms times the map's decision cap.

## 7. Fifteen likely judge questions

1. **What's learned?** The neural network turns observations and memory into action scores. The combo list and release mask are fixed.
2. **Why real and generated levels?** Real maps supply varied gameplay. Generated maps let us control difficulty and expose specific mechanics.
3. **Why teleport?** Starts near later rooms yield practice a weak agent would otherwise rarely get. Benchmarks use normal starts.
4. **Why circular convolution?** The ray directions form a ring. Circular padding preserves the seam between 63 and 0.
5. **Why DeepSets?** Visible entities vary in number and order. A shared network and masked pooling handle both.
6. **What does the GRU remember?** It can preserve cues after they leave view. We have no evidence that it stores a reliable route back to a lock.
7. **Why 20 actions?** Useful moves can combine buttons without searching all 512 combinations. The mask also gives edge-triggered buttons time to release.
8. **Why sample?** Picking the highest score every time can repeat the same mistake. Temperature 0.5 still favors high-scoring actions.
9. **What does PPO clip?** It limits the improvement credited to large probability-ratio changes in the objective. It does not impose a hard bound on the resulting policy change.
10. **Is the critic cheating?** The rules allow privileged information for training. The deployed candidate is built with the critic disabled.
11. **Why shape reward?** An exit-only reward gives little guidance when the agent rarely finishes. Sectors and doors give earlier feedback toward progress.
12. **Why drop the teacher?** Both tested imitation runs transferred worse to the real suite than their pure PPO comparisons. r2 survived more often but explored less.
13. **Why does RGB start with zero weights?** The new input columns start at zero so the old features determine the initial output. The new CNN itself can learn as those columns gain weight.
14. **Did you solve progression?** r4 reached one `my_way_home` exit across 26 episodes and found zero keys or locks. Its strongest measured gains were exploration and doors.
15. **How do you choose what ships?** Compare on matching held-out episodes and inspect the score components. A higher training return alone earns no promotion.

## 8. Glossary

**Agent / policy / actor** — player, its action rule, and the network head producing action scores. **Logit / softmax / temperature** — raw action score, conversion to probabilities, and how sharply those probabilities favor high scores. **Mask / one-hot** — a validity filter and a vector with one active entry. **Edge trigger / tic** — a press recognized on transition and one engine tick.

**Ray / vitals / entity** — distance probe, player stats and visible object. **Partial observability** — the agent sees only part of the game state. **Convolution / CNN / channel / kernel / stride / padding** — a sliding filter, a network using it, a feature plane, filter width, spacing between positions and values supplied at boundaries. **Pooling / ReLU** — combining values and replacing negative activations with zero. **DeepSets / GRU / RNN** — order-independent set encoding, gated memory and a general recurrent network. **RGB / NumPy** — red-green-blue pixels and an array library.

**Weights / inference / loss** — learned numbers, running the trained network, and error minimized during training. **Asymmetric critic** — value estimator with extra inputs. **PPO / GAE** — Proximal Policy Optimization and Generalized Advantage Estimation. **Rollout / chunk / episode** — collected play, a training slice and one map attempt. **Reward shaping / return / advantage / critic** — added feedback, discounted rewards, improvement over expectation and the value estimator. **Gamma / lambda / entropy** — reward discount, weight on later estimation errors and action uncertainty. **Adam / gradient / cross-entropy** — weight-update method, direction of loss change and penalty for assigning low probability to a label. **DAgger / imitation gap** — labeling states the student encounters to teach it, and the difference between what teacher and student can know or do.

**WAD / UDMF / sector / frontier** — game data file, Universal Doom Map Format, map region and boundary of explored space. **Seed / held-out / benchmark / proxy** — randomness initializer, excluded from training, fixed test and stand-in score. **Hash / HP** — file fingerprint and health points. **Checkpoint / warm start / ablation / parity** — saved weights, reuse of trained weights, test with one part removed and matching behavior.

## 9. Possible issues spotted

- `STATUS.md:38–44` retains stale r1, fastenv and clip entries. The later decisions say r1 stopped, fastenv was rejected and clips follow r6. The r1 log's last step is 229,376.
- `docs/EXPLAINER.md:5` points at the r4 architecture as if it were the submission. `submission/agent.py:9` still has v0's 13 combos. `STATUS.md:80` calls v0 best on generated maps, superseded overall by r4 in the preceding row.
- `training/benchmark.py:146` gives generated episodes 525 decisions. `training/teacher.py:449` uses 1,050. Exit rates across those tests are not directly comparable.
- `training/ppo.py:175,265` maps teacher labels before checking legality in the student's previous-action context. A masked teacher target can produce an enormous imitation loss.
- `training/ppo.py:278` looks back 8,192 steps for numbered saves regardless of worker count. With nine workers it can save multiple files near one boundary.
- `training/record.py:97–99` treats forward-random as uniform random in replays. `candidates/r4_1p4m/agent.py:126–127` silently returns idle on any inference exception, so zero logged crashes cannot rule out swallowed errors.
