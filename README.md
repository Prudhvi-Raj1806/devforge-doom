# Yugaantar DevForge · Can It Play DOOM?

Our agent is a recurrent neural policy trained to explore unfamiliar DOOM levels, survive combat, collect keys, open doors and reach exits. It learns from play on Freedoom2 and procedurally generated maps. During training, engine state supplies progress rewards, randomized starts and extra inputs for the value estimator. During evaluation, the exported actor reads the official observations and its own action history, then samples a button combination from learned logits. The final submission is `f_cs_rgb`, a single recurrent PPO policy with RGB input, sampled at temperature 0.8. The fallback is the sensor-only `r11_1m`.

## Architecture

```text
Official observations                 Previous action
  64 rays -> circular 1-D conv ----+    one-hot ------+
  entities -> DeepSets max + mean -+                  |
  vitals -> scaled ----------------+-> concatenate <-+
  60×80 RGB -> small CNN ----------+       |
                                     linear + ReLU
                                           |
                                      GRU (256)
                                       /      \
                            actor logits      value head (training only)
                                 |                ^
                         edge-trigger mask        |
                                 |       privileged time and coverage,
                         sample 1 of 20     health and key flags
                                 |
                        9 buttons for 4 tics
```

The GRU resets each episode. The action mask requires a release between successive USE presses or successive NEXT WEAPON presses. The RGB branch descends from r8_a (r4 → r7_rgb → r8_rgb). We warm-started from non-RGB PPO by widening the fusion input and zeroing the new columns. The winning continuation trained for about 10 hours on the doom2 GitHub Codespace with `--use-rgb`, mixed real and generated maps, learning rate 3e-4 and entropy 0.005→0.002. We harvested it at 05:20 IST after roughly 8M more steps. Pixels let the agent see exit switches and keycard colours.

## Training pipeline

1. **Build the map mix.** Use 24 Freedoom2 training levels and 600 seeded UDMF maps across four difficulty tiers. Set generated monster density to 0.35. Each fresh map draw defaults to a 40% chance of choosing the real group. On resets without a teacher, the trainer has a 50% chance to attempt a walkable random-start teleport.
2. **Train with recurrent PPO.** Parallel workers collect experience. The learner uses generalized advantage estimation and 32-step recurrent chunks. Sector novelty provides early feedback, with separate signals for keys, doors, locks, kills, exits, damage and death. The asymmetric critic receives extra progress information during training.
3. **Export and evaluate.** Strip the critic and package the actor with its local weights. Compare the candidate to the current best on matching held-out maps, seeds and time limits. Inspect event counts and validate the candidate before promoting it. The submission must clear v0 on the local benchmark.

## Reproduce locally

Run from the repository root with Python 3.13. The commands assume the project environment is at `.venv` (also required by `score.sh`). To set it up with uv, use `uv sync` followed by `uv pip install 'torch==2.15.0' 'numpy==2.5.5' 'opencv-python-headless==5.1.0.95'`. Replays also require `ffmpeg` on PATH.

Generate the training corpus and the separate density-0.35 benchmark corpus:

```sh
for tier in 1 2 3 4; do
  GEN_MONSTER_DENSITY=0.35 .venv/bin/python -m training.gen.make \
    --tier "$tier" --count 150 --seed "$((1000 * tier))" --out "maps/gen_d35/t$tier"
  GEN_MONSTER_DENSITY=0.35 .venv/bin/python -m training.gen.make \
    --tier "$tier" --count 5 --seed "$((9000 + 100 * tier))" --out "training/gen/bench_d35/t$tier"
done
```

Train a sensor-only policy from scratch and export it to a separate candidate directory:

```sh
.venv/bin/python training/ppo.py --run reproduce_ppo --maps mixed \
  --gen-dir maps/gen_d35 --real-frac 0.4 --workers 4 --total-steps 3100000 --seed 681
.venv/bin/python training/export.py checkpoints/reproduce_ppo/latest.pt \
  candidates/reproduce_ppo --temperature 0.8
```

This fresh run reproduces the training pipeline. To reproduce the historical r9_b evaluation, use the saved `checkpoints/r9_b.pt` in the `score.sh` command below. The final selection used the separate fresh-seed comparisons below.

```sh
.venv/bin/python training/benchmark.py --agent random --maps bench --seeds 3 \
  --workers 3 --out results/readme_random.json
.venv/bin/python training/benchmark.py --agent candidates/v0 --maps bench --seeds 3 \
  --workers 3 --out results/readme_v0.json
W=3 sh training/score.sh readme_r9b checkpoints/r9_b.pt --temperature 0.8
.venv/bin/python training/benchmark.py --compare results/readme_v0.json results/S_readme_r9b.json
.venv/bin/python training/record.py --agent candidates/readme_r9b \
  --maps freedoom2/MAP01,my_way_home --seed 0 --speed 4 --out replays/readme_r9b.mp4
```

`score.sh` exports a candidate, runs the real suite over three seeds and the lighter generated suite over two seeds, and writes episode JSON to `results/`. Replay shows the first-person view, spectator trail and episode stats.

## Local results

**Local proxy scorer, held-out maps, mean over seeds.** Each row averages three passes over the same 13-map real suite (eight Freedoom2 maps, four ViZDoom scenarios and `two_rooms`). A pass sums points and events across its maps.

| Policy | Proxy points / pass | Exits / pass | Sectors / pass |
| --- | ---: | ---: | ---: |
| Random | -16.8 | 0.0 | 57 |
| v0 (NumPy RNN, 13 actions) | 58.4 | 0.0 | 72 |
| Historical r9_b, ~3.1M steps in the r9 run, T=0.8 | **451.0 ± 37** | **2.0** | **155** |

The ± figure is the population standard deviation across real-suite seeds. Historical `r9_b` scored about 641 proxy points per seed on the separate 20-map density-0.35 generated suite (two seeds).

**Final selection at 05:56 IST.** The local weighted score adds real ×1 and generated tiers 1–4 ×0.5, ×1, ×1.5 and ×2. Each round used fresh seeds. The 228-candidate AWS screen ran in 7.5 minutes on 34 instances over 3 real and 2 generated seeds. `f_cs_rgb` ranked first at 1924. `r11_1m` ranked 61st at 1491.

| Confirmation | Weighted result vs. `r11_1m` | Real-suite result vs. `r11_1m` |
| --- | ---: | ---: |
| GitHub Actions round 1, seeds 6100–6109 | +494.6 [+353, +635] | +77.7 [+20, +142] |
| GitHub Actions round 2, seeds 8000–8009 | +376.8 [+220, +573] | −39.2 [−105, +30] |
| AWS round 2, seeds 9000+, 9 real and 6 per tier | 1647 vs. 1274 | 490 vs. 474 |

Brackets give paired 95% confidence intervals. The generated tiers drove the reliable weighted gain. Real-suite performance was broadly comparable across panels, with no statistically significant decline. The `r11_1m` fallback recorded ≈470–490 points per 13-map real pass on its earlier panels. Official maps and scoring weights are hidden. [Selection details](docs/HANDOFF.md)

## Rule compliance

- Inference loads the exported actor and local weights. Actions come from learned logits with the fixed button vocabulary and edge-trigger mask. Recurrent state and the previous action are internal to the actor.
- Training-only teleports, privileged reward tracking, critic inputs and teacher experiments stay in `training/`. Local scoring and replay use engine state outside the agent. Evaluation uses the official wrapper, standard engine and unseen maps.
- The submitted `DoomAgent` implements `__init__(observation_space, action_space, device)`, `reset()` and `act(observation)`. It runs without network or repository write access. See the [contract](docs/CONTRACT.md), [rules](docs/RULES.md) and [evaluation limits](docs/EVALUATION.md).

## Submission checklist

- Submit the public GitHub repository URL to the organizers before the deadline. The scorer fetches the last pushed commit.
- Keep training code in the repository and commit weights under `submission/weights/` via Git LFS. Run `git lfs install` and check `git lfs ls-files`. The evaluated snapshot, including referenced LFS objects, must be at most 1 GB.
- Pin any dependencies outside the official image in `submission/requirements.txt`, one `package==version` per line, up to 50 packages. See the [base image pins](docker/requirements.lock) and [submission guide](docs/SUBMISSION.md).
- Run `python validate.py` on the final commit. For the official-image check, use `python validate.py --docker` or build the local image with `docker build -t devforge-doom .` and run `python validate.py --docker --image devforge-doom`.

## Repository layout

| Path | Contents |
| --- | --- |
| `submission/` | Standalone evaluation agent and weights |
| `training/` | PPO, model, generator, export, scoring, benchmarks and replay |
| `env/` | Official local ViZDoom wrapper and observation contract |
| `maps/` | Template test map and local training corpora |
| `checkpoints/`, `candidates/` | Local training snapshots and exported policies, including v0 |
| `results/`, `replays/` | Benchmark outputs and local videos |
| `validate.py`, `tests/` | Submission validator and wrapper tests |
| `docs/` | Judge brief, rules, evaluation contract and submission guide |
