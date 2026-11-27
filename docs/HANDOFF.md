# DOOM Agent: Team Handoff

Yugaantar DevForge, Track 1, “Can It Play DOOM?” · Selection decision at 05:56 IST, Fri 27 Nov 2026.

## 1. Status at a glance

- **Final submission:** `f_cs_rgb`, single RGB PPO policy at temperature 0.8, pistol refire mask off. The RGB branch follows r8_a (r4 → r7_rgb → r8_rgb). We widened the non-RGB model’s fusion input and zeroed the new columns, then continued training with our PPO for about 10 hours on GitHub Codespace doom2. Settings were `--use-rgb`, 3e-4 learning rate, entropy 0.005→0.002 and mixed real and generated maps. The checkpoint was harvested at 05:20 IST.
- **Fallback:** `r11_1m`, continued from `r9_b` for 1M lower-rate PPO steps at temperature 0.8. It recorded 492.5 ±61 and 468.1 ±79 on earlier 13-map real-suite panels. The fallback passed the local validator and exited `two_rooms` (local p50 1.3–1.6 ms, p99 3.5–10.8 ms).
- **Takeaway:** About 8M additional steps took RGB from trailing r9 (214.9 vs. 301.8 at +1M) to the strongest weighted candidate. The largest gains were on the generated tiers. Real performance was broadly comparable across panels, with no statistically significant decline.

## 2. The task, in brief

- Play unseen Doom maps zero-shot through ViZDoom (freedoom2, skill 3). The hidden maps come in 4 tiers: combat, multi-room exploration, keycard → locked door → exit, and a full gauntlet.
- The score rewards: exit (largest) + progression (keys, doors, locks) + exploration (unique sectors) + combat, with penalties for damage and early death. Harder tiers weigh more.
- Observations: 64 rays, 32 visible entities, 17 vitals, 120×160 RGB and depth.
- Actions: MultiBinary(9), 4 tics per decision.
- Limits: 1 CPU thread, 40 ms average per decision, 8 GB RAM.
- Rules:
  - Actions must come from trained neural networks: no if/else action rules, no A*/BFS, no atan2 aimbots.
  - Anything is allowed at training time.

## 3. What the final agent is

- **Ray encoder.** Circular Conv1d over the 64 rays. Inputs per ray: distance, 1 − distance, and a 6-way one-hot of the hit type.
- **Entity encoder.** DeepSets, i.e. a shared MLP on each entity followed by masked max+mean pooling.
- **RGB encoder.** A small CNN embeds the 60×80 downsampled screen, where exit switches and keycard colours are visible.
- **Other inputs.** Normalised vitals, which include all six key flags, plus a one-hot of the previous action.
- **Memory.** A 256-unit GRU, reset on every map.
- **Policy head.** 20 discrete button combos sampled at temperature 0.8. USE and NEXT WEAPON require a release. The optional pistol refire mask is off.
- **Final Docker latency (ms per decision, p50/p99).** 6.6 ms p50 / 14.3 ms p99 in the official Docker sandbox (1 CPU pinned; init 17.2 s, first act 722 ms, peak RAM 1.1 GB; exit reached on two_rooms)
- **Value head.** An asymmetric critic. During training only, it also sees privileged values: time left, health, keys, and sector and cell coverage. The actor never sees them.
- **Training.** Our own PPO: GAE (γ 0.995, λ 0.95), clip 0.2, rollout 512, 32-step recurrent chunks, and collection overlapped with the learner update.
- **Training maps:**
  - 24 real Freedoom2 maps (not the benchmark maps), with random-start teleports half the time.
  - 600 procedurally generated UDMF maps at 35% monster density, 40% real / 60% generated.
- **Reward:** new sector +1, new 64-unit cell +0.02, key +3, door +1, lock +3, exit +15, kill +1, damage −0.02 per HP, death −5, time −0.001.

## 4. Evaluation method (how anything got accepted)

- **Held-out real suite.** Freedoom2 MAP01/02/03/04/05/07/10/15, the scenarios my_way_home, defend_the_center, deadly_corridor and health_gathering, and `two_rooms`. **None are trained on.**
- **Held-out generated suites.** `training/gen/bench_d35` (tiers 1–4, seeds 9100+) and `training/gen/maps` (full monster density).
- **Proxy scorer** (`training/scoring.py`), our own guess at the hidden weights:
  - exit 100, plus a bonus for health and time left
  - keys 15, doors 5, locks 15
  - 2 per sector, 3 per kill
  - −0.05 per damage HP
  - death −20 before 50% of the time cap, −5 after
- **Weighted selection score** (`select.sh`): real ×1 + generated t1 ×0.5, t2 ×1, t3 ×1.5, t4 ×2.
- **Promotion rule.** The same configuration needed a positive lower bound on its paired weighted 95% confidence interval versus `r11_1m` on both fresh GitHub Actions panels.

## 5. Everything we tried

| # | What | Result | Verdict |
|---|---|---|---|
| v0 | NumPy RNN, omniscient BFS teacher + DAgger on toy corridor maps | 58.4/pass; no exits on real maps | Baseline only |
| A | Scorer proxy + parallel benchmark | pytest 2/2; all 37 maps load (max 863 sectors) | ✅ Kept |
| B | Procedural UDMF generator, tiers 1–4 | 20/20 maps pass in-engine checks (doors both sides, locks need keys, walk-over and switch exits) | ✅ Kept |
| C | Torch student + own PPO + export | smoke run validated; 0.22 ms per act | ✅ Kept |
| Fix | PPO throughput: overlapped collection, rollout 512, env reuse, fewer snapshots | 154 → ~260–1300 steps/s depending on mix | ✅ Kept |
| r1 | Pure PPO on 96% full-density generated maps | flat; 1.0 deaths per episode | ❌ Killed |
| D | Fog-of-war teacher | full density: 24/60 exits, all tier-4 runs died. 35% density: t1 93%, t2 87%, t3 80%, t4 0% | ✅ Density knob kept |
| r2 vs r3 | DAgger (BC 1.0) vs pure PPO | 87.1 vs **143.7** | ❌ BC dropped (but see the label bug below) |
| E | Bit-identical fast sensors | 12/12 parity checks, but only 1.07–1.17× faster | ❌ Not adopted |
| r4 | PPO continued | 198.4 | ✅ Then best |
| r5 | Light BC 0.3 | −8.1 (collapsed) | ❌ |
| r6 / r7 | Pure PPO vs RGB with a zero-widened warm start (max logit difference vs r4 = 0.0) | equal-step test: RGB 279 vs 186 | ✅ RGB looked good early… |
| r8 / r9 | RGB vs sensor-only PPO at +1M | r8 214.9 vs r9 301.8 | Sensor-only led this early test |
| F | Temperature sweep (r9) | T 0.25: 251 · 0.5: 334 · **0.8: 342** · 1.0: 317 | ✅ T = 0.8 |
| F | Logit ensembles | r9+r6+r8: 445 (old checkpoints) | Superseded |
| r9_b | r9 at 3.1M | **451.0 ±37**, generated 641 | ✅ Became the submission |
| — | Ensembles of newer checkpoints | r9b+r8b 444.7; +r6 424.4 | ❌ |
| ABL | Memory wiped every step | generated suite, 6 seeds: 608 vs 722; real (GHA): **−90 [−145, −39]** | ✅ Memory proven |
| G | Prioritized Level Replay | 1093 vs 1241 weighted; −87 locally | ❌ |
| SWA | Weight soup of 4 r9 snapshots | 1167 vs 1275 | ❌ |
| r11 | **Polish**: r9_b + low learning rate + low entropy | **+73 [+14, +134]** vs r9_b (GHA 3000–3009) | Previous submission, retained as fallback |
| r11_b | Polish to 2M | −29 [−71, +21] | ≈ Not better |
| I | Geodesic potential shaping + freedoom1 maps | r12 **−91 [−151, −30]**; cs_shape **−105 [−185, −13]** | ❌ Hurts |
| Earlier cs_rgb | Codespace RGB checkpoint | −10 [−59, +37] vs r9_b on historical real panel | Inconclusive |
| f_cs_rgb | Overnight doom2 RGB continuation | +494.6 and +376.8 weighted in the two fresh GHA rounds | Final submission |
| cs_exitw | Exit ×40, death −10 | weighted 1018 (worst) | ❌ |

**Known caveat.** A USE-label masking bug confounded the early BC/DAgger runs. The corrected BC retest was among the arms that failed to beat polish on average at the 03:00 gate.

## 6. The 03:00 experiment gate

The gate is `training/gate_0300.sh`: 10 fresh paired seeds (offset 7000) vs r11_1m. An arm continues only if its mean Δ is above 0 **and** its 95% CI lower bound is above −20.

| Arm | Idea | Where |
|---|---|---|
| A | ~30 polish seeds (learning rates 1e-4 / 7e-5 / 5e-5; init r11_1m or r9_b) | AWS fleet, Kaggle ×7, M4 r11, Codespace doom1, friend's machines |
| C | BC re-test with the fixed labels (bc 0.3 → 0, r11 init) | M4 `r14_bc` |
| D | Key and lock bonuses ×3 (key = 10, lock = 10) | AWS `ev_key10_a/b` |
| E | Curriculum on generated tiers 3–4 only | AWS `cur_t34_a/b` |
| F | Training-only aux heads: subgoal direction, distance and has-key (byte-identical when off; export drops them) | AWS `aux_a/b` |
| S | Training-only stuck and spin penalties (stuck −0.02, spin −0.005; byte-identical when off) | AWS `stk_a/b` |

The BC retest, key bonus ×3, auxiliary heads, tier 3–4 curriculum and stuck/spin arms all failed to beat polish on average.

## 7. Compute used (all free except AWS credits)

- **MacBook M4 (10 cores):** the main trainer.
- **GitHub Codespaces:** 2 × 4-core, the maximum running at once on a free account. A keep-alive pings them and harvests checkpoints every 20 min.
- **Kaggle:** 5 CPU + 2 GPU sessions (the GPU sessions are used for their 4 CPUs). Installs are offline from a wheel pack. A **fixed finish at 05:15 IST** guarantees outputs are downloadable.
- **AWS:** 24 small instances (4–8 vCPU) across 13 regions. Each has a **supervisor** that restarts training from its own latest checkpoint after a crash, and each **auto-terminates at 05:20 IST**. A final harvest runs at 05:05. Spend is about $25–30, against a $171 cap from $191 of credits. Requests to raise the vCPU limit to 128 (US-East) and 64 (Mumbai) are pending.
- **GitHub Actions** (private repo `doom-compute`): 10-seed paired evaluation. Each run uses about 40 of the 2,000 free minutes per month.
- **Friend's machines (Prudhvi):** his laptop, 2 Codespaces and 5 Kaggle notebooks, switched to polish from r11 (`friend_pack2`). He sends a ranking plus checkpoints before 05:00.
- **Dropped, with reasons:**
  - Modal: needs a card.
  - ChatGPT dots and Codex Cloud: the sandbox blocks sockets and has a read-only home.
  - AMD Developer Cloud: up to 5 business days to approve.
  - Colab free: about 2 vCPU and an idle disconnect; Gemini/AI Pro adds no Colab units.
  - Lightning AI: blocked by a CAPTCHA.
  - Instinct: a personal assistant with no compute; its terms ban bots.
  - Extra accounts: against the services' terms.
- **In progress:** E2B, with Haiku testing chained 1-hour sandboxes.

## 8. Bugs and gotchas hit, all fixed

- macOS tar adds `._*` AppleDouble files that crash the map loader. Fix: `COPYFILE_DISABLE=1` and `--exclude '._*'`.
- Kaggle offline install: missing `pygame-ce`, and `pip install -e` needs build dependencies. Fix: `--no-deps` wheels plus `PYTHONPATH`.
- Kaggle only releases a kernel's output **after it finishes**. Fix: an absolute finish time.
- Engine crashes (`ViZDoomUnexpectedExitException`) on some hosts. Fix: the benchmark retries the episode; AWS runs under the supervisor.
- `nproc` honours `OMP_NUM_THREADS=1`. Fix: use `nproc --all`.
- `pkill -f <pattern>` killed its own SSH shell when the pattern was in the command. Fix: use script files.
- Editing a shell script while it's running breaks it. Fix: restart after edits.
- Orphan processes from tests stole CPU. Fix: killed them.
- Snapshot spam filled the disk. Fix: save every 250k steps.
- The exported agent silently swallowed exceptions. Fix: it now logs the first traceback.

## 9. Final selection on fresh seeds

The AWS screen evaluated 228 candidates: every run’s latest, snapshots at 250k-step intervals, 66 from a teammate and 7 from Kaggle. It used three real and two generated seeds and finished in 7.5 minutes on 34 AWS instances. `f_cs_rgb` ranked first at 1924 weighted, and `r11_1m` ranked 61st at 1491.

| Round | Fresh seeds | Weighted result vs. `r11_1m` | Real result vs. `r11_1m` |
| --- | --- | ---: | ---: |
| 1 · GitHub Actions, top 10 plus fallback | 6100–6109 | +494.6 [+353, +635] | +77.7 [+20, +142] |
| 2 · GitHub Actions | 8000–8009 | +376.8 [+220, +573] | −39.2 [−105, +30] |
| 2 · AWS, 9 real and 6 per generated tier | 9000+ | 1647 vs. 1274 | 490 vs. 474 |

Brackets give paired 95% confidence intervals. `r11_1m` placed last of 11 in the AWS recheck. The five-seed screen’s runner-up, `aws_154173_0`, lost 74.7 [−133, −11] and 122 [−198, −45] real points versus the fallback on the fresh panels. The drop from second in the screen to a clear loss on fresh seeds illustrates the winner’s curse.

Round two also evaluated the pistol mask (+361 weighted versus the fallback, with less evidence), temperatures 0.6 and 1.0, the top-three logit ensemble (−82 real), and model soups of the top 3, 5 and 8 checkpoints. Soup3 gained 163 weighted points over the fallback. Soup3 still trailed the single RGB checkpoint. We selected the single model at 0.8 with the pistol mask off at 05:56 IST.

## 10. Judge material

- `docs/BRIEF.md` / `BRIEF.pdf` (2 pages)
- `docs/EXPLAINER.md`, `docs/APPROACH.md`
- `docs/QA_PREP.md` (25 Q&As, a 90-second pitch, a 5-minute demo script)
- `docs/figures/` (score progression, paired-difference forest plot, experiment timeline)
- `replays/demo/demo_reel.mp4` (49 s: a real-map exit, a tier-3 key attempt, a combat death)

**Quoting numbers.** Lead with the winner’s weighted gains of +494.6 and +376.8 on fresh paired panels. For a matched real-only comparison, quote AWS 490 vs. 474. The ≈470–490 historical range describes the fallback.

## 11. Honest limitations

- Historical fallback results averaged about two exits per 13 real maps and almost no keys.
- The fallback died on about 8 of the 13 maps per pass.
- Wall bumps and turning in place appeared in earlier rollouts. The stuck/spin trial failed to beat polish on average.
- The organizers keep the official scorer weights and maps hidden. The selection scores use our local proxy.
- Next steps, after the hackathon:
  - an RGB exit/key detector trained with auxiliary labels
  - key–door episodic memory
  - a key → lock → exit micro-curriculum

## 12. Where things are

- **Repo:** `~/Yugaantar/doom`. **Plan of record:** `STATUS.md`. **Live board:** `STATUS_LIVE.md` (every 5 min) and `training/ops.sh`.
- **Logs:** `logs/` (runs, gates, `codespaces.log` keep-alive and harvest).
- **Checkpoints:** `checkpoints/` (pool, remote/cs, remote/aws, gate, final). **Candidates:** `candidates/`.
- **Remote tooling:** `remote/` (bundle scripts, AWS launch, fleet, supervisor, keep-alive).
- **Kaggle files:** `~/Yugaantar/kaggle/`. **Friend packs:** `~/Yugaantar/friend_pack*.zip`.
