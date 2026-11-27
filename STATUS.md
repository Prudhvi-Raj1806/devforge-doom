# STATUS — Yugaantar DevForge Track 1 (DOOM)

Freeze 09:00 IST Fri 27 Nov · final push by 08:30 · no risky changes after 08:00.
**Nothing is pushed to the submission repo until it beats v0 on the local benchmark (Sanskar's call).**

## Locations
- Working repo (template checkout + v0, local only): `~/Yugaantar/doom` (copied from volatile `/private/tmp/yugaantar-doom-eval.sq5Yp9N3/starter`)
- Venv: `~/Yugaantar/doom/.venv` (python 3.13, torch 2.15.0, vizdoom 1.3.3, numpy 2.5.5 = eval base-image pins)
- v0 safety agent: `submission/agent.py` + `submission/weights/policy.npz` (numpy RNN, 13 combos)

## Done
- [15:45] Found template + v0 from earlier Codex sessions; copied to durable path; venv with pinned eval deps.
- Read CONTRACT / RULES / EVALUATION. Note: eval box has an RTX 3090 (2GB VRAM/agent) but we target CPU (1 thread, 40ms/decision).

- [16:50] A DONE: scoring.py / mapset.py / benchmark.py (re-verified: pytest 2/2; bench 3 seeds ~2.5 min on 10 workers). All 37 maps load (max 863 sectors).
- [16:50] B DONE: training/gen UDMF generator; verify.py re-run by me = 20/20 PASS (doors both sides, locks need key, walk+switch exits, rays, monsters). Screens look like real Doom.
- Generated training corpus maps/gen/t1..t4 = 600 maps (seeds 1000t..1000t+149). Gen-bench (held out) = training/gen/maps (seeds 101–105).

- [16:05] C DONE: model.py (circular ray conv + DeepSets entities + GRU256, asymmetric critic, 500k actor params, act p50 0.22ms), ppo.py, export.py; smoke candidate passes validate.py. Teleport random-starts proven on MAP06.
- [16:15] My PPO fixes: collection overlapped with learner update (1-iter policy lag), ROLLOUT 512, snapshots every 250k steps (was every iter → disk), env reused 3/4 episodes. Profile: env obs = 7.4ms/step on freedoom2 (official Python raycaster) → ~45 sps/worker; learner update 2s/4096 steps (not the bottleneck).
- training/record.py: timelapse replay (FPV | top-down trail | stats). replays/v0_timelapse.mp4.

- [16:20] D DONE: fog-of-war teacher. On original gen maps 24/60 exits (T4 100% deaths, 50–68 monsters) → generator too lethal, not just teacher.
  Added GEN_MONSTER_DENSITY knob to training/gen/layout.py; corpus maps/gen_d35 (600 maps, density 0.35). Teacher there: T1 93%, T2 87%, T3 80%, T4 0% exits (T4 = route length vs 1050-decision cap); deaths ≤7% T1–T3.
- [16:22] ppo.py: real/gen groups sampled separately (--real-frac 0.4; before: 24 real vs 600 gen → 96% gen), --gen-dir, DAgger labels from teacher on student-visited states (student action always executed → PPO stays on-policy), --bc-coef/--bc-end anneal.
- r1 (pure PPO, 96% lethal gen maps) killed at 222k steps: flat, deaths 1.0/ep, ~2 sectors/ep.
- Held-out gen benches: training/gen/maps (full density, seeds 101–105) and training/gen/bench_d35 (density .35, seeds 9100–9404). `sh training/eval_ckpt.sh <ckpt> <name>` = export + real bench (2 seeds) + d35 bench.

- [16:50] E DONE but NOT adopted: training/fastenv.py bit-identical (12/12 parity tests) but only 1.07–1.17x; engine step+state fetch (~9ms on MAP11) dominates. Keeping official env.

- [18:05] r5 (light teacher) collapsed → teacher BC hurts transfer twice; teacher dropped from main line. Killed r4/r5; r6_ppo = init r4 latest, 9 workers, pure PPO, entropy .006→.002. Status clips now follow r6_ppo.

- [18:15] r7_rgb: RGB CNN branch (exits are only visible in pixels), warm-started from r4 via zero-widened input layer (proven: max logit diff 0.0 vs r4 over 50 frames). 3 workers, mixed maps. Compare to r6 at equal steps on EXITS first.

- [18:35] Equal-step A/B (~500k after r4): RGB r7 beats pure PPO r6 (real 279 vs 186, gen 280 vs 243, exits 1 vs 0). RGB → main line. r8_rgb (init r7_end, 6 workers) + r9_ppo backup (init r6_end, 4 workers). Clips follow r8_rgb.
  Candidates kept: candidates/r6_a (best gen), candidates/r7_a (best real). Choose final by combined real+gen at ~06:30.

## In progress (live)
- r8_rgb (main, RGB, 6 workers) and r9_ppo (backup, pure PPO, 4 workers), started 18:35. logs/r8_rgb.log, logs/r9_ppo.log
- Status clips follow r8_rgb → replays/status/latest.mp4
- (r1–r7 all stopped; fastenv rejected; see Done.)

## Known caveats (from docs/APPROACH.md review, 18:45)
- FIXED: teacher labels that the USE-mask forbids gave huge NLL (ppo.py) → r2/r5 "teacher hurts" result is partly confounded by this bug. Re-test light BC only if compute frees up.
- FIXED: exported agent swallowed act() exceptions silently → now logs the first traceback to stderr (still returns a valid zero action). r6_a/r7_a re-exported.
- Gen bench runs 2100 ticks (525 decisions); teacher check used 4200. Comparisons between checkpoints stay fair; absolute gen exit rates are understated.
- submission/ still holds v0 (13 combos); EXPLAINER describes the new model that will replace it.

## 19:05 plan (solo now — no teammate/M2)
- RGB edge did not hold at +1M (r8 214.9 vs r9 301.8 real); 2-seed noise ~±50 → final pick needs ≥3 seeds.
- F (Codex): temperature sweep + logit-averaging ensembles (results/F_inference.md).
- Research (antigravity_3): prior art + quick wins + judge positioning.
- Astra: Modal login via Arc. Then Modal 2×16 CPU: variant A = init r9_a + `--reward exit=40 --reward died=-10`; variant B = `--init remote/init_rgb.pt --use-rgb`.
- ppo.py: new `--reward NAME=VALUE` overrides (propagated to workers via DOOM_REWARDS env).
- STATUS_LIVE.md auto-refreshes every 5 min (training/live_status.sh).

## Extra compute LIVE (19:40) — all free, no card
- Modal: blocked (needs card) → dropped.
- GitHub Codespaces (private repo MaybeSomeone-arc18/doom-compute, 2× 4-core, ~300 sps each, 11h):
  doom1 = exitw (init r9_a, --reward exit=40 died=-10), doom2 = rgb (init r8_a). Keepalive + log: logs/codespaces.log (remote/keepalive.sh).
  Pull results: `gh codespace cp -e -c <cs> 'remote:~/out/*' checkpoints/remote/`
- Kaggle (user sanskarkharya, private dataset doom-train-bundle incl. offline wheels; kernels doom-train-exitw + doom-train-rgb, RUNNING, 11h). Output after finish: `.venv/bin/kaggle kernels output sanskarkharya/doom-train-exitw -p checkpoints/remote/`
- Gotcha fixed: macOS tar added ._*.wad AppleDouble files → COPYFILE_DISABLE=1 + --exclude '._*'.

## Extra compute (19:00)
- Bundle ~/Yugaantar/doom_bundle.tgz (5.8MB) + remote/run_remote.sh: TESTED end-to-end in a clean venv (198k steps in 9 min, ckpt copied out). Instructions: remote/README.md (M2, Kaggle, Colab, Codespaces).
- Modal launcher remote/modal_train.py (2×16 CPU, 10h, volume doom-ckpts) — waiting on Sanskar's Modal login. Client in ~/Yugaantar/modal-venv.
- Research: Gemini/Google AI Pro gives NO Colab compute; Colab free ≈2 vCPU + 90-min idle disconnect (skip); Kaggle 4 vCPU×12h background via commit.
- Each remote box = independent continuation from remote/init.pt (r7_end, RGB, 497k); select best by benchmark in the morning.

## Ops (keep the M4 alive)
- MUST be on charger: at 17:45 it was on battery 40% (~1:48 left) while training on all cores.
- caffeinate -imsu running for 17h (prevents idle sleep). Lid closed on battery would still sleep, so keep it plugged in.
- Status clips: `training/status_clips.sh r4_ppo` loop (every 5 min, ~100KB, 240 decisions, half-res) → replays/status/latest.mp4; log logs/status_clips.log.
- Health checklist: `pgrep -fl ppo.py`; `grep -c Traceback logs/*.log`; `df -h ~` (17GB free at 17:45); nan in logs = iteration with 0 finished episodes (benign).

## Next
1. Review A/B/C, re-run their acceptance commands myself.
2. Baseline table: random / forward_random / v0 on bench.
3. PPO run on real freedoom2 train maps (+gen maps) → benchmark every ~1h.
4. Fog-of-war teacher on generated maps (uses generator's passability grid) → BC/DAgger term via `--bc-coef`.
5. Ablations for the brief: memory off (GRU reset each step), entity encoder off, rgb on/off.

## Decisions
- Train/test split: freedoom2 MAP01/02/03/04/05/07/10/15 + scenarios + two_rooms = BENCH only. Other freedoom2 maps = training. Generated maps = training (held-out seeds for gen-bench).
- Main learner = PPO with privileged reward shaping (sector novelty mirrors the scorer's area metric). Teacher/DAgger is an accelerator, not a dependency (kept cuttable).
- Sampling at temperature 0.5 at test (argmax loops).

## Risks
- Scorer proxy weights are guesses (hidden); compare by component, not only total.
- Door/lock counting method of real scorer unknown.
- Real-map env speed 150–300 sps/core → budget PPO steps accordingly.

## Scoreboard (bench total, proxy score)
| checkpoint | score | exits | keys | locks | sectors | kills | deaths | ms/step |
|---|---|---|---|---|---|---|---|---|
| random (3 seeds) | -50.4 | 0 | 0 | 0 | 171 | 39 | 25/39 | 0.07 |
| forward_random (1 seed) | -48.1 | 0 | 0 | 0 | 65 | 10 | 10/13 | 0.03 |
| v0 (3 seeds) | 175.2 | 0 | 0 | 0 | 217 | 75 | 22/39 | 0.66 |

Per pass of the 13 real bench maps (mean over seeds) — use this table:
| ckpt | score | sectors | doors | kills | dmg | deaths |
|---|---|---|---|---|---|---|
| random | -16.8 | 57 | 3.3 | 13 | 996 | 8.3 |
| v0 | 58.4 | 72 | 3.7 | 25 | 959 | 7.3 |
| r2_dagger 650k (bc 1.0) | 87.1 | 61 | 2.0 | 20 | 677 | 5.0 |
| r3_ppo 410k | 143.7 | 100 | 5.5 | 18.5 | 1336 | 9.0 |
| **r4_ppo 1.4M** | **198.4** | **107** | **7.5** | 23.5 | 1321 | 7.5 | (0.5 exits: my_way_home) gen d35 t1..t4 45.4/44.7/34.7/-39.6 = 85.2 (beats v0 52.9) |
| r6_a (r4 +1.1M) | 243.4 | 132 | 9.5 | 20.5 | — | 8.0 | gen 569.2, 6 keys |
| r7_a RGB (r4 +0.47M) | 279.1 | 115 | 8.5 | 25.0 | — | 7.5 | 1.0 exits; gen 279.6 |
| r6 @500k (equal-step control for r7) | 186.4 | 131.5 | — | — | — | 8.0 | gen 242.8, 0 exits |
| r8_a RGB (r7 +1M) | 214.9 | 116 | 8.0 | 22.5 | — | 10.5 | gen 536.2, 4 keys, 1 exit |
| **r9_a pure PPO (r6 +1M)** | **301.8** | 130 | 8.5 | 20.5 | — | 8.5 | gen 487.6, 3 keys — BEST REAL |
| r5 light bc 0.3 (640k) | -8.1 | 42 | 1.0 | 16 | 651 | 6.0 |
Gen d35 totals t1..t4: r2 33.9/-53.8/10.9/-55.7 · r3 -47.2/13.2/6.9/-45.8 (v0 still best on gen: toy-map specialist).

Gen bench d35 (5 maps/tier, 1 seed) TOTAL score t1/t2/t3/t4: v0 4.8/-29.6/27.0/50.7 · random -89.4/-70.2/-41.3/-79.8

**00:10 SAFETY COPY PUSHED → branch `sanskar` on Prudhvi-Raj1806/devforge-doom (commit e78eeb4, on top of main). main NOT touched (another person owns main). Weights via LFS (132-B pointer; clean clone downloads 2 MB and loads); validate.py PASSED on a clean clone. Scorer reads main only → owner must merge sanskar → main before the deadline. Re-push winners with ~/Yugaantar/submit_staging/push_sanskar_branch.sh.**

**00:35 Friend delivery: public Drive folder https://drive.google.com/drive/folders/1IQJQ9Vv4ctm04wwCiSoCKj1yrnUpGCRD (≤9.5 MB zip parts; *_latest + snapshots fr_* + fr_RANKING.md by 04:55). training/fetch_friend.sh scheduled 04:57 → checkpoints/remote/friend/ (gdown in ~/Yugaantar/aws-venv) → picked up by morning.sh 05:20. Mac cleanup: 127 Arc tabs closed, swap 11.8→8.6 GB.**

**00:50 MORNING PIPELINE AUTOMATED: AWS fleet life extended to 06:45 IST (24/24 hosts confirmed). training/morning_at_0520.sh scheduled → morning.sh at 05:20: collect all (Kaggle, Codespaces, AWS harvest 05:05, friend Drive fetch 04:57, M4 + snapshots) → export → AWS screen (training/aws_screen.sh; test: 3 cands in 165 s, r11_1m ranked 1st) → top 10 + r11_1m → GHA 10 seeds 6000+ → then MANUAL: sh training/morning_round2.sh BEST SECOND THIRD (seeds 8000+). Docker validator PASSED (1 CPU, init 18.5 s, p99 13.6 ms, RAM 1.1 GB). Docker quit; image kept. Disk 10 GB free.**

**01:05 ORGANIZER RULES CHECK: env/ + validate.py + docs + Dockerfile byte-identical to latest template 63b90c4 (contract 1.0.0-draft); submission/agent.py self-contained (pathlib/numpy/torch only); LFS weights OK; repo 4.5 MB; Docker sandbox PASSED (1 CPU, 1.1 GB RAM). Eval = 6 unseen maps over 4 tiers. NEW: export --pistol-mask (mask ATTACK one step after ATTACK while pistol selected; observation-field action mask; mask-off parity proven, 107/107 identical actions) → candidate r11_1m_pistol in morning screen + B_pistol in round 2; ships only if it wins on paired fresh seeds. E2B dropped (no resizable templates; default sandbox too small). AWS fleet now 34 instances (+11 by Codex O, ~$1.5/h), projected AWS total ≈$98 < $171.**

**05:56 FINAL DECISION = f_cs_rgb (RGB branch, Codespace doom2, ~10 h overnight; T=0.8).
Evidence (fresh seeds; weighted = real×1 + gen t1×.5 t2×1 t3×1.5 t4×2): AWS screen of 228 → rank 1 (r11_1m rank 61) · Round 1 GHA 6100–6109 weighted Δ +494.6 [+353,+635], real +77.7 [+20,+142] · Round 2 GHA 8000–8009 weighted +376.8 [+220,+573], real −39.2 [−105,+30] · Round 2 AWS 9000+ weighted 1647 vs 1274 (r11 last of 11), real 490 vs 474. Winner's curse caught: aws_154173_0 (#2 on screen) −75/−122 real on fresh seeds. Not adopted: pistol variant (+361), T 0.6/1.0, ens_top3, soups 3/5/8.
finalize.sh: validate PASSED; Docker sandbox PASSED (1 CPU, init 17.2 s, first act 722 ms, p50 6.6 ms, p99 14.3 ms, RAM 1.1 GB); pushed sanskar 8fb34a7; clean clone PASSED (exit in 95 steps), remote weights == f_cs_rgb. AWS fleet terminated 05:59 (0 running). Fallback: r11_1m.**

**05:05 MODEL SOUPS (Wortsman et al. 2022) ADDED: training/soup.py averages weights of fine-tunes sharing an init; training/build_soups.py makes soup3/5/8 from the top non-RGB candidates of the AWS-screen ranking → added automatically to round 2 (GHA seeds 8000+ and AWS seeds 9000+) vs the best single model. Rationale: ~40 low-LR polish fine-tunes from r11_1m/r9_b = textbook soup setting (earlier SWA failed because it averaged one long trajectory). Sanity check (2 seeds, offset 4400): soup of friend's top-3 457.6 real/pass, 180 sectors vs r11_1m 413.7, 154 sectors. Friend delivery: 66 checkpoints, all load; friend ranking (3 seeds) cs1 +123.5, cs2 +106, laptop +105 vs r11_1m.**

**03:10 GATE RESULT (GHA, 10 paired seeds 7000–7009, Δ vs r11_1m [95% CI]):
BC re-test r14 −79 [−149,−11] ❌ · key/lock ×3 a −70 [−147,+3], b −15 [−114,+80] ❌ · aux heads a −85 [−147,−20], b +1 [−78,+79] ❌ · curriculum t3/t4 a −46 [−101,+13], b +36 [−20,+91] (only one passing the rule) · stuck/spin a −21 [−107,+70], b +18 [−45,+78] ≈ · polish fleet seeds −71 / +7 / +26 · r11 latest −29.
CONCLUSION: no new idea beats polish on average; seed-to-seed spread (±70) exceeds idea effects → the lever is SELECTION across many polish seeds (morning pipeline). Actions: aux_a, ev_key10_a/b, cur_t34_a, stk_a → polish seeds pol_g1–g5 (AWS); r14_bc → r16_polish (M4, supervised). Kept as candidates: cur_t34_b, stk_b, aux_b.**

**02:05 MORNING PIPELINE DRESS-REHEARSED END-TO-END (DRY=1 TOPN=1 GHA_SPJ=1): collect + 83 exports + AWS screen + GHA + paired table all OK. Found & fixed: morning.sh exited if AWS screening failed → fallback to r11_1m + latest of each run (≤12) straight to GHA. Test-bed spot (us-east-2) reclaimed → removed. Round-1 GHA seeds moved to 6100–6109 (rehearsal used 6000–6004). Rehearsal hint (5 seeds): AWS polish seed aws_118113_0 +72.7 [−7, +146] vs r11_1m — not yet significant.**

**01:40 SAFETY COPY REFRESHED: sanskar → 50fd06d (FF from e78eeb4; main...sanskar ahead 2 / behind 0). Now carries r11_1m + README/STATUS/BRIEF/DECK/THEORY/TEAM_PLAN/HANDOFF/QA_PREP/figures + current training code; markers stripped; aws_hosts.txt/keys excluded; clean-clone validate PASSED, weights == r11_1m.
ONE-COMMAND FINISH: `bash training/finalize.sh candidates/<winner> --docker` (copies winner + docs + code to submit_staging, validate + Docker, FF push to sanskar on its current tip, clean-clone check). M4: r11r, r14, r15 all under training/m4_supervise.sh (auto-resume until 05:15). Round 2 now GHA (seeds 8000+) + AWS (seeds 9000+, 9 real + 6/tier) in parallel.**

**01:20 DEADLINE CONFIRMED: 08:00 IST (everything complete). Final timeline:
04:57 friend fetch · 05:05 AWS harvest · 05:15 Kaggle done · 05:20 morning.sh (collect → AWS screen → top10 GHA seeds 6000+) · ~06:00 round 2 (top 3, seeds 8000+, temps, pistol, ensemble) · 06:30 DECISION (CI>0 both rounds, else r11_1m) · 06:35 export winner → submit_staging → validate.py + --docker · 06:50 refresh {{FINAL}} numbers in BRIEF/DECK/README/QA_PREP/THEORY/HANDOFF → rebuild PDFs · 07:15 FINAL PUSH to branch sanskar (never main) + clean-clone validate · 07:15–07:45 team merges sanskar → main (owner) · 07:50 verify main on GitHub (agent.py + LFS weights + validate on fresh clone) · 08:00 DONE.
Rounds: R1 = automated accuracy on 6 hidden maps (top 10/track) · R2 + R3 = offline judging of theory/clarity/thought → docs/deck/DECK.pdf, docs/THEORY.md, docs/TEAM_PLAN.md, docs/QA_PREP.md.**

## DECISION MEMO (23:10 IST) — plan of record until 08:00
| # | Option | Expected Δ real (paired) | Extra cost | Risk | Decision |
|---|---|---|---|---|---|
| A | Polish-seed population (~25 runs: AWS fleet, Kaggle ×7, M4 r11, Codespace doom1) + snapshot selection | +20…+60 (polish already gave +73) | 0 h (running) | low | GO — main bet |
| B | Two-round selection on 20 fresh seeds (morning.sh + morning_round2.sh) | protects against lucky picks | 1 h at 05:20 | low | GO |
| C | BC/DAgger re-test, fixed USE-mask labels, r11 init (non-RGB = ship lineage), bc 0.3→0 — r14_bc on M4 4w | −30…+30 (BC hurt twice, confounded) | 0 h dev | med | GO as A/B |
| D | Stronger event bonuses key=10, lock=10 (existing one-time bonuses ×3) — AWS ev_key10_a/b | −40…+20 (exit/death weighting lost) | 0 h | med | GO as A/B |
| E | Tier-3/4 generated-map curriculum (--gen-dir t3,t4) — AWS cur_t34_a/b | −30…+30 real; keys↑ on gen? | 0 h | med | GO as A/B |
| F | Aux heads (subgoal direction/distance/has-key), training-only (Codex K) | −20…+30 | done 23:30 (parity byte-identical, aux_loss 2.9→1.4, export has no aux keys) | med | GO — AWS aux_a/aux_b (eu-north-1), in 03:00 gate |
| G | RGB student / Go-Explore / bigger teacher | unknown | >4 h | high | NO-GO tonight |

Compute allocation & stop rules
- M4 (10c): r11_polish (6w, arm A) + r14_bc (4w, arm C). Stop rule: r14 killed at 03:00 unless gate passes → slot becomes polish seed.
- Codespaces (2): doom1 polish (A), doom2 RGB (legacy; stop at 03:00 if below r11).
- Kaggle (5 CPU + 2 GPU): 7 polish/base/rgb-polish kernels, fixed finish 05:15 — unchanged (changing = deleting progress).
- AWS (24 small boxes): 18 polish seeds (A), ev_key10_a/b (D), cur_t34_a/b (E), +2 for F if it passes. Quota-approved 64-core spot boxes → more polish seeds (A). Hard stop: auto-terminate 05:20 IST; spend ≤ $171.
- Battery guard: M4 training stops if unplugged and < 25% (training/battery_guard.sh).

Gates
- 03:00 IST: export latest of each arm (r14, ev_a/b, cur_a/b, F if running, r11 latest, 3 fleet polish seeds) → GHA paired eval on 10 fresh seeds (offset 7000) vs r11_1m. Arm continues only if mean Δ > 0 AND 95% CI lower bound > −20; else its compute switches to polish.
- 06:00 IST: morning.sh (all candidates, seeds 5000+) → morning_round2.sh top-3 (seeds 6000+, temp 0.6/1.0, top-3 ensemble). Adopt a new submission only if Δ vs r11_1m has CI lower bound > 0 on BOTH rounds.
- 07:00 freeze: validate.py (+ --docker if available), replays, BRIEF.pdf rebuild. 07:30 hand-off; push only on Sanskar's go (target repo per memory: Prudhvi-Raj1806/devforge-doom).
Fallback: r11_1m (validated; in submission/). Second fallback: r9_b (candidates/_prev_submission_r9b).

Quoting numbers to judges (check map set!)
- r11_1m: 492.5 ±61 on GHA seeds 3000–3009; 468.1 ±79 on seeds 4000–4009 (both held-out real suite, per pass of 13 maps). Quote as "≈470–490".
- v0 58.4 and random −16.8 are PER PASS (mean over 3 seeds, seeds 0–2). STATUS's −50.4 is the 3-seed TOTAL for random (= −16.8 × 3) — same data, not a contradiction.

**21:55 GHA seeds 4000–4009: r11_1m 468 (still best) · r11_b(2M) −29 n.s. · SHAPING r12 −91 [−151,−30] and cs_shape −105 [−185,−13] → shaping HURTS, dropped everywhere. Replacements: M4 r13_polish (r9_b, lr 1e-4, seed 1313), Codespace doom1 polish (seed 2727), Kaggle v2-7-polish3 + v2-8-polish4 (lr 7e-5). Morning: score r11 snapshots, not just latest.**

**21:45 NEW SUBMISSION = r11_1m (polish: r9_b + 1M steps, lr 1e-4, entropy .002→.001, T=0.8). GHA 10 fresh paired seeds 3000–3009: real 492.5 ±61 vs r9_b 419.4 ±62, Δ +73 [95% CI +14, +134]; weighted 1370 vs 1210. validate.py PASSED (exit on two_rooms, p50 1.6 ms, p99 10.8 ms). Previous submission kept at candidates/_prev_submission_r9b. Polish works → Kaggle polish kernels are the right bet. r9_d +20 (n.s.), cs_rgb −10 (n.s.).**

**21:40 KAGGLE v2: old kernels would finish 07:20–08:10 (output only downloadable after finish) → deleted and relaunched 7 kernels with FIXED finish 05:15 IST: doom-v2-0-shape, -1-polish2, -2-shape, -3-base2, -4-polish2 (CPU), -5-polish, -6-rgbpolish (GPU). Caps: 5 CPU + 2 GPU sessions. Pull at 05:20: `.venv/bin/kaggle kernels output sanskarkharya/doom-v2-N-<v> -p checkpoints/remote/kaggle/`.
MORNING TIMELINE: 05:20 pull Kaggle + harvest Codespaces + M4 latest → 05:30 export all → GHA 10-seed eval (training/gha_eval.sh) → 06:30 pick → validate.py (--docker if available) → 07:00 replays + BRIEF.pdf rebuild → 07:30 hand to Sanskar for push to Prudhvi-Raj1806/devforge-doom (owner's go-ahead) → 08:30 hard stop.**

**21:30 GHA EVAL LIVE (training/gha_eval.sh, 20 Actions min per 2 cand × 5 seeds). MEMORY PROVEN: real, fresh paired seeds 2000–2004: with memory 496 ±54 vs wiped 406 ±19, Δ −90 [95% CI −145, −39]. SWA soup 1167 < r9_b 1275 → dropped. Friend's Kaggle account: friend must launch from his own laptop (ToS: no account sharing).**

**21:20 SHAPING + FD1 LIVE: ppo.py --shaping (potential-based geodesic Φ to key→locked door→exit, gen maps only), --fd1 (+36 freedoom1 real maps), --exclude-maps; byte-identical when off (Codex I).
Runs: r12_shape on M4 (init r9_b, 4 workers, replaced r9 control → checkpoints/pool/r9_e.pt) + Codespace doom1 TAG=shape (replaced weak exitw). r11_polish (M4, 6 workers) continues.
Kaggle (phone verified): +exitw2 (5th CPU) + GPU kernels gpolish, grgbpolish (polish lr 1e-4). Total 7 kernels. SWA soup of 4 r9 snapshots scoring (logs/select_soup.log). GitHub Actions 10-seed eval being built (Codex J).**

**21:20 FRESH-SEED SELECTION (training/select.sh, seeds 1000+, weighted real×1 + gen t1×.5 t2×1 t3×1.5 t4×2; results/selection.tsv):
r9_b 1275 ±42 (BEST, = submission) · r9_d(4.37M) 1241 ±111 · cs_rgb 1107 · r8_c 1104 · r10_plr 1093 · r9_c 1059 · cs_exitw 1018.
PLR A/B lost (1093 vs 1241) → r10 stopped. r11_polish = init r9_b, 6 workers, lr 1e-4 (new --lr flag), entropy .002→.001.
Kaggle: 4 kernels (exitw, rgb, plr, base2). Codespaces capped at 2 concurrent. Dots/Codex Cloud: 0 steps so far (blockers: read-only HOME fixed; private clone → file upload; Arc automation flaky) — astra retrying dot once. Friend pack: ~/Yugaantar/friend_pack.zip.**

**20:55 PLR (Codex G, --plr, byte-identical when off). A/B on M4: r10_plr (init r9_c @~3.5M, 6 workers, PLR) vs r9_ppo continuing (4 workers). r8_rgb stopped → checkpoints/r8_c.pt (RGB continues on Codespace doom2 + Kaggle rgb). Clips now follow r9_ppo.**

**20:50 MEMORY ABLATION 6-SEED (gen): with memory 722 ±199 vs wiped 608 ±192, keys 5.3 vs 4.3 → memory helps (trend); the 2-seed result below was noise. Submission keeps memory. Brief filled.**

**20:30 MEMORY ABLATION (r9b, GRU state wiped every step): real 435.8 ±102 vs 451.0 ±37 (within noise); gen (2 seeds) 800 vs 641 → memory NOT shown to help yet. 6-seed gen rerun in progress (results/G6_*). AMD credit: up to 5 business days → dropped for tonight.**

**20:25 NEW BEST = single r9 @3.1M steps, T=0.8 (candidates/S_r9b): real 451.0 ±37 (3 seeds), 2.0 exits, 155 sectors; gen 641/seed. validate.py PASSED (exit in 64 steps, p99 6.2ms). In submission/ (local).**
3-seed scores (training/score.sh): r8b RGB 464.6 ±141 (high variance) · ens r9b+r8b 444.7 · ens r9b+r8b+r6 424.4 → ensembles of the NEW ckpts did not help; longer training did.
Kaggle v1/v2 died in 9 min (offline install: missing pygame-ce + pip -e needs build deps) → v3 fixed (no-deps wheels + PYTHONPATH), init = r9_b/r8_b.

**(older) 19:50 BEST = ensemble F_r9_r6_r8 (T=0.8): real 445.0 ± 20.1 per pass, 2.0 exits; validate.py PASSED (exit reached on two_rooms, p50 4.4ms / p99 37ms under full load). Copied into submission/ (local only). v0 backed up at candidates/v0.**
Inference sweep (results/F_inference.md): single r9 best at T=0.8 (342); ensembles beat singles; r9+r8 best on gen (1251).
Rejected from research: test-time anti-circling heuristic (hand rule = forbidden). Key flags already in vitals.

Previous best checkpoint: **r6_a / r7_a** (tie by metric; see table) — previous r4_1p4m — local only, v0 stays in submission/ until push decision.
