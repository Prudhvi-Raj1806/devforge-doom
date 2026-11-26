# DOOM desk review

## Numbers to have open

**Current submission.** `r11_1m` is `r9_b` plus 1M lower-rate PPO decisions, evaluated at temperature 0.8. Say **“≈470–490 per pass on held-out real maps.”** One pass is 13 maps. The two GitHub Actions batches were **492.5 ± 61** on seeds **3000–3009** and **468.1 ± 79** on **4000–4009** (mean ± population SD). Random and v0 scored **−16.8** and **58.4** per pass on local seeds 0–2. Use the matched **+73 [ +14, +134 ]** result when attributing a gain to polish.

Open [the two-page brief](BRIEF.pdf), [progression](figures/progression.png), [paired differences](figures/paired_differences.png), [timeline](figures/experiment_timeline.png) and [the demo reel](../replays/demo/demo_reel.mp4). Use the [decision memo and quoting notes](../STATUS.md), [paired evaluation artifacts](../results/gha/), [selection table](../results/selection.tsv) and [inference sweep](../results/F_inference.md) for exact comparisons. [APPROACH.md](APPROACH.md) describes earlier implementations and milestones. Use STATUS for the current checkpoint.

## 25 judge questions

**1. What did you build?**  
A recurrent neural policy that plays unseen DOOM levels from observations supplied by the official wrapper. Our current submission, `r11_1m`, scores ≈470–490 proxy points per pass on held-out real maps.

**2. What does the submitted actor see?**  
It uses 64 range and hit-type rays, up to 32 visible entity slots, player vitals, its previous action and its GRU state. The submitted configuration uses the sensor-only encoder. The first-person pixels and spectator trail in our demo are for the audience.

**3. Where is the line between training aids and allowed play?**  
The rules allow engine state, teleports, scripts and reward instrumentation during training. At evaluation, the scorer controls the unmodified engine and the actor gets only official observations plus its own state. The trained logits choose the action under an input-derived release mask for USE and NEXT WEAPON. [Rules](RULES.md)

**4. How do you encode a room?**  
Circular convolutions share filters across the 64 rays and keep rays 63 and 0 adjacent. A DeepSets encoder applies the same network to each visible entity, then pools by masked mean and max so the result is independent of slot order. The resulting vectors join the vitals and previous action before the 256-unit GRU.

**5. Why only 20 action combinations?**  
The nine buttons admit 512 raw combinations, many redundant or conflicting. The fixed repertoire includes moves such as turning while firing and holds each choice for four engine tics. The network learns which combination to use.

**6. Why PPO over behavior cloning?**  
PPO lets the policy learn from its own trajectories and gives credit for exploration, survival and game progress. An early teacher-assisted checkpoint scored 87.1 on the real suite, versus 143.7 for an early pure-PPO checkpoint, with differing training budgets. A USE-label mask bug confounded the imitation comparisons, so a corrected DAgger retest is in the decision memo.

**7. What does the privileged critic do?**  
During PPO it estimates future reward using the GRU state and extra inputs such as time remaining, coverage and engine-derived health and keys. This gives the value estimator context for learning from rollouts. The export contains the actor weights and the recurrent state it uses for play.

**8. What rewards helped exploration?**  
A newly visited sector gives +1 and a newly visited 64-unit cell gives +0.02, each once per episode. Keys, doors, locks, kills and exits also pay, while damage, death and elapsed decisions cost reward. These events give learning signals before the sparse exit reward arrives.

**9. Why generate maps and randomize starts?**  
The 600 generated maps stage room traversal, combat, keys and multiple locks in four tiers. Early full-density training averaged roughly two sectors and one death per episode, so we lowered generated monster density to 0.35 and sampled real levels on 40% of fresh map draws. Training-only random-start attempts expose later rooms, while benchmark episodes use normal starts.

**10. How do you know memory matters?**  
On paired seeds 2000–2004, resetting `r9_b`'s GRU state every decision lowered the mean from 496 to 406 per real-suite pass, a paired −90 with 95% bootstrap CI [−145, −39]. The same weights and matched conditions isolate the effect of carrying state forward on that checkpoint. The test leaves open what information the GRU stores and the size of the effect on `r11_1m`.

**11. What did the extra million steps buy?**  
We continued `r9_b` at learning rate 0.0001 and annealed entropy from 0.002 to 0.001. On seeds 3000–3009, `r11_1m` scored 492.5 vs 419.4, a paired +73 [ +14, +134 ]. An additional checkpoint at 2M polish decisions scored 29 points lower than `r11_1m` on the next panel, with an inconclusive interval.

**12. Why didn't you ship the ensemble?**  
The early three-member logit ensemble reached 445.0, versus 342.1 for the best single in that sweep. Once single `r9_b` reached 451.0, newer two- and three-member combinations scored 444.7 and 424.4. The earlier three-member ensemble also exceeded the team's 5 ms wall-clock p99 target in three of four timings. [Inference sweep](../results/F_inference.md)

**13. Why drop stochastic weight averaging?**  
The four-snapshot weight average scored 1167 on the weighted selection metric, versus 1275 for `r9_b`. The real component was 450.7 vs 451.5, so most of the weighted gap came from the generated tiers. We selected the single snapshot.

**14. Why didn't geodesic shaping help?**  
The shaping trial gave progress credit toward the key, the corresponding lock and then the exit on generated maps. In the paired real-suite test, `r12_1m` lost 91 points to `r11_1m` with a 95% CI of [−151, −30] and the Codespaces shaping candidate lost 105 [−185, −13]. Those outcomes drove the decision to drop the tested configuration. The comparisons leave the mechanism of the decline open.

**15. What happened with prioritized level replay (PLR)?**  
The PLR arm scored 1092.5 vs 1240.6 for continued PPO on the local weighted selector. Its real-only paired difference was −86.6 on seeds 1000–1002, with an empirical 95% percentile bootstrap interval of about [−107, −64] from three seeds. That small comparison was enough to redirect training time to polish. [Selection table](../results/selection.tsv)

**16. Why leave out RGB if exit signs are visual?**  
RGB helped an early matched-step test, 279 vs 186 real points. The later `cs_rgb` comparison against `r9_b` was −10 [−59, +37] on fresh seeds 3000–3009, leaving the effect uncertain. We shipped the sensor-only policy that won the later selection.

**17. What is a score per pass?**  
We sum our local proxy across 13 maps for each play seed and report the mean across those seed totals. The proxy rewards events such as exits, keys and sectors, and charges for damage and death. The organizers keep their official weights and eval maps hidden, so 492.5 is a local proxy total. [Evaluation rules](EVALUATION.md)

**18. What was held out?**  
The real suite has eight Freedoom2 maps, four ViZDoom scenarios and `two_rooms`, disjoint from the 24 Freedoom2 training maps. Generated validation uses separate WAD seeds and we keep the density-0.35 and full-density suites distinct. We used this public local suite for model selection, so the official unseen suite is the independent map test.

**19. How do you avoid choosing a lucky run?**  
We compare the same WAD hashes, map names, seed IDs and tick caps, then bootstrap paired per-pass differences. Morning selection screens snapshots on 5000-series seeds and retests the finalists on independent 6000-series seeds. A replacement needs a positive lower CI bound against `r11_1m` on both rounds. [Decision memo](../STATUS.md#decision-memo-2310-ist--plan-of-record-until-0800)

**20. How should we read the error bars?**  
The bars on the progression figure show population SD across per-seed pass totals and describe spread. The forest plot shows 95% bootstrap intervals on matched differences. Use the latter for comparisons, and treat the three-seed historical PLR estimate as exploratory.

**21. Can it reliably get keys, unlock doors and exit?**  
It averaged 1.9 and 1.8 exits per 13-map pass on the two current real-suite batches, with zero keys and unlocks in both. The tier-3 demo picks up a key and times out without opening the lock. Learning consistent key-to-lock-to-exit behavior is the clearest gap.

**22. Is the reel representative?**  
We chose the strongest exit from 15 replays across three held-out maps using play seeds 0–4, and included a selected combat death and a generated key attempt. The reel illustrates behavior and failure modes. Use the paired suite results to estimate how often the policy succeeds.

**23. How much compute and which free resources did you use?**  
The run started on a local Apple M4, with parallel rollouts on Kaggle's free CPU/GPU sessions and two Codespaces slots. GitHub Actions ran the paired evaluations. The later AWS spot fleet expanded the checkpoint search and had a planned spend cap of $171. The memo reports the cap. [Decision memo](../STATUS.md)

**24. How fast is the submission and what did you validate?**  
It passed the local validator and exited `two_rooms`, with 1.6 ms p50 and 10.8 ms p99 in that run. The official limit is an aggregate map budget equal to 40 ms times the decision count in the map's tick cap. Our timings are local measurements and the internal ensemble screen used a separate 5 ms p99 target. [Evaluation budget](EVALUATION.md)

**25. What would you do next?**  
Measure where the agent loses the route between key pickup, lock use and exit, then test training-only subgoal prediction or more tier-3/4 practice with paired fresh seeds. Track conversion at each stage as well as total score. Keep the evaluation actor on the same observation contract.

## 90-second spoken pitch

We trained a neural agent to explore unfamiliar DOOM maps. It reads the official distance rays, visible entities and player vitals. A small recurrent network remembers earlier decisions and chooses among twenty button combinations. The overhead trail you'll see comes from the replay viewer. The policy plays from the official sensors and its own memory.

We trained with PPO on real Freedoom2 levels and six hundred generated maps, from simple rooms to combat and locked doors. During training we could use engine state to reward milestones like entering a new sector or picking up a key. A privileged critic used extra context to estimate future reward. Our submitted actor plays from normal starts with its learned weights.

Our submission scores about 470 to 490 proxy points per pass on held-out real maps. A pass covers thirteen maps. On matched seeds, one million extra steps at a lower learning rate gave a 73-point gain. In a separate paired test, wiping the earlier checkpoint's memory each decision cost 90 points.

You'll see an exit, a key pickup that fails to turn into an unlock, and a combat death. The next question for us is how to make the agent carry a successful pickup through to the right door and finally the exit.

## Five-minute demo

**Before the judges sit down.** Open the reel in QuickTime and pause at 0:00. Open the brief, progression and forest plot in separate windows. Keep a terminal at the repo root, then have the live command below ready to run.

| Time | Click or run | Say |
| --- | --- | --- |
| 0:00–0:30 | Show the paused reel. Point to the two view panes and HUD once play starts. | “This is `r11_1m`. The first-person view, overhead trail and progress counters are for us. The actor uses rays, entities and vitals plus its own memory.” |
| 0:30–1:20 | Play the full reel. The exit starts at 0:01, the key attempt at about 0:17, and the failure at about 0:39. | “Seed 1 reaches the exit on `my_way_home` and visits 15 sectors. On this generated tier-3 map it collects one key and times out with zero locks opened. On MAP07 it visits 15 sectors before dying.” |
| 1:20–2:10 | Run the fresh rollout below. Show the terminal summary when it finishes, then play a few seconds of its output. | “This is the same checkpoint, starting a new episode from spawn. We'll show whichever result comes out. One episode illustrates the policy. The suite gives us an estimate of performance.” |
| 2:10–3:00 | Open the progression chart and point to the two `r11_1m` bars. | “A pass means thirteen held-out maps. The two fresh seed panels gave 492.5 and 468.1. These are proxy scores, and the bars show seed-to-seed SD.” |
| 3:00–4:05 | Open the forest plot. Point to memory, polish, then shaping. | “Wiping memory in `r9_b` cost 90 points. Adding one million lower-rate steps gained 73, with a 95% interval from 14 to 134. Our tested geodesic shaping lowered scores.” |
| 4:05–5:00 | Open the brief on page 1, then page 2. Return to the tier-3 end frame for a keys question. | “The critic, teleports and ground-truth rewards belong to training. The actor is sensor-only and the scorer runs its own engine. The next milestone is reliably chaining key pickup, lock use and exit.” |

Run this from the repo root. It records a fresh rollout during the review and writes the video when the episode finishes. If encoding runs past the slot, move to the progression chart and return when it finishes.

```sh
nice -n 10 .venv/bin/python training/record.py --agent candidates/r11_1m \
  --maps my_way_home --seed 5 --speed 3 --scale 1.0 --max-steps 525 \
  --out /tmp/doom-desk-live.mp4
open /tmp/doom-desk-live.mp4
```

## Morning refresh

Check the promotion decision in [STATUS.md](../STATUS.md), then update the checkpoint and seed-specific numbers in this sheet and the brief together. Keep the ablation attributed to `r9_b`. The static reel uses `r11_1m`. If the checkpoint changes, identify the reel as a previous-checkpoint example or rerecord it before introducing it as the current submission.

Rebuild after editing `docs/BRIEF.md` with `nice -n 10 .venv/bin/python docs/build_brief.py` using Chrome and Python Markdown. Markdown can be installed outside the training environment with `nice -n 10 .venv/bin/python -m pip install --target /tmp/doom-brief-deps Markdown`, then set `PYTHONPATH=/tmp/doom-brief-deps` for the build. Open the PDF and confirm it has two pages.
