# Offline judging team plan

Tell one story in both offline rounds. Local observations make history valuable. Training-only measurements make progress easier to learn. Paired evaluation shows which choices earned their place in the agent.

**Morning handoff card.** Candidate **r11_1m**, single sensor-only GRU, temperature **0.8**, pistol refire mask off, **≈470–490 local proxy points per 13-map pass** across two panels. Replace this line with the confirmed checkpoint, settings, score and seed panels before presenting. Keep the earlier r9_b memory ablation and the r11_1m polish comparison labeled with their original checkpoints. [Latest decision](../STATUS.md), [historical evidence](../results/gha/)

## Presenter map

| Slides | Lead | What to say |
| --- | --- | --- |
| 1–2 · Title and problem | Sanskar | Open with the lock-and-key problem. Give the task and separate automated ranking from in-person judging. |
| 3 · Training and evaluation boundary | Prudhvi | State exactly what the exported actor receives. Explain the release masks and standard scorer. |
| 4 · Architecture | Prahlad | Trace rays, entities, vitals and previous action through the GRU to the sampled move. |
| 5 · Training and curriculum | Sanskar, then Prahlad | Sanskar explains the map mix and density decision. Prahlad explains the PPO loop in the longer talk. |
| 6–8 · Compute, evaluation and progression | Sanskar | Explain parallel collection and independent runs, define a pass and explain the fresh-seed selection. |
| 9 · Paired effects | Prahlad, then Sanskar | Prahlad explains the memory intervention. Sanskar explains the polish and shaping decisions. |
| 10 · Demo | Prudhvi | Identify the checkpoint, run the demo and switch to the local reel if needed. |
| 11 · Limitations and next steps | Prahlad | Explain the missing key-to-exit chain and how to test each proposed fix. |
| 12 · Q&A | Sanskar | Invite questions and route to the owner. |

**Question routing.** Sanskar owns the build story, pipeline, compute, evaluation and checkpoint decisions. Prahlad owns the architecture, POMDP, PPO, reward theory, imitation and future research. Prudhvi owns inference, action masks, runtime, repository and rule compliance. One person leads each answer. A teammate adds a correction or relevant measurement when it changes the answer.

## Three-minute talk

| Time | Slides and lead | Say or show |
| --- | --- | --- |
| 0:00–0:25 | 1–2 · Sanskar | “Imagine seeing a red lock, leaving it behind, then finding the key. That’s the kind of history our agent needs when the map is unfamiliar. Round 1 ranks performance on hidden maps. Here we'll show what we built and how we tested the decisions.” |
| 0:25–0:45 | 3 · Prudhvi | “Training could measure progress with engine state and give it to a value estimator. At evaluation the exported actor gets official observations, its last action and learned memory. Trained logits choose which valid buttons to press.” |
| 0:45–1:08 | 4 · Prahlad | “Circular convolution reads the rays, and a shared entity encoder reads the visible objects in any order. The GRU carries history forward and updates it after every observation.” |
| 1:08–1:36 | 5–7 · Sanskar | “We mix real and generated maps. Lower monster density gave agents time to explore. Parallel workers collected experience while we learned. To compare checkpoints, we run them under the same test conditions and check the finalists on fresh seeds.” |
| 1:36–2:07 | 8–9 · Sanskar | “A pass sums proxy points across thirteen held-out maps. The useful comparisons are paired. Wiping r9_b's memory cost ninety points. Low-rate continuation gained seventy-three. The tested geodesic shaping run lost ninety-one, so we dropped it.” |
| 2:07–2:33 | 10 · Prudhvi | Play the opening exit excerpt. “This is a selected recorded r11_1m run. The trail is a spectator view. The policy gets local observations.” |
| 2:33–3:00 | 11–12 · Prahlad, then Sanskar | “Picking up a key still rarely turns into opening a lock and escaping. We would train visual cues, add memory for matching locks and practice the full chain in short maps.” Sanskar thanks the judges and invites questions. |

## Seven-minute talk

**0:00–0:50 · Slides 1–2 · Sanskar.** “Imagine you pass a red locked door, search another room and find its key. Your inventory tells you that you have the key. Getting back depends on what you remember from before. Our agent faces that problem in unfamiliar DOOM maps. Some levels reward combat and survival. Others ask it to explore and connect several steps, from a pickup to a lock to an exit. Round 1 scores the hidden levels. For this judging round, we’ll walk through what the agent can see, how we trained it and what changed its performance.”

**0:50–1:28 · Slide 3 · Prudhvi.** “During training, the engine tells us facts like how many sectors the agent has visited. That lets us give credit for reaching a new room and helps the value estimator predict future reward. The export carries the learned actor weights. When it plays under the scorer, it sees the official sensors and uses its own previous action and memory. USE needs a release before it can press again, so we mask the repeated press and sample among the remaining moves.”

**1:28–2:12 · Slide 4 · Prahlad.** *Trace the diagram from left to right.* “The rays form a circle around the player, so our convolution treats the last and first rays as neighbors. That keeps a doorway across the seam together. The visible objects go through the same encoder, then a max and a mean, so changing their order leaves the pooled result unchanged. We combine those features with vitals and the last action. The GRU updates its state from that input each decision. It can carry a cue forward after the cue leaves view.”

**2:12–3:00 · Slide 5 · Sanskar, then Prahlad.** Sanskar: “We train on real Freedoom maps and generate more layouts with the same mechanics. We vary room geometry, enemy placement and dependencies between keys, locks and exits. Early full-density runs often died before they saw more than the opening rooms. We reduced monster density and kept real maps in the mix. That gave the agent more chances to learn what progress looks like.” Prahlad: “We collect moves with the current policy, estimate which actions did better than expected and update with PPO. Clipping discourages large probability changes based on a single batch.”

**3:00–3:27 · Slide 6 · Sanskar.** “Engine steps and observation collection took most of the wall time. We collected the next rollout while the learner updated, and reused environments so we spent less time restarting them. We ran independent continuations on the Mac and remote machines. Supervisors recovered interrupted jobs from snapshots. We brought those checkpoints back to one benchmark.”

**3:27–4:12 · Slides 7–8 · Sanskar.** “A pass adds up the proxy score over thirteen held-out maps. For a comparison, both agents use the same maps, seeds and time caps. We subtract their totals seed by seed and bootstrap those differences. The whiskers here show how much the raw pass scores vary. The next slide shows uncertainty in the paired changes. A big search can pick a lucky checkpoint, so we screen on one seed group and compare and confirm on fresh groups.” *Quote the confirmed score and checkpoint from the handoff card.*

**4:12–5:06 · Slide 9 · Prahlad, then Sanskar.** Prahlad: “We wiped the earlier r9_b agent’s GRU state every decision, keeping its weights fixed. That cost ninety points. With those seeds the interval ran from a loss of one hundred forty-five to a loss of thirty-nine, so the carried state was doing work.” Sanskar: “The shorter low-rate continuation gained seventy-three points over its starting policy on another paired panel. The longer snapshot didn’t show a reliable gain. The geodesic shaping configuration lost ninety-one points. It also changed the training map mix, so we dropped the configuration and kept the cause open.”

**5:06–6:24 · Slide 10 · Prudhvi.** *Launch the prepared command as the slide comes up.* “This starts at spawn with [say the loaded checkpoint]. The side view and trail are for us to see what the actor did.” If the live output is ready, show what happened. By **5:28**, switch to the 49-second local reel if the output is pending or the run has errored. “This is a recorded r11_1m rollout. Look for the exit first. Then watch what happens after it picks up a key.” Point out the timeout and the combat death as they appear.

**6:24–7:00 · Slides 11–12 · Prahlad, then Sanskar.** Prahlad: “The biggest gap starts after a promising move. We want the agent to recognize exit and key cues, remember the matching lock and complete the route. We would train an RGB detector with auxiliary labels, add episodic memory for observed doors and practice the chain in short generated maps. We’d measure how often pickup becomes unlock and how often unlock becomes exit.” Sanskar: “Thank you. We’re ready for questions.”

## 30 likely judging questions

### Task, inference and fairness · Prudhvi, with Sanskar on judging

1. **What did you build?** A recurrent neural policy that explores and plays unfamiliar DOOM maps from the official wrapper’s observations. Its local score comes from a fixed held-out suite.
2. **How do the rounds differ?** Round 1 is automated on 6 hidden maps and advances the top 10 per track. Rounds 2 and 3 are in-person assessments of theory, clarity and thought, with the top 2 per track going to the finals.
3. **What does the actor see?** The evaluated r11_1m reads rays, visible entities, vitals, previous action and GRU state. It starts each map with cleared memory. The overhead demo trail is generated by the replay viewer.
4. **Is privileged information allowed?** The rules permit training scaffolding. Privileged engine measurements feed training rewards and the value head. The scorer owns the standard engine and wrapper. The exported policy chooses actions using its trained parameters.
5. **Why restrict the button combinations?** The 20-combo repertoire includes useful simultaneous buttons and avoids many conflicting presses. It narrows the action space and also limits the combinations the network can express.
6. **What do the masks do?** USE and NEXT WEAPON need a release between presses. The optional pistol mask releases ATTACK for one decision after an attack while the pistol is selected, using the weapon observation and previous action. The network still chooses among the available combos.
7. **Does it fit the time budget and load from a fresh clone?** The recorded local validator run for r11_1m exited `two_rooms` at 1.6 ms p50 and 10.8 ms p99. The safety branch passed validation from a clean clone with LFS weights. Confirm the exact final commit, LFS object and validation for that commit before quoting readiness. The official action allowance is an aggregate map budget. [Latest status](../STATUS.md), [contract](EVALUATION.md)

### Model and reinforcement learning · Prahlad

8. **Why is DOOM a POMDP?** The full engine state determines the next-state distribution with the action. The actor sees local observations. Identical-looking views can call for different actions depending on which rooms or locks it saw before.
9. **What proves memory helps?** Wiping the r9_b hidden state each decision with weights and conditions fixed cost 90 real-suite points per pass, 95% CI [−145, −39]. That shows carried state helped this checkpoint. We did not identify what it stored.
10. **Why a circular convolution over rays?** The rays wrap around the player. Circular padding keeps the last and first rays adjacent so an opening across that seam stays contiguous. The encoder keeps directional information for turn decisions.
11. **What makes DeepSets permutation invariant?** Apply the same MLP to every valid entity and take masked max and mean. Those reductions give the same result in any slot order.
12. **Why PPO, and what clips?** Advantage estimates tell us which taken actions beat the baseline. PPO clips the incentive to change their probability ratios too far from the behavior policy. Entropy encourages alternative actions, and the value loss trains the baseline.
13. **What are gamma and lambda, and what about timeouts?** Gamma 0.995 discounts later reward. Lambda 0.95 sets how much the advantage trace uses later residuals. An engine timeout ends the return. A rollout that cuts off during an active episode bootstraps from the next critic value.
14. **How do you train a recurrent policy in batches?** Save the GRU state at the start of each 32-step chunk. Shuffle the chunks, unroll each in time, and reset individual streams at episode boundaries. Backpropagate within chunks and ignore padded steps.
15. **What is asymmetric about the critic?** It sees the GRU output plus health, keys, time and coverage from the training environment. Context can make the expected-return baseline more accurate and reduce variance. The actor head takes the GRU output and the export omits the critic.

### Training design and experiments · Sanskar and Prahlad

16. **Why pay for sectors and cells?** Unique sectors track the scorer’s exploration metric. New sectors give +1, and new cells give +0.02 for more local progress. Reentering a visited sector earns no further novelty.
17. **Why generate maps and randomize starts?** Door and key arrangements vary across generated layouts, and real maps preserve variety in hand-built layouts. Random starts expose later rooms during training. Benchmark maps use standard starts, and their maps and generated WAD seeds are held out from training.
18. **Why reduce monster density?** Full-density training often died before it explored enough to learn. Generated spawn density was cut to 0.35, with 40% real maps on fresh draws. The task still contains combat and long dependency chains.
19. **Did imitation learning fail?** The early teacher-assisted runs transferred poorly. Some teacher USE labels were masked for the student and created huge losses. The fix skips impossible labels. Early results leave corrected DAgger open. Check whether the corrected arm has a paired result.
20. **What did geodesic shaping test?** It rewarded movement toward key, lock and exit on generated maps. The r12 configuration lost 91 [−151, −30] on fresh paired real seeds. The run also changed the map mix. The code uses the successor’s goal for both endpoints, so the clean telescoping theorem does not directly apply.
21. **What helped in polish, and why stop?** One million lower-rate decisions at learning rate 1e−4 and entropy 0.002→0.001 gained 73 [+14, +134]. Smaller updates and a more concentrated policy may help refine behavior. The 2M snapshot was −29 [−71, +21] on a later panel, so extra steps had no established gain.
22. **Why did you leave out RGB?** RGB looked promising in an early test. A later paired RGB run gave −10 [−59, +37], and the sensor-only r11_1m remained ahead. Pixels could help with exit and key cues if trained with targeted labels.
23. **How did you use the compute you had?** We overlapped CPU rollouts with learner updates, reused environments and saved checkpoints less often. Independent Mac, Codespaces, Kaggle and AWS runs expanded the set of variants. A supervisor resumed interrupted workers, and GitHub Actions compared candidates on the same benchmark.

### Evidence and selection · Sanskar

24. **What does a score per pass mean?** Sum proxy scores over 13 held-out real maps for one play seed and average those totals across seeds. Official maps and weights are hidden. Current score to quote **≈470–490** for r11_1m across two fresh panels.
25. **How do you compare two candidates fairly?** Use matching map identity, WAD hash, play seed and tick cap. Compute candidate-minus-incumbent differences by seed. Bootstrap the seed-level differences to estimate uncertainty in the paired mean.
26. **What do the two kinds of error bars mean?** The progression chart shows population SD across seed totals. The forest plot shows 95% bootstrap intervals for mean paired effects. Both describe the fixed suite.
27. **How do you avoid picking a lucky snapshot?** Screen separately, compare on a fresh paired panel and confirm on another fresh one. The latest plan uses 5000-series screening and 6000–6009 and 8000–8009 for confirmation. A replacement needs a positive lower CI bound on both paired panels. Verify which panels actually finished and which configuration cleared them.
28. **How much did it improve from the baseline?** Random and v0 scored −16.8 and 58.4 per local pass. r11_1m scored 492.5 and 468.1 on two later GHA panels. Those are historical levels on different seed sets. For a matched improvement quote the +73 polish comparison.

### Demo, limitations and next step · Prudhvi and Prahlad

29. **Is the replay representative?** The reel shows a selected real-map exit, a generated key pickup that times out before unlocking and a combat death. Use it to see behavior and failure. Use the paired suite to estimate typical performance.
30. **What remains hardest, and what would you build next?** Converting a pickup into a matching unlock and then an exit. Train a visual detector with auxiliary labels, episodic memory for observed locks and a short key-to-lock-to-exit curriculum. Measure each transition on fresh maps.

[Theory guide](THEORY.md) · [Desk Q&A](QA_PREP.md) · [Handoff](HANDOFF.md) · [Paired results](../results/gha/)

## Rehearsal checklist

- [ ] Confirm the actual checkpoint, temperature, mask, commit and validated score in the handoff card. Have Prudhvi identify the commit on `main` and confirm the LFS object resolves. Keep the backup branch and current candidate clearly labeled.
- [ ] Update every item after the selection decision. Keep the static r11_1m results, memory ablation and historical figure labels intact. If a winner changes, check its architecture and record it or introduce the reel as a historical example.
- [ ] Rebuild the deck with `python3 docs/deck/build_deck.py`. Open the PDF offline and confirm it has 12 slides. Keep the speaker notes, brief, forest plot and replay within reach.
- [ ] Run both timed talks once with handoffs and once with questions interrupting. Ask each person to explain PPO clipping, what the actor sees and why the shaping claim is qualified.
- [ ] Practice reading the same forest row aloud as a point estimate and interval. Use “proxy points per pass” and say the checkpoint before quoting a number.
- [ ] Verify the prepared live command, local assets and video playback from both machines, including the projector connection. Copy the deck, reel and candidate ahead of time so the demo can run offline.
- [ ] Practice forcing a demo failure and switching to the local video without stopping the presentation.

## Live demo and fallback

On the demo machine open a terminal at the timed run’s repo root. Confirm the agent directory matches the checkpoint you introduce. Here is the command for the documented r11_1m build. For a morning replacement change the agent path to the validated export.

```sh
nice -n 10 .venv/bin/python training/record.py --agent candidates/r11_1m \
  --maps my_way_home --seed 5 --speed 3 --scale 1.0 --max-steps 525 \
  --out /tmp/doom-desk-live.mp4
open /tmp/doom-desk-live.mp4
```

**If live fails or runs long**, Prudhvi switches to [the local demo reel](../replays/demo/demo_reel.mp4) and says, “Here’s a recorded run from r11_1m. I'll show the exit first, then where it still struggles.” The reel lasts 49 seconds. Show the opening exit, the tier-3 key pickup and timeout, and the combat death. If the fresh rollout fails in-game, describe what happened and show the reel as a comparison.

**If the primary machine fails**, the friend’s laptop is the backup. Before judging, Prudhvi verifies the local `sanskar` branch and LFS weights, copies the deck and reel, and stages the recorder plus map and candidate assets from the working repo. The branch carries the backup agent. The local bundle supplies the replay and evaluation assets. If the backup branch and morning candidate differ, introduce the checkpoint that is actually running. Sanskar keeps speaking through the switch using the paired results and the key-to-exit gap.
