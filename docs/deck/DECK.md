# Can It Play DOOM?

## Can It Play DOOM?

Yugaantar DevForge · Track 1

**A neural agent that explores unfamiliar maps and learns what to remember.**

Sanskar · Prahlad · Prudhvi

### Speaker notes

Sanskar. “We trained an agent to explore unfamiliar DOOM levels. Training could see the whole game state. The player we submit has to act from local observations and its learned memory.” Start with the problem of walking away from a lock and later finding its key. For the short talk, move straight to the task.

## Progress through unseen maps

- **Round 1** · Automated scoring on 6 hidden maps. The top 10 per track advance.
- **Offline rounds** · Judges assess theory, clarity and decisions. The top 2 per track advance to the finals.
- **Agent constraints** · Official ViZDoom observations, learned decisions and a one-thread CPU target.

### Speaker notes

Sanskar. Explain that the hidden tiers range from combat and room exploration to multi-stage key and lock routes. The score rewards exits, progression, exploration and combat, with penalties for damage and death. The time allowance is aggregate per map and scales with its decision cap at 40 ms per decision. Our offline evidence comes from our own proxy. Round structure follows the team's event briefing. Technical constraints are in [the handoff](../HANDOFF.md) and [evaluation contract](../EVALUATION.md).

## Cheat in training, play fair at test

<div class="columns"><div><h3>Training sees more</h3><p>Engine state measures coverage and progress.</p><p>A privileged critic estimates future reward.</p><p>Random starts expose later rooms.</p></div><div><h3>The actor plays from spawn</h3><p>Official rays, visible entities and vitals.</p><p>Its previous action and learned memory.</p><p>Trained logits choose among valid moves.</p></div></div>

### Speaker notes

Prudhvi. “Cheat” is shorthand for explicitly allowed training instrumentation. Show the boundary: standard scorer, standard wrapper, standard starts. Privileged values enter the training value head after the shared GRU, and export removes that head and any auxiliary head. The release mask constrains available buttons. The network chooses among them. Mention the pistol mask as an optional test variant. [Rules](../RULES.md), [export](../../training/export.py)

## The recurrent policy

<div class="architecture"><div class="flow"><div><strong>Local observations</strong><p>64 rays<br>Visible entities<br>Vitals + previous action</p></div><span aria-hidden="true">→</span><div><strong>Encoders</strong><p>Circular convolution<br>DeepSets pooling<br>Feature fusion</p></div><span aria-hidden="true">→</span><div><strong>GRU</strong><p>256 units<br>State carries forward<br>Reset at spawn</p></div><span aria-hidden="true">→</span><div><strong>Actor</strong><p>20 button combos<br>Release mask<br>Sample a move</p></div></div><div class="critic"><b>Training branch</b><span>GRU output + privileged state → value estimate for PPO</span></div></div>

### Speaker notes

Prahlad. Rays wrap around behind the player. Entities get a shared encoder and unordered max/mean pooling. Show where time enters: the GRU combines this step's features with its previous state. The actor receives key flags from vitals. A remembered lock is a motivating example, since we did not probe what individual units store. The architecture shown is the evaluated sensor-only lineage. Check the final export if the morning winner changes. [Handoff](../HANDOFF.md), [model](../../training/model.py)

## Real and generated training maps

<div class="split">

- **24 real + 600 generated maps**
- **40% real** on fresh map draws
- **0.35** generated monster density
- Roll out → estimate advantage → update with PPO

![Experiment timeline through r11_1m](../figures/experiment_timeline.png)

</div>

### Speaker notes

Sanskar opens, Prahlad explains the update. The generator gives four tiers, from simple rooms and combat to key and lock dependencies. Training samples from the mix. The team lowered density after early agents died before exploring. An easier mix made more progress states available. Explain the feedback loop: collect rolls, estimate which actions beat expectation with GAE, update with the clipped PPO objective. Teacher labels were an experiment, with the USE-mask bug limiting the early conclusions. [Handoff](../HANDOFF.md), [PPO](../../training/ppo.py)

## More experience within the deadline

- **Overlap collection and learning.** CPU workers keep stepping while the learner updates.
- **Resume from checkpoints.** The supervisor restarts interrupted jobs from the latest save.
- **Run independent continuations.** The Mac, Codespaces, Kaggle and AWS explore seeds and ideas. GitHub Actions evaluates on a shared suite.

### Speaker notes

Sanskar. Engine stepping and observation collection took most of the time. The work overlapped with a one-iteration policy lag, and the PPO denominator used the stored behavior log probability. The fleet ran independent trials, with periodic snapshots and a common comparison. Cite the memo if asked about instance counts or spend, which can change. [Latest status](../../STATUS.md), [handoff](../HANDOFF.md)

## A comparison starts with matched seeds

- A **pass** sums proxy points over 13 held-out real maps.
- Match the map, WAD hash, play seed and tick cap. Bootstrap the differences between paired pass totals.
- **Morning selection** · Screen on AWS → compare on fresh seeds → recheck finalists on another fresh panel.

### Speaker notes

Sanskar. Pairing holds the episode conditions fixed. A 95% bootstrap interval uses paired seed differences. Replay seeds measure fragility to a different playthrough of this suite. Separate generated WADs add a layout test. The latest scripts use 5000-series seeds for screening, 6000–6009 for the first paired GitHub Actions panel and 8000–8009 for confirmation. Promotion needs a positive lower bound on both paired panels for the same configuration. Present it as the selection plan until results land. [Latest status](../../STATUS.md), [morning scripts](../../training/morning.sh), [finalist recheck](../../training/morning_round2.sh)

## Held-out real-map progression

![Mean proxy score by checkpoint with population standard deviations](../figures/progression.png)

**r11_1m** · **≈470–490 proxy points per pass** on two fresh seed panels

### Speaker notes

Sanskar. A pass covers 13 held-out real maps. Random scored −16.8 and v0 scored 58.4 per pass on the local seed panel. The two r11_1m bars are 492.5 and 468.1 on separate GHA panels. Bar whiskers show population SD. The seed sets differ across stages, so attribute the polish gain using the next slide. Before judging, replace the marked line with the validated decision and matching evidence. Historical bars can stay with their original labels. [Status](../../STATUS.md), [polish panel](../../results/gha/45855432544/), [recheck panel](../../results/gha/45858053768/)

## What changed held-out performance?

![Paired score differences and 95% bootstrap intervals](../figures/paired_differences.png)

### Speaker notes

Prahlad explains the ablation, Sanskar explains the training decisions. Read each estimate as first candidate minus second. Wiping r9_b memory cost 90 [−145, −39]. Lower-rate PPO continuation gained 73 [+14, +134]. Longer polish had an inconclusive −29 [−71, +21]. The r12 shaping configuration lost 91 [−151, −30]. The shaping comparison changed more than distance reward, and implementation details weaken a direct telescoping argument. Treat the small PLR result as exploratory. [Memory panel](../../results/gha/45852700753/), [polish panel](../../results/gha/45855432544/), [shaping panel](../../results/gha/45858053768/)

## Live demo · My Way Home

**A fresh rollout begins at spawn.**

- Watch how the agent moves through rooms, handles doors and reacts to combat.
- The first-person view and overhead trail are for spectators.
- Replay backup · a real-map exit, a key pickup without an unlock, and a combat death.

### Speaker notes

Prudhvi runs the prepared recorder command from [the team plan](../TEAM_PLAN.md). Identify the loaded checkpoint out loud. Describe the actual outcome. If the engine or video is slow, open the local [demo reel](../../replays/demo/demo_reel.mp4) immediately and identify it as a recorded r11_1m run. For the short talk, use only the opening exit excerpt. The reel is illustrative and the paired benchmark estimates performance.

## From key pickup to exit

**r11_1m averaged 1.8–1.9 exits per 13-map pass. Both real panels had zero keys and unlocks.**

- Train an RGB exit and key detector with auxiliary labels.
- Learn episodic memory for returning to a matching lock.
- Practice key → lock → exit as a short curriculum, then extend the routes.

### Speaker notes

Prahlad. These are historical r11_1m results. If a new model wins, label this as the baseline and use its own counts if available. Show the observed failure: acquiring a key can still end in timeout. Measure pickup, unlock after pickup and exit after unlock separately. The official maps and weights are hidden. [Real panels](../../results/gha/), [handoff](../HANDOFF.md)

## Thank you

**Questions?**

### Speaker notes

Sanskar invites questions and routes them. Prahlad handles model and RL theory. Prudhvi handles inference, the demo, repository and rules. Sanskar handles build story, training pipeline, evaluation and decisions. Lead each answer with the direct result or design choice. Add the test or caveat if it changes the interpretation. [Q&A](../TEAM_PLAN.md)
