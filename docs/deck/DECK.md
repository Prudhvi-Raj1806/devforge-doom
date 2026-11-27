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

<div class="columns"><div><h3>Training sees more</h3><p>Engine state measures coverage and progress.</p><p>A privileged critic estimates future reward.</p><p>Random starts expose later rooms.</p></div><div><h3>The actor plays from spawn</h3><p>Official rays, entities, vitals and RGB.</p><p>Its previous action and learned memory.</p><p>Trained logits choose among valid moves.</p></div></div>

### Speaker notes

Prudhvi. “Cheat” is shorthand for explicitly allowed training instrumentation. Show the boundary: standard scorer, standard wrapper, standard starts. Privileged values enter the training value head after the shared GRU, and export removes that head and any auxiliary head. The release mask constrains available buttons. The network chooses among them. Mention the pistol mask as an optional test variant. [Rules](../RULES.md), [export](../../training/export.py)

## The recurrent policy

<div class="architecture"><div class="flow"><div><strong>Local observations</strong><p>64 rays<br>Visible entities<br>60×80 RGB<br>Vitals + previous action</p></div><span aria-hidden="true">→</span><div><strong>Encoders</strong><p>Circular convolution<br>DeepSets pooling<br>Small RGB CNN<br>Feature fusion</p></div><span aria-hidden="true">→</span><div><strong>GRU</strong><p>256 units<br>State carries forward<br>Reset at spawn</p></div><span aria-hidden="true">→</span><div><strong>Actor</strong><p>20 button combos<br>Release mask<br>Sample a move</p></div></div><div class="critic"><b>Training branch</b><span>GRU output + privileged state → value estimate for PPO</span></div></div>

### Speaker notes

Prahlad. Rays wrap around behind the player. Entities get a shared encoder and unordered max/mean pooling. Show where time enters: the GRU combines this step's features with its previous state. The actor receives key flags from vitals. A remembered lock is a motivating example, since we did not probe what individual units store. The final f_cs_rgb adds a small CNN over 60×80 RGB. We zero-widened the fusion layer of non-RGB PPO (r4 → r7_rgb → r8_rgb, r8_a lineage), then continued for about 10 hours on doom2 with mixed maps, --use-rgb, learning rate 3e-4 and entropy 0.005→0.002. The checkpoint was harvested at 05:20 after roughly 8M more steps on the RGB branch and samples at temperature 0.8. Pixels expose exit switches and keycard colours. [Handoff](../HANDOFF.md), [model](../../training/model.py)

## Real and generated training maps

<div class="split">

- **24 real + 600 generated maps**
- **40% real** on fresh map draws
- **0.35** generated monster density
- Roll out → estimate advantage → update with PPO
- Timeline through r11_1m. Overnight f_cs_rgb won the final screen.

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
- **AWS screen** · f_cs_rgb ranked 1st of 228 (1924 weighted vs. 1491).
- **Fresh paired rounds** · Weighted gains of +494.6 [+353, +635] and +376.8 [+220, +573], with paired 95% confidence intervals.

### Speaker notes

Sanskar. The 228-candidate AWS screen used three real and two generated seeds and took 7.5 minutes on 34 instances. f_cs_rgb scored 1924 weighted vs. 1491 for r11_1m. The score uses real ×1 and generated tiers 1–4 ×0.5, ×1, ×1.5 and ×2. GHA round one (6100–6109, top 10 plus r11_1m) gave +494.6 [+353, +635] weighted and +77.7 [+20, +142] real. Round two (8000–8009) gave +376.8 [+220, +573] weighted and −39.2 [−105, +30] real. Brackets are 95% paired confidence intervals. The weighted gains were reliable on both fresh panels. Screen runner-up aws_154173_0 lost 74.7 [−133, −11] and 122 [−198, −45] real points on the fresh panels, showing why we retest. [Selection details](../HANDOFF.md)

## Held-out real-map progression

![Mean proxy score by checkpoint with population standard deviations](../figures/progression.png)

**Final model · f_cs_rgb** · AWS real recheck 490 vs. 474 for fallback r11_1m

### Speaker notes

Sanskar. A pass covers 13 held-out real maps. Random scored −16.8 and v0 scored 58.4 per pass on the local seed panel. The two r11_1m bars are 492.5 and 468.1 on separate GHA panels. Bar whiskers show population SD. The seed sets differ across stages, so attribute the polish gain using the next slide. The chart shows historical checkpoints. On the AWS round-two recheck (9000+, nine real seeds and six per generated tier), f_cs_rgb scored 1647 weighted vs. 1274 for r11_1m, which ranked last of 11. Real scores were 490 vs. 474. [Status](../../STATUS.md), [polish panel](../../results/gha/45855432544/), [recheck panel](../../results/gha/45858053768/)

## What changed held-out performance?

![Paired score differences and 95% bootstrap intervals](../figures/paired_differences.png)

**Earlier real-suite comparisons** · Final f_cs_rgb selection uses the weighted panels.

### Speaker notes

Prahlad explains the ablation, Sanskar explains the training decisions. Read each estimate as first candidate minus second. Wiping r9_b memory cost 90 [−145, −39]. Lower-rate PPO continuation gained 73 [+14, +134]. Longer polish had an inconclusive −29 [−71, +21]. The r12 shaping configuration lost 91 [−151, −30]. The shaping comparison changed more than distance reward, and implementation details weaken a direct telescoping argument. Treat the small PLR result as exploratory. [Memory panel](../../results/gha/45852700753/), [polish panel](../../results/gha/45855432544/), [shaping panel](../../results/gha/45858053768/)

## Live demo · My Way Home

**A fresh rollout begins at spawn.**

- Watch how the agent moves through rooms, handles doors and reacts to combat.
- The actor reads RGB. The overhead trail is for spectators.
- Replay backup · a real-map exit, a key pickup without an unlock, and a combat death.

### Speaker notes

Prudhvi runs the prepared recorder command from [the team plan](../TEAM_PLAN.md). Identify the loaded checkpoint out loud. Describe the actual outcome. If the engine or video is slow, open the local [demo reel](../../replays/demo/demo_reel.mp4) immediately and identify it as a recorded r11_1m run. For the short talk, use only the opening exit excerpt. The reel is illustrative and the paired benchmark estimates performance.

## From key pickup to exit

**Fallback r11_1m averaged 1.8–1.9 exits and zero keys or unlocks per real pass.**

- Train an RGB exit and key detector with auxiliary labels.
- Learn episodic memory for returning to a matching lock.
- Practice key → lock → exit as a short curriculum, then extend the routes.

### Speaker notes

Prahlad. These counts are from the historical r11_1m fallback panels. Show the observed failure: acquiring a key can still end in timeout. Measure pickup, unlock after pickup and exit after unlock separately. The official maps and weights are hidden. [Real panels](../../results/gha/), [handoff](../HANDOFF.md)

## Thank you

**Questions?**

### Speaker notes

Sanskar invites questions and routes them. Prahlad handles model and RL theory. Prudhvi handles inference, the demo, repository and rules. Sanskar handles build story, training pipeline, evaluation and decisions. Lead each answer with the direct result or design choice. Add the test or caveat if it changes the interpretation. [Q&A](../TEAM_PLAN.md)
