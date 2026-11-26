# Can It Play DOOM? Theory guide

The agent learns to explore unfamiliar maps from local observations, with a recurrent state that carries information forward. During training, we can measure progress with engine state and use that information to estimate returns. At evaluation, the exported actor needs only official observations, its previous action and its learned state. The measured effects below are historical comparisons. The checkpoint presented on judging day is **r11_1m** at temperature **0.8** as of this draft.

## Why this is a POMDP

Imagine seeing a red lock, walking away and finding its key. The key flag now tells you what you own. To decide where to go, you also need information from earlier in the episode. A corridor can look the same whether you have just entered it or have already searched the rooms beyond it. That ambiguity matters for exploration and for returning to a lock.

In a partially observable Markov decision process, the engine state `s_t` includes position, map geometry, enemies, inventory and other facts needed to predict the next state given the action. The actor receives an observation `o_t` that reveals only part of that state. In principle a policy can act on the full history `H_t = (o_0, a_0, …, o_t)`, or on a belief about the hidden state inferred from that history. Our GRU learns a compact summary:

```text
h_t = GRU(encode(o_t, a_(t−1)), h_(t−1))
a_t ~ policy(· | h_t, action mask)
```

The GRU gates how much old information to retain and how much to replace with new evidence. The actor has 256 recurrent units, reset at each episode. We can hypothesize that the state tracks useful history such as direction of travel or a recently seen door. The experiment measures the value of carrying state, without identifying what it encodes.

**Ablation.** Keep the trained `r9_b` weights and benchmark conditions fixed. Zero the hidden state before each decision, leaving the current observation and previous-action input available. On fresh seeds 2000–2004, the real-suite mean fell from about 496 to 406 points per pass. The paired effect of wiping memory was **−90 [−145, −39]**, a 95% bootstrap interval. This is direct evidence that this checkpoint uses carried state. A separately trained feed-forward policy would answer a different question about the value of recurrence as an architecture choice. [Paired runs](../results/gha/45852700753/)

## How the actor reads the room

The ray encoder sees 64 distance and hit-type rays around the player, covering 360°. Each ray contributes distance, one minus distance and a one-hot hit type. An opening that crosses the boundary between the last and first ray is still one opening. Circular padding gives a convolutional filter the same wrapped neighborhood there as it sees elsewhere. Shared local filters can detect patterns such as wall edges and gaps. The flattened features retain bearing relative to the player, which is useful for choosing a turn.

The entity list is a set. Its slot order should have no effect. A shared MLP `f` encodes each valid entity, then the network concatenates `max_i f(e_i)` and `mean_i f(e_i)`. These reductions give the same result under any permutation of the valid slots. Max can preserve a strong cue, and mean summarizes the visible group. Masked slots contribute no features, and the mean denominator is clamped for empty scenes. Pooling compresses the set and can discard relationships between individual objects. The ray and entity embeddings, normalized vitals and previous action are fused before the GRU. [Model](../training/model.py)

## Actions and release masks

The policy chooses from 20 fixed combinations of the nine allowed buttons. Examples include forward with a turn, strafing with fire, and forward with USE. This gives PPO a categorical distribution over useful moves and avoids spending samples on opposing button presses. Each choice is held for four engine tics. The repertoire also limits which button patterns the actor can express.

USE triggers on a press edge. Pressing it continuously can waste decisions at a door. We block combinations that repeat USE immediately after USE. NEXT WEAPON has the same release constraint. The model then samples among the remaining combinations. A separate **optional pistol refire mask** reads the equipped-weapon field and the previous action. With the pistol selected after ATTACK, it masks all ATTACK combinations for the next decision so the button releases, targeting the spread associated with continuous pistol fire. This can trade fire rate for accuracy. Mask-off parity was 107/107 decisions, a regression check for the export switch. Any claim about mask-on benefit or use in the final actor needs morning evidence. [Model](../training/model.py), [export](../training/export.py), [status](../STATUS.md)

## PPO, from policy gradient to clipped updates

A rollout tells us which moves the actor took and what happened later. When a move leads to an outcome better than expected from that situation, raise its probability. When it leads to a worse outcome, lower it. The policy-gradient estimate uses the score function `∇ log πθ(a_t | H_t)`, weighted by an estimate of the action's advantage. A return alone gives a noisy signal because easy and hard situations tend to have very different returns. Subtracting a value baseline puts the question on a common footing: how much better was this move than the expected outcome here?

We reuse collected moves for several gradient passes. Let `ρ = exp(log πθ(a_t | H_t) − log πbehavior(a_t | H_t))`. The denominator is the stored log probability under the policy that actually acted. The unclipped surrogate is `ρ A`. PPO maximizes the mean of:

```text
min(ρ A, clamp(ρ, 1 − ε, 1 + ε) A)
```

With positive advantage, increasing the ratio above the upper clip produces no more gain in the surrogate. With negative advantage, the lower clip likewise removes the incentive to push the ratio further down. Changes in the unfavorable direction still incur a penalty. This discourages large changes driven by a small batch. It leaves room for some ratios and the overall KL divergence to move outside the nominal clip range. Gradient norm clipping is a separate safeguard applied to the optimizer step.

In code the learner minimizes the negative clipped surrogate plus `0.5 × MSE(value, value_target)` minus the entropy coefficient times policy entropy. The value loss trains the baseline. The entropy term favors keeping some probability on alternative moves, useful when the actor has yet to discover a productive route. Advantages are standardized over the collected chunks. The code uses Adam with default learning rate **3e−4**, clip **0.2** (ratio bounds **0.8–1.2**), gradient norm cap **0.5**, **three** passes per batch and minibatches of **12** chunks. The default initial entropy coefficient is **0.01**. It can anneal linearly to a run-specific endpoint. Rollouts are up to **512 decisions per worker**, with **32-step** recurrent chunks. The polish settings are given below. [PPO update and CLI defaults](../training/ppo.py)

## GAE and episode boundaries

The critic supplies a short-term estimate that lets the actor learn before a full route succeeds. One temporal-difference residual asks whether the reward now plus the value of the next situation came in above or below expectation. Generalized advantage estimation accumulates a discounted sequence of these residuals:

```text
c_t = γ × indicator(episode continues)
δ_t = r_t + c_t V_(t+1) − V_t
A_t = δ_t + c_t λ A_(t+1)
value_target_t = V_t + A_t
```

The training code uses **γ = 0.995** and **λ = 0.95**. Gamma discounts future rewards in the objective. Lower gamma makes delayed progress count less. Lambda controls the trace length for the estimator. A lower lambda uses the critic more heavily, which can reduce variance at the cost of more bias when values are inaccurate. A higher lambda includes more realized outcomes and usually raises variance.

The decision budget is part of our task. Exit, death and the engine's time-limit truncation all set `done` and stop both value bootstrapping and the GAE trace. This avoids assigning value from a reset map to a timed-out episode. When collection ends mid-episode, PPO does bootstrap from the critic at the next observation. The rollout boundary is a data collection boundary, and the episode can continue. [GAE implementation](../training/ppo.py)

## Recurrent PPO and the asymmetric critic

Randomly shuffling individual observations would break temporal context. We compute GAE on each rollout before cutting it into sequences. The collector saves the hidden state at each chunk start. The learner shuffles chunks, unrolls the GRU in time from the saved state and backpropagates within each 32-step sequence. Episode-start flags reset the appropriate streams inside chunks. Valid-step masks exclude padding in the last short chunks. Stored starting state lets later chunks use earlier history, while truncated backpropagation bounds memory and compute. The stored state was built with collection weights, so this is an approximation as the learner changes the parameters.

The actor and critic share the observation encoder and GRU. The critic also takes remaining time, engine-derived health and key flags, and sector and cell coverage. Health and keys have observation counterparts. Time and coverage add context for situations that look alike but have different remaining opportunities. A baseline conditioned on information available before the action can be subtracted without adding a policy-gradient term for the baseline when advantages are treated as fixed during the actor update. A better baseline can reduce variance, though the measured advantage still depends on critic accuracy. The value loss can improve the shared representation during training. The privileged inputs enter the value head after the GRU, and export drops the value and optional auxiliary heads. The rules allow training instrumentation, and the scorer runs the standard wrapper at evaluation. [Collector and learner](../training/ppo.py), [actor export](../training/export.py), [rules](RULES.md)

## Rewards and the shaping experiment

An exit is sparse feedback. New sectors give credit for exploration before the agent learns to finish a level. The episode tracker uses engine position and sector polygons to identify first visits. The training reward gives **+1 per new sector** and **+0.02 per new 64-unit cell**, counted once per episode. Sector novelty mirrors the scorer's unique-sector metric. Cells give a little feedback inside a large sector. The rest of the base reward is key **+3**, ordinary door **+1**, lock **+3**, exit **+15**, kill **+1**, damage **−0.02 per HP**, death **−5** and time **−0.001 per decision**. These terms approximate useful behavior without claiming to recover the official weights. Training can still produce exploration and combat that seldom lead to an exit. [Training reward](HANDOFF.md), [event tracker and proxy](../training/scoring.py)

Ng, Harada and Russell's 1999 result explains when an extra progress signal preserves the optimal policy. With a fixed potential `Φ(s)`, add `γΦ(s') − Φ(s)` to each transition, with the same discount as the return. Across a trajectory these differences telescope to `−Φ(s_0) + γ^T Φ(s_T)`. If the terminal contribution vanishes, or in the infinite discounted case with bounded potential, the change from a given start is independent of actions. The theorem concerns the optimal policy of that objective. It says nothing about convergence speed or held-out score under finite PPO training. [Original paper](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

Our experiment used shortest-path distance on generated-map walkability grids, with goals progressing from missing key to unopened lock to exit. The implementation uses the **successor's** goal and lock topology to score both positions, skips unreachable lookups and has no explicit terminal-potential correction. When the goal or topology changes, the old-state term can differ from evaluating a single state potential on the old state. Thus the telescoping guarantee does not apply directly to that implementation. Privileged guidance may also pay for moves whose purpose is invisible to the actor. This is a hypothesis about transfer. The held-out test compared trained candidates, including a training-map mix change in the shaping experiment. The r12 candidate scored **−91 [−151, −30]** versus `r11_1m` on seeds 4000–4009. The Codespaces shaping candidate scored **−105 [−185, −13]**. We dropped the tested configurations. Neither comparison isolates a single cause. [Implementation](../training/ppo.py), [handoff](HANDOFF.md), [paired runs](../results/gha/45858053768/)

## Domain randomization and imitation

The generator varies room and corridor layouts, doors, keys, monsters, pickups and exit mechanics. Its four tiers cover increasing dependencies and difficulty. This is domain randomization: the policy sees different arrangements of recurring mechanics, so behavior that works across those draws is more likely to transfer to an unseen layout. We mixed 600 generated maps and 24 real Freedoom2 levels, with a 40% real probability on fresh map draws. We reduced generated monster density to 0.35 after full-density play yielded short, low-coverage episodes. Training-only random starts exposed later rooms. Held-out evaluations use standard starts and separate generated WAD seeds. We use “zero-shot” for play with fixed weights on unseen maps, while the local validation suite itself informs model selection. [Handoff](HANDOFF.md), [generator](../training/gen/)

Behavior cloning learns to predict a teacher's actions. Static demonstrations can leave the student unprepared for states it reaches after its own mistakes. Our DAgger-style variant queries a fog-of-war teacher on student-visited generated states. The teacher can use a walkability grid and precise pose to reach observed goals or unexplored frontiers. The student still executes its own sampled action. We add an annealed cross-entropy term on the teacher label, mapped to the nearest supported combination. This preserves behavior-policy rollout collection for the PPO term. A historical bug retained labels for combinations forbidden by the student's release mask. Those actions had negligible probability, producing huge negative log-likelihood. The fix drops forbidden labels. The early imitation arms transferred poorly, with that bug and different training budgets limiting the causal claim. [Approach](APPROACH.md), [collector and loss](../training/ppo.py)

## Polish, statistics and checkpoint choice

Polish continued `r9_b` for **1M** decisions at Adam learning rate **1e−4**, with entropy annealed from **0.002 to 0.001**. A smaller learning rate can refine an existing policy with smaller parameter changes. Lower entropy pressure lets the policy concentrate on actions it has learned to prefer. Fine-tuning also added experience, so the comparison cannot separate those effects. On paired seeds 3000–3009, the polished policy scored **492.5** vs **419.4**, or **+73 [+14, +134]**. The **2M** polish snapshot lost **29 [−71, +21]** on the later matched panel. Longer training may shift behavior away from what generalizes, and the interval includes no change. The earlier snapshot had the stronger evidence for selection. [Polish panel](../results/gha/45855432544/), [later panel](../results/gha/45858053768/), [handoff](HANDOFF.md)

For each seed, sum the proxy scores over the **13** fixed real maps. Subtract the incumbent pass total from the candidate total at the same seed, matching map identity, WAD hash and tick cap. Pairing controls for test conditions shared by both agents. Resample these seed-level differences with replacement, recompute their mean and use the percentile endpoints for a **95%** bootstrap interval. Population SD across raw totals describes run-to-run spread. The paired interval addresses uncertainty about the mean difference on this fixed suite. Neither measures uncertainty across unseen organizer maps, and the memory panel has only five seeds.

The winner's curse occurs when the highest measured score among many candidates reflects favorable noise as well as skill. The planned morning selection uses three seed rounds: AWS screening on the **5000** series, GitHub Actions comparison on **6000–6009**, and a finalist recheck on **8000–8009**. A replacement needs a positive paired lower bound versus `r11_1m` on both GHA panels for the same configuration. A new temperature, ensemble or pistol-mask variant first seen in the recheck needs its own independent confirmation to clear that rule. The separate overnight experiment gate allocates compute. [Latest status](../STATUS.md), [screen and first panel](../training/morning.sh), [finalist recheck](../training/morning_round2.sh)

## Compute engineering

Engine stepping and observation collection dominated wall time. We reused environments and overlapped CPU workers' next rollout with the learner update. This introduces one iteration of policy lag. The stored behavior log probability keeps the ratio tied to the policy that acted, while stale trajectories remain an approximation. Less frequent snapshots reduced disk churn. A supervisor could restart a failed run from its latest checkpoint. The Mac, Codespaces, Kaggle and AWS ran independent continuations and experiment arms, with checkpoints harvested for common evaluation. GitHub Actions ran paired tests. This made it possible to compare snapshots and training ideas within the deadline. [Status](../STATUS.md), [handoff](HANDOFF.md)

## What we would do next

Train an **RGB exit/key detector with auxiliary labels** from engine state and keep those labels in training. Test whether the learned visual features improve exit recognition on unfamiliar textures and switches. Add **key–door episodic memory** that learns to retain and retrieve observed lock cues later in the same episode. Test it by measuring how often the agent returns to the matching lock after picking up a key. Finally, build a **key → lock → exit curriculum**: train each link in short generated episodes, then lengthen routes and mix them with ordinary maps. Track pickup, unlock and exit conversion on fresh paired tests so we can see which link improves.
