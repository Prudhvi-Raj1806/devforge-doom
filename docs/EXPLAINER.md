# How our agent works (plain English)

One line: **cheat during training, play fair at test.** In training we use everything the engine knows: exact position, the map layout and a scripted teacher. The submitted agent is `f_cs_rgb`. It reads the official observations and picks every action with a neural network.

## 1. The agent (`submission/agent.py`, model in `training/model.py`)
- **Rays → circular 1-D convolution.** The 64 rays cover 360°, so ray 63 sits next to ray 0. A circular conv "wraps around" so walls and doors behind you are treated like walls in front. Each ray gives distance, 1−distance and a one-hot of what it hit (wall/door/locked door/enemy/item).
- **Entities → DeepSets.** Up to 32 visible things, in any number. The same small MLP runs on each one: position as sin/cos, distance, relative velocity and type. Then masked **max + mean pooling**, so the result doesn't depend on entity order or count.
- **Vitals + previous action.** Health, armor, ammo, keys and velocity, scaled to about [0,1]. The previous action is one-hot encoded so the network knows what it just did.
- **RGB → small CNN.** The 60×80 screen exposes exit switches and keycard colours. The visual features join the other inputs before the GRU.
- **GRU memory (256).** Carries information between decisions, e.g. "I saw a red locked door back there". Reset at the start of every map.
- **Action head.** Picks one of 20 button *combos* (e.g. forward+turn-left, strafe+attack, use). The mask stops USE being held two steps in a row, because USE only fires on the button-down edge. At test time we **sample with temperature 0.8** instead of always taking the top action, which breaks loops where the agent repeats the same move.
- **Rule check.** No if/else decides actions and there's no pathfinding and no aimbot. Every action comes from the network's output. The official one-thread time budget is 40 ms times the map’s decision cap.

## 2. Training maps
- **Real maps.** 24 Freedoom2 levels (MAP06, 08, 09, 11–14, 16–32). With probability 0.5 the player is teleported to a random walkable spot (training-only cheat), so one map gives many different starts.
- **Generated maps (`training/gen/`).** Our own UDMF generator builds rooms, corridors, height steps, doors, keycards, locked doors, walk-over and switch exits, monsters and pickups, in 4 tiers matching the eval tiers. `verify.py` proves in the engine that doors open, locks need the key and exits fire: 20/20 maps pass.
- **Monster density knob.** At full density even our privileged teacher died on every tier-4 map. That isn't a fair curriculum, so the training corpus uses 35% density.

## 3. The teacher (`training/teacher.py`, training only)
A scripted player that knows its true position and the map's walkable grid, but uses **fog of war**: it only goes after keys, doors and exits it has already *seen*, otherwise it walks to the nearest unexplored frontier. It handles combat (face and shoot), door USE timing and getting unstuck. Fog of war matters because an all-seeing teacher shows moves the student can't copy, since the student can't see through walls (the "imitation gap").

## 4. Learning (`training/ppo.py`)
- **PPO, written by us.** The agent plays, and we compute how much better each action was than expected (the *advantage*, via GAE). We nudge the network toward better actions, but **clip** the step so one update can't wreck the policy.
- **Recurrent training.** Experience is cut into 32-step chunks. Each chunk stores the GRU state it started with.
- **Asymmetric critic.** The value network ("how good is this situation?") also gets privileged numbers: time left and how much of the map has been seen. It's used only for training. The actor never sees them, so the submitted agent stays fair.
- **DAgger term.** On generated maps the teacher says what it *would* do in the state the student actually reached. We add a cross-entropy loss toward that label, weight annealed 1.0 → 0.05. Labels come from the student's own states, so it also learns how to recover from its own mistakes.
- **Reward shaping (training only).** New sector +1, new 64-unit cell +0.02, key +3, door +1, locked door +3, exit +15, kill +1, damage −0.02/HP, death −5, −0.001 per step. These are built to track what the hidden scorer rewards.

## 5. How we know it works (`training/benchmark.py`, `training/scoring.py`)
- **Held-out maps, never trained on.** Freedoom2 MAP01/02/03/04/05/07/10/15, four ViZDoom scenarios, the template map and generated maps from separate seeds.
- **Proxy scorer.** Exit, keys, doors, locks, unique sectors (point-in-polygon on the real sector shapes), kills, damage and death. The real weights are hidden, so we compare each component, not just the total.
- **Final comparison.** Across two fresh paired panels, `f_cs_rgb` gained about 495 and 377 weighted points over fallback `r11_1m`. Generated tiers drove the gains. On the AWS recheck the two policies scored 490 and 474 on real maps. [Selection details](HANDOFF.md)
- **Replays (`training/record.py`).** A timelapse video showing the first-person view, a top-down trail and live stats.
