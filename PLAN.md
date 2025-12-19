# Self-Play Hide-and-Seek (Low-Compute) — Project Plan

## Goal

Build a **small, understandable self-play reinforcement learning demo** that runs on a **MacBook Air M1 (CPU-only)**. The demo will train agents to play a simplified **gridworld hide-and-seek** game:

- **Team Hiders**: 3 agents
- **Team Seekers**: 2 agents
- **Items**: objects that can be carried/placed to help hiding, blocking, or deception (kept simple)

The emphasis is:

- **Clarity over scale** (small environment, simple models)
- **Deterministic + debuggable** (reproducible training)
- **Slow but steady** training (minutes, not days)

---

## Core Idea (What “Self-Play” Means Here)

We train policies by repeatedly playing against:

- **Current opponents** (latest versions)
- **A small pool of past opponents** (to reduce overfitting / cycling)

We’ll start with a baseline algorithm that works on CPU:

- **REINFORCE + baseline** (very simple)
- Upgrade later to **PPO-lite** if needed

---

## Game Design (Environment Spec)

### 1) World

- **Gridworld**: e.g. `9x9` (configurable)
- **Walls**: fixed map (hand-authored) + optional random walls for generalization
- **Fog of war**:
  - Hiders see locally (radius R)
  - Seekers see locally (radius R) but can be slightly larger

### 2) Agents

- **3 hiders** and **2 seekers** move simultaneously each step.
- **Episode length**: e.g. 80–150 steps.

### 3) Actions (Discrete)

Per agent:

- Move: `up, down, left, right, stay` (5)
- Interact: `pickup / drop` (1)

Total: 6 actions. (We can merge interact into contextual behavior later.)

### 4) Items (Simple + Fun)

We keep items minimal so learning is possible on CPU.

Initial item set (choose 2–3):

- **Box**:
  - Can be **picked up** and **dropped**.
  - When dropped, it becomes an obstacle for movement.
- **Decoy token**:
  - When dropped, it produces a “sound” event for a few steps that seekers can sense (a noisy hint).
- **Key + Safe spot** (optional later):
  - Hiders can bring a key to a safe zone to score.

We’ll start with **Box only** to validate the pipeline, then add **Decoy**.

### 5) Win Conditions

Seekers win if they **tag/catch all hiders** before time runs out.
Hiders win if **at least one hider survives** until timeout.

“Catch” rule:

- If a seeker is in the same cell as a hider (or Manhattan distance 1), hider becomes “caught” and is removed.

### 6) Observations (Low-Compute Representation)

We avoid expensive rendering.

Two options (we can start with simplest):

**Option A — Local grid channels (recommended):**

- Each agent observes a `(2R+1)x(2R+1)` patch around itself.
- Channels include:
  - walls
  - boxes
  - teammates
  - opponents (only if visible)
  - “sound” map (for decoys, later)

**Option B — Feature vector (even cheaper):**

- Relative positions to nearest known objects/agents
- Binary flags (carrying box, etc.)

Start with **Option A** because it’s still small and easier to reason about.

---

## Reward Design

Reward shaping needs to be light to avoid weird hacks.

### Seekers (team reward shared)

- `+1.0` per hider caught (team shared)
- `-0.01` per step (encourage speed)

### Hiders (team reward shared)

- `+1.0` if at least one survives to timeout
- `+0.01` per step survived (small)
- Optional: `+0.05` for successfully placing a box that blocks a seeker’s shortest path (later; may be complex)

We will use **team-shared rewards** first. Later we can add individual shaping.

---

## RL / Self-Play Training Approach

### Phase 1 — Baseline (fast to implement)

- Multi-agent but trained as **parameter-shared** per team:
  - One policy for all hiders (same network, different observations)
  - One policy for all seekers
- Algorithm: **REINFORCE + value baseline** (actor-critic style but minimal)
- Rollouts:
  - Collect N episodes
  - Compute returns and advantages
  - Update policies

Why this first:

- Minimal code
- Works on CPU
- Good for verifying environment and self-play loop

### Phase 2 — Stabilize Self-Play

Add:

- **Opponent pool**: keep last K checkpoints for each team
- **Sampling strategy**: 70% latest, 30% from pool
- **Evaluation**: fixed seeds + Elo-ish score estimate

### Phase 3 — PPO-lite (optional)

If REINFORCE is too unstable:

- Use clipped PPO objective
- Keep everything else the same

---

## Tech Stack (uv-friendly)

### Language

- **Python 3.13** (already in your `pyproject.toml`)

### Libraries (lightweight)

- **numpy**: environment state + batching
- **torch**: small neural nets on CPU
- **tqdm**: progress
- **matplotlib**: plots (optional)

Rendering/debug:

- Start with **ASCII rendering in terminal**
- Optional later: `pygame` (but not required)

No heavy frameworks required.

---

## Project Structure (Proposed)

- `main.py`
  - entrypoint / CLI
- `self_play/`
  - `env.py` (gridworld env, step/reset, observation)
  - `rules.py` (catch logic, items)
  - `policies.py` (torch models)
  - `rollout.py` (collect episodes)
  - `train.py` (update loop + checkpointing)
  - `eval.py` (evaluation matches)
  - `utils.py` (seeding, small helpers)
- `runs/` (created at runtime)
  - checkpoints, metrics

---

## Milestones (What We’ll Build, In Order)

### Milestone A — Environment MVP (No Learning)

Deliverables:

- Deterministic `reset(seed=...)`
- `step(actions)` for 5 agents
- ASCII renderer
- Manual/random policies can play an episode

Acceptance:

- You can run `python main.py --play-random` and see episodes.

### Milestone B — Training MVP (REINFORCE)

Deliverables:

- Two policies: `hider_policy`, `seeker_policy`
- Rollout collection
- Policy updates
- Basic metrics: win-rate, episode length, catches

Acceptance:

- Training for ~5–20 minutes shows non-random behavior (even mild).

### Milestone C — Self-Play Opponent Pool

Deliverables:

- Save checkpoints every N updates
- Opponent sampling from pool
- Evaluation script

Acceptance:

- Win-rate improves against older snapshots.

### Milestone D — Add Items (Boxes, then Decoys)

Deliverables:

- Box pickup/drop
- Simple decoy “sound” map (optional)

Acceptance:

- Agents learn to place boxes or use decoys in a measurable way.

---

## Performance Plan (Mac M1, CPU-only)

We control compute with:

- Small grid (`7x7` or `9x9`)
- Short episodes (<= 150 steps)
- Small networks (2–3 conv layers or tiny MLP)
- Few parallel envs (start with 8, maybe 16)

Target runtime:

- 5–10 minutes for a visible learning signal
- 30–60 minutes for a nicer demo

---

## CLI Ideas

We’ll expose a few commands through `main.py`:

- `python main.py --play-random`
- `python main.py --play-checkpoint runs/.../hider.pt runs/.../seeker.pt`
- `python main.py --train --steps 20000 --envs 8`
- `python main.py --eval --episodes 200`

---

## Open Choices (Tell Me Your Preference)

Before implementation, pick these:

1. **Visibility radius R**

- Recommendation: `R=2` or `R=3`

2. **Catch rule**

- Recommendation: catch if in same cell

3. **Items**

- Recommendation: start with **Box only**, add **Decoy** later

---

## Next Step

If you confirm the 3 open choices above, I’ll implement **Milestone A** (environment MVP) first and keep everything minimal and readable.
