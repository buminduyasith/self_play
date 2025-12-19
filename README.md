# Teacher Guide: Snake Reinforcement Learning Demo (Beginner Friendly)

This document explains the _whole project_ like a teacher:

- what Reinforcement Learning (RL) is (very simply)
- what this repo currently implements (Snake + DQN)
- how to run every command and what every parameter means
- how the code is structured (file-by-file)
- what to change safely if you want to experiment

If you already installed dependencies with `uv sync`, you can run everything from the commands shown here.

---

## 0) What is this project (in one paragraph)

This repo contains a small **Snake game** and an AI agent that learns to play it using **Reinforcement Learning**.

- The “game” is the **environment**.
- The “AI” is a small neural network (a PyTorch model) called a **Q-network**.
- The agent learns by trying actions, getting rewards, and improving over time.

It’s designed to be:

- runnable on a normal laptop (CPU)
- easy to read
- easy to modify

---

## 1) RL explained like you’re new (no ML background required)

### 1.1 The basic loop

RL is different from normal supervised learning.

- In supervised learning, you have labeled examples like: “input -> correct output”.
- In RL, the agent must **discover** good behavior by interacting with an environment.

The loop is:

1. The environment gives the agent an **observation** (what it can see).
2. The agent chooses an **action**.
3. The environment applies that action and returns:
   - a new observation
   - a **reward** (a number, can be positive or negative)
   - whether the episode is done
4. Repeat.

### 1.2 What the agent is trying to do

The agent wants to maximize total reward over time.

In Snake, a natural definition is:

- reward goes up when it eats food
- reward goes down when it dies
- reward is slightly negative each step so it learns to be efficient

### 1.3 Episodes vs steps

- A **step** is one move of the snake.
- An **episode** is one full game (from reset until death or max steps).

When you train with `--steps 100000`, you are training for 100,000 _moves_, across many episodes.

---

## 2) What algorithm does this repo use?

This repo uses **DQN** (Deep Q-Network).

### 2.1 What is a Q-value?

A **Q-value** means:

> “If I take action A in state S, how good will my future outcome be?”

We represent that with a neural network:

- input: the observation (numbers)
- output: 4 numbers (one score per action: up/down/left/right)

The agent chooses the action with the highest predicted Q-value.

### 2.2 Exploration with epsilon-greedy

If the agent _always_ chooses the best action it currently knows, it may get stuck.

So during training it uses **epsilon-greedy**:

- with probability `epsilon`, pick a random action
- otherwise, pick the best action from the network

`epsilon` starts high (very random) and slowly decreases.

### 2.3 Replay buffer (why `--replay` exists)

DQN stores past experiences in a **replay buffer**.

Each experience is basically:

- state `s`
- action `a`
- reward `r`
- next state `s2`
- done flag

Training samples random batches from this buffer.

Why it helps:

- breaks correlation between consecutive steps
- reuses data (more learning per experience)

Tradeoff:

- bigger buffer = more RAM, often more stable learning
- smaller buffer = less RAM, sometimes less stable

---

## 3) Project structure (file-by-file)

### 3.1 `main.py` (CLI entrypoint)

`main.py` defines the command-line interface. It wires together:

- environment (`SnakeEnv`)
- training (`train_dqn`)
- evaluation (`eval_policy`)
- playing with ASCII or UI

### 3.2 `self_play/snake_env.py` (the environment)

This file defines the Snake rules:

- board size
- snake body positions
- food spawn
- death conditions
- rewards

Important properties:

- `obs_size = 11`
- `num_actions = 4`

Observation is a small feature vector (11 floats):

- 3 danger flags (straight/left/right)
- 4 food direction flags (up/down/left/right)
- 4 current direction one-hot

This is intentionally simple so learning happens quickly on CPU.

### 3.3 `self_play/dqn.py` (the neural network + action selection)

- `QNet`: a small MLP:
  - 11 -> 64 -> 64 -> 4
- `EpsilonSchedule`: linear schedule from `start` to `end`
- `select_action`: epsilon-greedy action selection

### 3.4 `self_play/replay.py` (replay buffer)

- `ReplayBuffer(capacity=...)`: fixed-size memory
- `add(...)`: store one transition
- `sample(batch_size, rng)`: random batch for training

### 3.5 `self_play/train_snake.py` (training loop)

This is the core training script for DQN.

Key ideas in the loop:

- run the environment for `total_steps`
- add each transition to replay buffer
- after `learning_starts`, start training every `train_interval`
- maintain a separate target network `q_tgt` updated every `target_update_interval`
- periodically save checkpoints

Files created in `--run-dir`:

- `meta.json`: the training config used
- `q_net.pt`: latest checkpoint
- `checkpoints/q_net_step_<N>.pt`: periodic checkpoints

### 3.6 `self_play/eval_snake.py` (evaluation)

Loads a checkpoint and runs it for N episodes without rendering.

It reports:

- `avg_score`: average foods eaten
- `avg_len`: average number of steps survived
- min/max score

### 3.7 `self_play/render.py` (ASCII rendering)

Used when you do _not_ pass `--ui`.

- `render_ascii(env)` draws a terminal board
- `play_loop(...)` runs one episode with a policy function

### 3.8 `self_play/pygame_ui.py` (simple UI playback)

Used by:

- `snake-play-random --ui`
- `snake-play-checkpoint --ui`

Notes:

- UI mode returns when the episode ends.
- Exit with window close or `Esc`.

### 3.9 `self_play/live_snake_ui.py` (live training inside UI)

This is the “watch it learn” mode.

It:

- runs the game
- trains the network in the same loop
- auto-resets when snake dies
- shows training stats in the window title
- optionally saves `q_net.pt` on exit

---

## 4) Install and run (what to do after `uv sync`)

### 4.1 Install dependencies

```bash
uv sync
```

### 4.2 Run commands

All commands are run like:

```bash
uv run python main.py <command> [options]
```

---

## 5) Commands (every command + every parameter)

Below are all commands supported by `main.py`.

---

## Command: `snake-play-random`

Plays one Snake episode using a random policy.

### Most common usage (UI)

```bash
uv run python main.py snake-play-random --ui --fps 12
```

### Parameters

- `--size` (int, default `10`)

  - board is `size x size`
  - bigger size is usually harder to learn and watch

- `--seed` (int, default `0`)

  - sets the random seed (reproducible runs)

- `--fps` (float, default `10.0`)

  - how fast frames update
  - smaller value = less CPU

- `--no-clear` (flag)

  - ASCII mode only
  - do not clear terminal each frame

- `--no-render` (flag)

  - ASCII mode only
  - don’t print the board, only print the final score

- `--render-every` (int, default `1`)

  - ASCII mode only
  - print only every N-th frame

- `--ui` (flag)

  - opens a pygame window

- `--allow-reverse` (flag)
  - by default, reverse moves are forbidden (classic Snake rule)
  - this flag allows reversal (usually makes the game easier / different)

---

## Command: `snake-train`

Trains a DQN agent (no UI) and writes checkpoints.

### Typical training run

```bash
uv run python main.py snake-train --steps 100000 --run-dir runs/snake_100k
```

### Parameters

- `--run-dir` (string, default `runs/snake`)

  - output folder for:
    - `meta.json`
    - `q_net.pt`
    - `checkpoints/`

- `--size` (int, default `10`)

  - board size used for training

- `--seed` (int, default `0`)

  - training randomness seed

- `--steps` (int, default `50000`)

  - total number of environment steps (moves)

- `--max-steps` (int, default `500`)

  - maximum steps per episode
  - prevents endless looping

- `--replay` (int, default `50000`)

  - replay buffer capacity (RAM usage)

- `--log-interval` (int, default `1000`)

  - how often tqdm updates metrics

- `--ckpt-interval` (int, default `10000`)
  - how often to write a checkpoint during training

### Example presets

Light CPU/RAM training:

```bash
uv run python main.py snake-train --steps 200000 --replay 20000 --log-interval 2000 --ckpt-interval 50000 --run-dir runs/snake_light
```

Longer training (better agent):

```bash
uv run python main.py snake-train --steps 2000000 --run-dir runs/snake_2m
```

---

## Command: `snake-play-checkpoint`

Loads a saved model file (`.pt`) and plays one episode.

### Most common usage (UI)

```bash
uv run python main.py snake-play-checkpoint runs/snake_100k/q_net.pt --ui --fps 12
```

### Parameters

- `checkpoint` (positional argument)
  - path to the checkpoint file, e.g. `runs/snake_100k/q_net.pt`

And the same play options as `snake-play-random`:

- `--size`
- `--seed`
- `--fps`
- `--no-clear`
- `--no-render`
- `--render-every`
- `--ui`
- `--allow-reverse`

### Example: quiet terminal run

```bash
uv run python main.py snake-play-checkpoint runs/snake_100k/q_net.pt --no-render
```

---

## Command: `snake-eval`

Evaluates a checkpoint across many episodes without UI.

### Example

```bash
uv run python main.py snake-eval runs/snake_100k/q_net.pt --episodes 100
```

### Parameters

- `checkpoint` (positional)

  - path to checkpoint

- `--episodes` (int, default `50`)

  - number of full games to run

- `--size` (int, default `10`)

  - board size for evaluation

- `--seed` (int, default `0`)
  - seed used for evaluation randomness

### How to read the output

Example output:

```text
{'episodes': 100, 'avg_score': 18.81, 'avg_len': 157.5, 'min_score': 3, 'max_score': 35}
```

- `avg_score`: average foods eaten
- `avg_len`: average number of moves survived
- min/max: worst and best game out of the set

---

## Command: `snake-live-ui`

Runs a pygame window where the snake **plays and trains continuously**.

This is the best “non-technical friendly” demo mode, because you can _see_ improvement.

### Recommended “laptop friendly” run

```bash
uv run python main.py snake-live-ui --fps 8 --replay 20000
```

### Parameters

- `--run-dir` (string, default `runs/snake_live`)

  - writes `meta.json`
  - saves `q_net.pt` on exit (unless `--no-save`)

- `--size` (int, default `10`)

  - board size

- `--seed` (int, default `0`)

  - seed used for the run

- `--fps` (float, default `12.0`)

  - UI refresh speed

- `--cell-px` (int, default `32`)

  - visual-only setting: size of each grid square in pixels
  - smaller = smaller window and slightly lighter rendering

- `--replay` (int, default `50000`)

  - replay buffer capacity (RAM)
  - `20000` is a good “lighter RAM” value

- `--no-save` (flag)
  - do not save the model on exit

### What the title bar means

While running, the title bar shows:

- `score`: current score in this episode
- `len`: current snake length
- `best`: best score achieved so far
- `avg100`: average score over last 100 episodes
- `eps`: exploration value (goes down over time)
- `loss`: learning loss value
- `replay`: number of transitions in replay buffer
- `step`: training steps so far

---

## 6) Common “safe tweaks” (simple experiments)

### 6.1 Make it use less CPU

- lower FPS:

```bash
uv run python main.py snake-live-ui --fps 8
```

### 6.2 Make it use less RAM

- reduce replay buffer:

```bash
uv run python main.py snake-live-ui --replay 20000
```

### 6.3 Keep runs separate (don’t overwrite)

Use a new run directory each time:

```bash
uv run python main.py snake-train --steps 200000 --run-dir runs/snake_run_1
uv run python main.py snake-train --steps 200000 --run-dir runs/snake_run_2
```

---

## 7) Troubleshooting

### 7.1 “FileNotFoundError” when playing a checkpoint

That means the checkpoint file path you gave doesn’t exist.

Fix:

- train first using `snake-train`, or
- run `snake-live-ui` and exit so it saves

### 7.2 “pygame is not installed”

In this repo, `pygame` is already in `pyproject.toml`.

Make sure you ran:

```bash
uv sync
```

Then rerun your command.

---

## 8) Where is “self-play hide-and-seek”?

In the earlier project plan (`PLAN.md`) we described a bigger idea: multi-agent self-play hide-and-seek.

This repo currently implements a **smaller stepping-stone** demo: Snake + DQN.

Why this is still useful:

- same core RL loop (observe → act → reward → learn)
- same engineering foundations (config, checkpointing, evaluation, UI)
- easy to test and iterate on CPU

If you want, the next step after this is to implement the multi-agent environment described in `PLAN.md`.

---

## Status

- This file explains the project at a beginner level.
- All commands and flags are listed with examples.
- Code is explained file-by-file.

# Snake RL Demo (uv + Python) — How to Run

This project is a small **Snake game** with a **reinforcement learning agent**.

You can:

- play Snake with a random agent
- train an agent (DQN)
- watch a trained agent play
- run a **live UI mode** where it keeps trying, dying, retrying, and learning until you close the window

Everything is designed to run on a laptop (Mac M1) with **safe CPU/RAM defaults**.

---

## 1) One-time setup

### What you already did: `uv sync`

When you run:

```bash
uv sync
```

`uv` creates a local virtual environment (`.venv/`) and installs the dependencies listed in `pyproject.toml`.

After that, always use:

```bash
uv run python main.py ...
```

So you are using the correct environment.

---

## 2) Quick start (recommended order)

### A) Watch random Snake (UI)

```bash
uv run python main.py snake-play-random --ui --fps 12
```

- Close the window or press `Esc` to stop.
- `Ctrl+C` also stops.

### B) Train for 100k steps (console)

```bash
uv run python main.py snake-train --steps 100000 --log-interval 1000 --ckpt-interval 100000 --run-dir runs/snake_100k
```

This creates a checkpoint:

- `runs/snake_100k/q_net.pt`

### C) Watch the trained agent (UI)

```bash
uv run python main.py snake-play-checkpoint runs/snake_100k/q_net.pt --ui --fps 12
```

### D) Live mode (training + playing in UI forever)

This is the mode where it **keeps retrying** until you close the window:

```bash
uv run python main.py snake-live-ui --fps 8
```

On exit it saves:

- `runs/snake_live/q_net.pt`

---

## 3) Commands we support

All commands start like:

```bash
uv run python main.py <command> [options]
```

---

## Command: `snake-play-random`

Plays Snake using random actions.

### Examples

UI mode:

```bash
uv run python main.py snake-play-random --ui --fps 12
```

Quiet mode (no rendering, just final score):

```bash
uv run python main.py snake-play-random --no-render
```

ASCII mode but less spam:

```bash
uv run python main.py snake-play-random --fps 10 --render-every 5
```

### Parameters

- `--size` (int, default `10`)

  - Board size. `10` means a `10x10` grid.

- `--seed` (int, default `0`)

  - Makes the run reproducible.

- `--fps` (float, default `10.0`)

  - How fast the game updates.
  - Lower = less CPU.

- `--ui` (flag)

  - Opens a pygame window UI.
  - If not set, it uses ASCII output in the terminal.

- `--no-clear` (flag)

  - ASCII mode only.
  - Do not clear the terminal each frame.

- `--no-render` (flag)

  - ASCII mode only.
  - Do not print frames at all (only prints `final_score=...`).

- `--render-every` (int, default `1`)

  - ASCII mode only.
  - Render 1 frame every N steps (example: `--render-every 5`).

- `--allow-reverse` (flag)
  - Allows 180-degree turns (usually Snake forbids this).
  - Default behavior is to forbid reverse turns.

---

## Command: `snake-train`

Trains a DQN agent in the background (no UI) and saves checkpoints.

### Example: train 10k steps

```bash
uv run python main.py snake-train --steps 10000 --ckpt-interval 10000 --log-interval 1000 --run-dir runs/snake_10k
```

### Example: train 100k steps

```bash
uv run python main.py snake-train --steps 100000 --ckpt-interval 100000 --log-interval 1000 --run-dir runs/snake_100k
```

### What files it creates

In `--run-dir` (example: `runs/snake_100k/`):

- `meta.json`

  - the exact training settings used

- `q_net.pt`

  - the latest model checkpoint

- `checkpoints/q_net_step_<N>.pt`
  - periodic checkpoints (depending on `--ckpt-interval`)

### Parameters

- `--run-dir` (string, default `runs/snake`)

  - Where training outputs are saved.

- `--size` (int, default `10`)

  - Board size.

- `--seed` (int, default `0`)

  - Reproducibility.

- `--steps` (int, default `50000`)

  - Number of **environment steps** (moves) to train for.
  - This is not episodes. It can span many episodes.

- `--max-steps` (int, default `500`)

  - Maximum steps allowed in one episode.

- `--replay` (int, default `50000`)

  - Replay buffer capacity.
  - Bigger = more RAM but usually more stable learning.

- `--log-interval` (int, default `1000`)

  - How often training prints/updates stats.
  - Bigger = less console noise.

- `--ckpt-interval` (int, default `10000`)
  - How often to save checkpoints.
  - Example: if `--steps 100000` and `--ckpt-interval 100000`, it saves once at the end.

---

## Command: `snake-play-checkpoint`

Loads a trained model checkpoint (`.pt`) and plays Snake.

### Example (UI)

```bash
uv run python main.py snake-play-checkpoint runs/snake_100k/q_net.pt --ui --fps 12
```

### Example (ASCII but less spam)

```bash
uv run python main.py snake-play-checkpoint runs/snake_100k/q_net.pt --fps 10 --render-every 5
```

### Parameters

- `checkpoint` (positional)
  - Path to the checkpoint file.
  - Example: `runs/snake_100k/q_net.pt`

Then all the same play options as `snake-play-random`:

- `--size`, `--seed`, `--fps`, `--ui`, `--no-clear`, `--no-render`, `--render-every`, `--allow-reverse`

---

## Command: `snake-eval`

Evaluates a checkpoint without rendering.

### Example

```bash
uv run python main.py snake-eval runs/snake_100k/q_net.pt --episodes 100
```

### Parameters

- `checkpoint` (positional)

  - Path to checkpoint.

- `--episodes` (int, default `50`)

  - Number of episodes to evaluate.

- `--size` (int, default `10`)

  - Board size.

- `--seed` (int, default `0`)
  - Reproducibility.

---

## Command: `snake-live-ui`

This is the easiest “watch it learn” mode.

It does:

- play Snake in a pygame window
- learn while playing (DQN)
- when it dies, it **automatically resets and tries again**
- continues forever until you close the window / press `Esc`

### Example (recommended)

```bash
uv run python main.py snake-live-ui --fps 8 --replay 20000
```

### Parameters

- `--run-dir` (string, default `runs/snake_live`)

  - Folder where it writes `meta.json` and (optionally) `q_net.pt` on exit.

- `--size` (int, default `10`)

  - Board size.

- `--seed` (int, default `0`)

  - Reproducibility.

- `--fps` (float, default `12.0`)

  - UI speed.
  - Lower = less CPU.

- `--cell-px` (int, default `32`)

  - UI only: pixel size of each grid cell.
  - Smaller = smaller window and slightly lighter UI.

- `--replay` (int, default `50000`)

  - Replay buffer capacity (RAM usage).
  - Try `20000` for lighter RAM.

- `--no-save` (flag)
  - Do not save `q_net.pt` when you exit.

### What you see “under the hood”

Look at the window title while running. It shows:

- `score`: current episode score
- `len`: current snake length
- `best`: best episode score so far
- `avg100`: average score over last 100 episodes
- `eps`: exploration value (goes down over time)
- `loss`: learning loss value
- `replay`: how full the replay buffer is
- `step`: total training steps

---

## 4) Troubleshooting

### "FileNotFoundError: runs/.../q_net.pt"

You tried to play a checkpoint that does not exist.

Fix:

- run `snake-train` first, or
- run `snake-live-ui` (it saves on exit)

### My terminal prints too many frames

Use:

- `--no-render` (quiet)
- `--render-every 5` (prints fewer frames)

### CPU is high

Lower FPS:

- `--fps 8` (UI)
- `--fps 8 --render-every 5` (ASCII)

Reduce replay size:

- `--replay 20000`

---

## 5) What gets saved and where

- Training (`snake-train`) always saves to `--run-dir`.
- Live UI (`snake-live-ui`) saves on exit unless `--no-save` is used.
- Play commands do not save anything by default.
