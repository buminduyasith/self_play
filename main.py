from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from self_play.eval_snake import eval_policy
from self_play.render import play_loop
from self_play.snake_env import SnakeEnv
from self_play.train_snake import TrainConfig, train_dqn


def _cmd_play_random(args: argparse.Namespace) -> int:
    env = SnakeEnv(
        size=args.size, seed=args.seed, forbid_reverse=not args.allow_reverse
    )
    rng = np.random.default_rng(args.seed)

    def policy_fn(_obs, _env):
        return int(rng.integers(0, 4))

    if args.ui:
        from self_play.pygame_ui import UiConfig, play_loop_ui

        score = play_loop_ui(env, policy_fn, UiConfig(fps=int(args.fps)))
    else:
        score = play_loop(
            env,
            policy_fn,
            fps=args.fps,
            clear_screen=not args.no_clear,
            render=not args.no_render,
            render_every=args.render_every,
        )
    print(f"final_score={score}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = TrainConfig(
        size=args.size,
        seed=args.seed,
        total_steps=args.steps,
        max_steps_per_episode=args.max_steps,
        replay_capacity=args.replay,
        log_interval=args.log_interval,
        checkpoint_interval=args.ckpt_interval,
    )
    out = train_dqn(cfg, Path(args.run_dir))
    print(f"checkpoint={out}")
    return 0


def _cmd_play_checkpoint(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(str(ckpt_path))

    env = SnakeEnv(
        size=args.size, seed=args.seed, forbid_reverse=not args.allow_reverse
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    from self_play.dqn import QNet

    q = QNet(env.obs_size, env.num_actions)
    q.load_state_dict(ckpt["model"])
    q.eval()

    @torch.no_grad()
    def policy_fn(obs, _env):
        x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
        return int(torch.argmax(q(x), dim=1).item())

    if args.ui:
        from self_play.pygame_ui import UiConfig, play_loop_ui

        score = play_loop_ui(env, policy_fn, UiConfig(fps=int(args.fps)))
    else:
        score = play_loop(
            env,
            policy_fn,
            fps=args.fps,
            clear_screen=not args.no_clear,
            render=not args.no_render,
            render_every=args.render_every,
        )
    print(f"final_score={score}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    stats = eval_policy(
        Path(args.checkpoint), episodes=args.episodes, size=args.size, seed=args.seed
    )
    print(stats)
    return 0


def _cmd_live_ui(args: argparse.Namespace) -> int:
    from self_play.live_snake_ui import LiveUiConfig, live_train_ui

    cfg = LiveUiConfig(
        size=args.size,
        seed=args.seed,
        fps=int(args.fps),
        cell_px=int(args.cell_px),
        replay_capacity=int(args.replay),
        save_on_exit=not args.no_save,
    )
    out = live_train_ui(cfg, Path(args.run_dir))
    if out is not None:
        print(f"checkpoint={out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="self-play")
    sub = p.add_subparsers(dest="cmd", required=True)

    play_random = sub.add_parser("snake-play-random")
    play_random.add_argument("--size", type=int, default=10)
    play_random.add_argument("--seed", type=int, default=0)
    play_random.add_argument("--fps", type=float, default=10.0)
    play_random.add_argument("--no-clear", action="store_true")
    play_random.add_argument("--no-render", action="store_true")
    play_random.add_argument("--render-every", type=int, default=1)
    play_random.add_argument("--ui", action="store_true")
    play_random.add_argument("--allow-reverse", action="store_true")
    play_random.set_defaults(func=_cmd_play_random)

    train = sub.add_parser("snake-train")
    train.add_argument("--run-dir", type=str, default="runs/snake")
    train.add_argument("--size", type=int, default=10)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--steps", type=int, default=50_000)
    train.add_argument("--max-steps", type=int, default=500)
    train.add_argument("--replay", type=int, default=50_000)
    train.add_argument("--log-interval", type=int, default=1_000)
    train.add_argument("--ckpt-interval", type=int, default=10_000)
    train.set_defaults(func=_cmd_train)

    play_ckpt = sub.add_parser("snake-play-checkpoint")
    play_ckpt.add_argument("checkpoint", type=str)
    play_ckpt.add_argument("--size", type=int, default=10)
    play_ckpt.add_argument("--seed", type=int, default=0)
    play_ckpt.add_argument("--fps", type=float, default=10.0)
    play_ckpt.add_argument("--no-clear", action="store_true")
    play_ckpt.add_argument("--no-render", action="store_true")
    play_ckpt.add_argument("--render-every", type=int, default=1)
    play_ckpt.add_argument("--ui", action="store_true")
    play_ckpt.add_argument("--allow-reverse", action="store_true")
    play_ckpt.set_defaults(func=_cmd_play_checkpoint)

    ev = sub.add_parser("snake-eval")
    ev.add_argument("checkpoint", type=str)
    ev.add_argument("--episodes", type=int, default=50)
    ev.add_argument("--size", type=int, default=10)
    ev.add_argument("--seed", type=int, default=0)
    ev.set_defaults(func=_cmd_eval)

    live = sub.add_parser("snake-live-ui")
    live.add_argument("--run-dir", type=str, default="runs/snake_live")
    live.add_argument("--size", type=int, default=10)
    live.add_argument("--seed", type=int, default=0)
    live.add_argument("--fps", type=float, default=12.0)
    live.add_argument("--cell-px", type=int, default=32)
    live.add_argument("--replay", type=int, default=50_000)
    live.add_argument("--no-save", action="store_true")
    live.set_defaults(func=_cmd_live_ui)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
