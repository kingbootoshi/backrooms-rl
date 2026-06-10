"""Watch a trained agent run the maze.

  uv run python watch.py experiments/<run>/model_*.pt
  uv run python watch.py <ckpt> --seed 1234 --level lobby --ascii
  uv run python watch.py <ckpt> --trajectory run.json   # dump for browser replay

The trajectory JSON carries the maze seed plus per-tick player state - the
browser game generates the identical maze from that seed, so the run can be
ghost-replayed inside the real renderer.
"""

import argparse
import json
import sys
import time

import numpy as np
import torch

from src.backrooms_rl.env import DT, BackroomsEnv
from src.backrooms_rl.maze import SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--level", default="lobby")
    ap.add_argument("--seed", type=int, default=None, help="maze seed (default: random)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--ascii", action="store_true", help="animate top-down view in terminal")
    ap.add_argument("--trajectory", default=None, help="write trajectory JSON here")
    ap.add_argument("--hidden", type=int, default=256)
    args = ap.parse_args()

    sys_argv, sys.argv = sys.argv, sys.argv[:1]
    from train import Policy

    env = BackroomsEnv(level=args.level, num_sims=1, seed=0, fixed_seed=args.seed)
    policy = Policy(env, hidden_size=args.hidden)
    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    policy.load_state_dict(state)
    policy.eval()

    for ep in range(args.episodes):
        obs, _ = env.reset()
        ep_seed = env.runs[0].seed
        done = False
        ticks = []
        while not done:
            with torch.no_grad():
                logits, _ = policy.forward_eval(torch.from_numpy(env.observations))
                action = np.array([[torch.argmax(l, dim=1).item() for l in logits]])
            o, r, term, trunc, _ = env.step(action)
            done = bool(term[0] or trunc[0])
            last_reward = float(r[0])
            run = env.runs[0]
            ticks.append({
                "x": round(run.player.x, 3),
                "z": round(run.player.z, 3),
                "yaw": round(run.player.yaw, 4),
                "sx": round(run.stalker.x, 3),
                "sz": round(run.stalker.z, 3),
                "sactive": run.stalker.active,
            })
            if args.ascii and len(ticks) % 4 == 0:
                print("\033[2J\033[H" + env.render())
                print(f"t={len(ticks) * DT:6.1f}s  bfs_to_exit={run.prev_bfs}")
                time.sleep(0.03)
        outcome = "WIN" if last_reward > 10 else ("DEATH" if last_reward < -10 else "timeout")
        secs = len(ticks) * DT
        print(f"episode {ep}: {outcome} in {secs:.1f}s game time ({len(ticks)} ticks)")

        if args.trajectory:
            with open(args.trajectory, "w") as f:
                json.dump({"level": args.level, "seed": ep_seed, "dt": DT, "ticks": ticks}, f)
            print(f"trajectory -> {args.trajectory}")


if __name__ == "__main__":
    main()
