"""Dump a rich ghost-replay trajectory for the browser game.

  uv run python dump_replay.py <checkpoint> --level lobby --out lobby.json
  uv run python dump_replay.py <ckpt> --level dark --want win --out dark-win.json

Each tick is a flat array (compact JSON):
  [0]x [1]z [2]yaw [3]sx [4]sz [5]stalkerActive
  [6]value [7]reward [8]cumReturn [9]bfsToExit
  [10:26] 16 lidar rays (0..1)
  [26:33] action probs: fwd, back, strafeL, strafeR, turnL, turnR, sprint

The browser game regenerates the identical maze from `seed` (parity-tested),
then drives the camera + entity from these ticks.
"""

import argparse
import json
import sys

import numpy as np
import torch

from src.backrooms_rl.env import DT, BackroomsEnv

sys.argv_backup, sys.argv = sys.argv, sys.argv[:1]
from train import Policy  # noqa: E402

sys.argv = sys.argv_backup


def run_episode(env, policy):
    obs, _ = env.reset()
    run = env.runs[0]
    seed = run.seed
    ticks = []
    cum = 0.0
    done = False
    while not done:
        rays = env.observations[0][:16].tolist()
        with torch.no_grad():
            logits, value = policy.forward_eval(torch.from_numpy(env.observations))
            probs = [torch.softmax(l, dim=1)[0] for l in logits]
            action = np.array([[torch.distributions.Categorical(probs=p).sample().item() for p in probs]])
        pf, pb = float(probs[0][1]), float(probs[0][2])
        psl, psr = float(probs[1][1]), float(probs[1][2])
        ptl, ptr = float(probs[2][1]), float(probs[2][2])
        psp = float(probs[3][1])
        v = float(value[0])

        # state BEFORE stepping pairs with the decision made on it
        px, pz, pyaw = run.player.x, run.player.z, run.player.yaw
        sx, sz = run.stalker.x, run.stalker.z
        sa = 1.0 if run.stalker.active else 0.0
        bfs = float(run.prev_bfs)

        o, r, term, trunc, _ = env.step(action)
        reward = float(r[0])
        cum += reward
        done = bool(term[0] or trunc[0])

        ticks.append([
            round(px, 3), round(pz, 3), round(pyaw, 4),
            round(sx, 3), round(sz, 3), sa,
            round(v, 3), round(reward, 4), round(cum, 3), bfs,
            *[round(x, 3) for x in rays],
            *[round(p, 3) for p in (pf, pb, psl, psr, ptl, ptr, psp)],
        ])

    outcome = "win" if reward > 10 else ("death" if reward < -10 else "timeout")
    return seed, outcome, ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--level", default="lobby")
    ap.add_argument("--want", default=None, choices=[None, "win", "death"],
                    help="re-roll episodes until this outcome")
    ap.add_argument("--max-tries", type=int, default=60)
    ap.add_argument("--min-seconds", type=float, default=0, help="reject runs shorter than this")
    ap.add_argument("--env-seed", type=int, default=7303279, help="vary to get different episode sequences")
    ap.add_argument("--out", default="replay.json")
    ap.add_argument("--hidden", type=int, default=256)
    args = ap.parse_args()

    env = BackroomsEnv(level=args.level, num_sims=1, seed=args.env_seed)
    policy = Policy(env, hidden_size=args.hidden)
    policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    policy.eval()

    best = None
    for i in range(args.max_tries):
        seed, outcome, ticks = run_episode(env, policy)
        print(f"try {i}: {outcome} in {len(ticks) * DT:.1f}s (seed {seed})")
        if (args.want is None or outcome == args.want) and len(ticks) * DT >= args.min_seconds:
            best = (seed, outcome, ticks)
            break
    if best is None:
        print(f"no {args.want} in {args.max_tries} tries")
        sys.exit(1)

    seed, outcome, ticks = best
    meta = {
        "level": args.level,
        "seed": seed,
        "dt": DT,
        "outcome": outcome,
        "policy": args.checkpoint.split("/")[-1].replace(".pt", ""),
        "initialBfs": ticks[0][9],
        "ticks": ticks,
    }
    with open(args.out, "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print(f"{args.out}: {outcome}, {len(ticks)} ticks = {len(ticks) * DT:.1f}s game time")


if __name__ == "__main__":
    main()
