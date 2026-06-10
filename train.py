"""Train a speedrun agent for UNMARKED TAPE with PufferLib PPO.

  uv run python train.py                       # lobby level, 20M steps
  uv run python train.py --level dark          # level 3 rules (instant hunt)
  uv run python train.py --timesteps 5e6 --device mps
  uv run python train.py --rnn                 # LSTM policy (memory of the maze)

Checkpoints land in experiments/. Watch a trained agent with watch.py.
"""

import argparse
import sys

import numpy as np
import torch
import torch.nn as nn

import pufferlib
import pufferlib.pytorch
import pufferlib.vector
from pufferlib import pufferl

from src.backrooms_rl.env import BackroomsEnv


class Policy(nn.Module):
    """MLP with the encode/decode split so the LSTM wrapper composes."""

    def __init__(self, env, hidden_size=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_continuous = False
        obs_dim = int(np.prod(env.single_observation_space.shape))
        self.action_nvec = tuple(env.single_action_space.nvec)

        self.encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.GELU(),
        )
        self.decoder = pufferlib.pytorch.layer_init(
            nn.Linear(hidden_size, sum(self.action_nvec)), std=0.01
        )
        self.value = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1)

    def forward(self, observations, state=None):
        return self.forward_eval(observations, state)

    def forward_eval(self, observations, state=None):
        hidden = self.encode_observations(observations, state)
        return self.decode_actions(hidden)

    def encode_observations(self, observations, state=None):
        batch = observations.shape[0]
        return self.encoder(observations.view(batch, -1).float())

    def decode_actions(self, hidden):
        logits = self.decoder(hidden).split(self.action_nvec, dim=1)
        values = self.value(hidden)
        return logits, values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="lobby", choices=["lobby", "maintenance", "dark"])
    ap.add_argument("--timesteps", type=float, default=20e6)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--num-envs", type=int, default=12, help="worker processes")
    ap.add_argument("--num-sims", type=int, default=16, help="independent runs per worker")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--rnn", action="store_true", help="wrap policy in LSTM")
    ap.add_argument("--fixed-seed", type=int, default=None, help="train on ONE maze")
    ap.add_argument("--load", default=None, help="checkpoint path to resume")
    args = ap.parse_args()

    # pufferl.load_config runs its own argparse over sys.argv - clear ours first
    sys.argv = sys.argv[:1]
    config = pufferl.load_config("default")
    config["env_name"] = f"backrooms_{args.level}"
    t = config["train"]
    t["env"] = f"backrooms_{args.level}"
    t["device"] = args.device
    t["total_timesteps"] = int(args.timesteps)
    t["learning_rate"] = args.lr
    t["gamma"] = 0.998  # long horizon - episodes run thousands of steps
    t["gae_lambda"] = 0.95
    t["ent_coef"] = 0.003
    t["minibatch_size"] = 4096
    t["checkpoint_interval"] = 100
    t["torch_deterministic"] = False
    if args.rnn:
        t["use_rnn"] = True

    # num_envs worker processes, each hosting num_sims independent runs.
    # M3 Max: 12 workers x 16 sims = 192 agents feeding the learner.
    vecenv = pufferlib.vector.make(
        BackroomsEnv,
        num_envs=args.num_envs,
        num_workers=args.num_envs,
        batch_size=args.num_envs,
        backend=pufferlib.vector.Multiprocessing,
        env_kwargs={
            "level": args.level,
            "num_sims": args.num_sims,
            "fixed_seed": args.fixed_seed,
        },
    )

    policy = Policy(vecenv.driver_env, hidden_size=args.hidden)
    if args.rnn:
        policy = pufferlib.models.LSTMWrapper(
            vecenv.driver_env, policy, input_size=args.hidden, hidden_size=args.hidden
        )
    policy = policy.to(args.device)

    if args.load:
        policy.load_state_dict(torch.load(args.load, map_location=args.device))

    trainer = pufferl.PuffeRL(t, vecenv, policy)
    while trainer.epoch < trainer.total_epochs:
        trainer.evaluate()
        trainer.train()
    trainer.print_dashboard()
    trainer.close()


if __name__ == "__main__":
    main()
