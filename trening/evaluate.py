"""Measures every snapshot of a training run and writes measured.json next to it.

    python -m trening.evaluate runs/main

One attempt: a random toy, on the table or held out by a hand, has to be carried to a random goal and
kept there within 8 seconds. Sizes, weights and friction are drawn as in training. Every snapshot is
measured twice: in peace, and with a hand that snatches toys and pushes that hit the arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .env import GraspEnv, Settings
from .export import load

SECONDS = 8.0


@torch.no_grad()
def attempts(env: GraspEnv, brain, trouble: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plays one attempt in every world. Returns which succeeded, after how many seconds, and what the critic expected."""
    env.cfg.trouble = trouble
    everyone = torch.ones(env.n, dtype=torch.bool, device=env.device)
    env.reset(everyone)
    env.age[:] = 0
    env.settle()
    obs = env.observation()
    done, won = ~everyone, ~everyone
    took = torch.full((env.n,), SECONDS, device=env.device)
    values = []
    for step in range(int(SECONDS / env.dt)):
        values.append(brain.value(obs)[~done])
        obs, _, failed, _ = env.step(brain.act(obs))
        first = env.success & ~done
        won |= first
        took = torch.where(first, (step + 1) * env.dt, took)
        done |= env.success | env.lost | failed
    return won, took, torch.cat(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--worlds", type=int, default=2048)
    args = parser.parse_args()
    env = GraspEnv(Settings(worlds=args.worlds, seconds=60, seed=123))
    out = {}
    for path in sorted(args.run.glob("step_*.pt")):
        brain, steps = load(path)
        brain.to(env.device)
        row = {}
        for name, trouble in (("calm", 0.0), ("trouble", 1.0)):
            env.gen.manual_seed(99)  # the same attempts for every snapshot
            won, took, values = attempts(env, brain, trouble)
            row[name] = round(won.float().mean().item(), 4)
            if name == "calm" and won.any():
                row["seconds"] = round(took[won].median().item(), 2)
                row["shapes"] = [round(won[env.first_target == s].float().mean().item(), 3) for s in range(3)]
            if name == "trouble":
                row["value"] = [round(values.quantile(q).item(), 2) for q in (0.05, 0.9)]
        out[path.stem] = row
        print(f"{steps / 1e6:8.1f}M", row, flush=True)
    (args.run / "measured.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
