"""Teaches the arm.

    python -m trening.train --steps 400e6 --out runs/main
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .env import GraspEnv, Settings
from .observe import ACT, OBS
from .ppo import PPO, Brain, Config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=float, default=400e6, help="decisions made by all arms together")
    parser.add_argument("--worlds", type=int, default=8192)
    parser.add_argument("--minutes", type=float, default=math.inf, help="stop after this time")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/main"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    env = GraspEnv(Settings(worlds=args.worlds, trouble=0.0, seed=args.seed))
    brain = Brain(OBS, ACT).to(env.device)
    learner = PPO(brain, Config())
    done, log = 0, []
    if args.resume:
        saved = torch.load(args.resume, map_location=env.device, weights_only=True)
        brain.load_state_dict(saved["brain"])
        learner.optimizer.load_state_dict(saved["optimizer"])
        learner.rate, done, env.cfg.trouble = saved["rate"], saved["steps"], saved["trouble"]
        log = json.loads((args.resume.parent / "log.json").read_text())

    # Snapshots are close together at first, when a lot changes, then further and further apart.
    due = [0.0] + [1e6 * 1.6**k for k in range(40)]
    due = [s for s in due if s >= done or s == 0.0 and done == 0]

    def save(name: str) -> None:
        torch.save({"brain": brain.state_dict(), "optimizer": learner.optimizer.state_dict(), "rate": learner.rate, "steps": done, "trouble": env.cfg.trouble}, args.out / name)

    obs = env.observation()
    brain.norm.update(obs)
    start = last = time.time()
    per_round = args.worlds * learner.cfg.horizon
    while done < args.steps and (time.time() - start) / 60 < args.minutes:
        while due and done >= due[0]:
            save(f"step_{done:010d}.pt")
            due.pop(0)
        data, obs = learner.collect(env, obs)
        info = learner.learn(data)
        done += per_round
        if len(log) % 10 == 0 or done >= args.steps:
            info |= env.report()
            # Trouble grows only when the arm copes with what it already has.
            if info["per_minute"] > 5:
                env.cfg.trouble = min(1.0, env.cfg.trouble + 0.04)
            elif info["per_minute"] < 2.5:
                env.cfg.trouble = max(0.0, env.cfg.trouble - 0.02)
            info |= {"steps": done, "minutes": round((time.time() - start) / 60, 2), "reward": data["reward"].mean().item() / env.dt, "trouble": env.cfg.trouble}
            speed = per_round * 10 / max(1e-6, time.time() - last)
            last = time.time()
            print(
                f"{done / 1e6:7.1f}M {info['minutes']:6.1f} min  {speed / 1e3:5.0f}k/s  delivered/min {info['per_minute']:5.2f}  grip {info['grip']:.2f}"
                f"  reward {info['reward']:6.2f}  std {info['std']:.2f}  kl {info['kl']:.3f}  lr {info['rate']:.1e}  trouble {info['trouble']:.2f}  bad {info['bad']:.3f}",
                flush=True,
            )
        log.append(info)
        if len(log) % 50 == 0:
            save("last.pt")
            (args.out / "log.json").write_text(json.dumps(log))
    save("last.pt")
    save(f"step_{done:010d}.pt")
    (args.out / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
