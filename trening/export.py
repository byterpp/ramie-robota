"""Saves networks from training for the browser, the scene, and reference numbers for tests.

    python -m trening.export runs/main
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import scene
from .observe import ACT, OBS, apply_action, observe, quat_to_mat
from .ppo import Brain

ROOT = Path(__file__).parent.parent


def load(path: Path) -> tuple[Brain, int]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    brain = Brain(OBS, ACT)
    brain.load_state_dict(saved["brain"])
    return brain.eval(), saved["steps"]


def pack(brain: Brain) -> bytes:
    layers = [m for m in brain.actor if isinstance(m, nn.Linear)]
    sizes = [layers[0].in_features, *[m.out_features for m in layers]]
    parts = [brain.norm.mean, 1 / (brain.norm.var.sqrt() + 0.01)]
    for net in (brain.actor, brain.critic):
        for m in net:
            if isinstance(m, nn.Linear):
                parts += [m.weight, m.bias]
    numbers = np.concatenate([p.detach().numpy().ravel() for p in parts])
    return b"RUKA" + struct.pack(f"<{len(sizes) + 1}I", len(layers), *sizes) + numbers.astype("<f2").tobytes()


def fixtures(brain: Brain, path: Path, count: int = 60) -> None:
    """Random situations with the answers of the Python code, for the tests of the JavaScript twin."""
    gen = torch.Generator().manual_seed(5)
    rnd = lambda *s: torch.randn(count, *s, generator=gen, dtype=torch.float64)  # noqa: E731
    unit = lambda q: q / q.norm(dim=1, keepdim=True)  # noqa: E731
    q = torch.tensor(scene.HOME[:8], dtype=torch.float64) + rnd(8) * 0.3
    data = {
        "q": q, "qd": rnd(8), "ctrl": q + rnd(8) * 0.1, "action": rnd(8).clamp(-1, 1), "grip_pos": rnd(3) * 0.3, "grip_quat": unit(rnd(4)),
        "toy_pos": rnd(3) * 0.3, "toy_quat": unit(rnd(4)), "vel": rnd(3), "spin": rnd(3) * 3, "half": 0.01 + rnd(3).abs() * 0.02,
        "goal": rnd(3) * 0.4, "shape": torch.arange(count) % 3,
    }  # fmt: skip
    data["half"][data["shape"] == 1, 1] = data["half"][data["shape"] == 1, 0]
    data["half"][data["shape"] == 2] = data["half"][data["shape"] == 2][:, :1]
    obs = observe(
        data["q"], data["qd"], data["ctrl"], data["action"], data["grip_pos"], quat_to_mat(data["grip_quat"]), data["toy_pos"],
        quat_to_mat(data["toy_quat"]), data["vel"], data["spin"], data["half"], data["shape"], data["goal"],
    )  # fmt: skip
    with torch.no_grad():
        act, value = brain.act(obs.float()), brain.value(obs.float())
    low, high = torch.tensor(scene.CTRL_LOW, dtype=torch.float64), torch.tensor(scene.CTRL_HIGH, dtype=torch.float64)
    data |= {"obs": obs, "act": act, "value": value, "next_ctrl": apply_action(data["action"], data["q"], low, high)}
    path.write_text(json.dumps({k: np.round(v.double().numpy(), 6).tolist() for k, v in data.items()}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = ROOT / "public" / "sieci"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.bin"):
        old.unlink()
    measured = json.loads((args.run / "measured.json").read_text()) if (args.run / "measured.json").exists() else {}
    snapshots = []
    for path in sorted(args.run.glob("step_*.pt")):
        brain, steps = load(path)
        if measured and path.stem not in measured:
            continue
        (out / f"{path.stem}.bin").write_bytes(pack(brain))
        snapshots.append({"file": f"{path.stem}.bin", "steps": steps, **measured.get(path.stem, {})})
    (ROOT / "src" / "data").mkdir(exist_ok=True)
    (ROOT / "src" / "data" / "nauka.json").write_text(json.dumps(snapshots, indent=1) + "\n")
    toys = "\n".join(scene._toy(i, t) for i, t in enumerate(scene.TRAINING_TOYS))
    (ROOT / "public" / "scena.xml").write_text(scene.build().replace(toys, "    <!--toys-->"))
    fixtures(brain, ROOT / "tests" / "js" / "reference.json")
    print(len(snapshots), "networks,", round(sum(p.stat().st_size for p in out.glob("*.bin")) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
