"""Proximal policy optimisation, written out in full: Schulman et al. 2017, with the step size steered by KL divergence."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

STD_RANGE = (-1.9, 0.3)  # logarithm of the randomness of actions; below this an arm stops discovering anything


@dataclass
class Config:
    horizon: int = 24  # decisions of every arm between updates
    epochs: int = 5
    batches: int = 8
    gamma: float = 0.985
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.004
    rate: float = 5e-4
    kl: float = 0.012
    value: float = 1.0
    grad: float = 1.0


class Normalizer(nn.Module):
    """Keeps the running mean and spread of observations; becomes a fixed scaling after training."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        mean, var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        total = self.count + n
        delta = mean - self.mean
        self.var += (n / total) * (var - self.var + delta**2 * self.count / total)
        self.mean += delta * n / total
        # Never so sure that it stops following a policy that keeps changing.
        self.count.copy_(total.clamp_max(5e7))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 0.01)).clamp(-6, 6)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
        layer = nn.Linear(a, b)
        last = i == len(sizes) - 2
        nn.init.orthogonal_(layer.weight, 0.01 if last else 2**0.5)
        nn.init.zeros_(layer.bias)
        layers += [layer] if last else [layer, nn.ELU()]
    return nn.Sequential(*layers)


class Brain(nn.Module):
    """Two networks: the actor moves the arm, the critic guesses how well things will go."""

    def __init__(self, obs: int, act: int, hidden: tuple[int, ...] = (256, 256, 128)):
        super().__init__()
        self.norm = Normalizer(obs)
        self.actor = mlp([obs, *hidden, act])
        self.critic = mlp([obs, *hidden, 1])
        self.log_std = nn.Parameter(torch.full((act,), -0.7))

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """The best action, without the randomness used for learning."""
        return self.actor(self.norm(obs)).clamp(-1, 1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(obs)).squeeze(-1)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(self.norm(obs)), self.log_std.clamp(*STD_RANGE).exp())


def advantages(reward, value, last_value, failed, timeout, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation over (time, arms). An attempt cut off by time still had a future: its value is added."""
    reward = reward + gamma * value * timeout
    going = 1.0 - (failed | timeout).float()
    out = torch.zeros_like(reward)
    carry = torch.zeros_like(last_value)
    following = last_value
    for t in reversed(range(reward.shape[0])):
        delta = reward[t] + gamma * following * going[t] - value[t]
        carry = delta + gamma * lam * going[t] * carry
        out[t] = carry
        following = value[t]
    return out, out + value


class PPO:
    def __init__(self, brain: Brain, config: Config):
        self.brain, self.cfg = brain, config
        self.rate = config.rate
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=self.rate, eps=1e-5)

    @torch.no_grad()
    def collect(self, env, obs: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Lets every arm act for a while and remembers everything."""
        memory: dict[str, list[torch.Tensor]] = {k: [] for k in ("obs", "action", "logp", "value", "reward", "failed", "timeout", "mean")}
        for _ in range(self.cfg.horizon):
            dist = self.brain.distribution(obs)
            action = dist.sample()
            following, reward, failed, timeout = env.step(action)
            for key, item in (
                ("obs", obs), ("action", action), ("logp", dist.log_prob(action).sum(-1)), ("value", self.brain.value(obs)),
                ("reward", reward), ("failed", failed), ("timeout", timeout), ("mean", dist.mean),
            ):  # fmt: skip
                memory[key].append(item)
            obs = following
        data = {k: torch.stack(v) for k, v in memory.items()}
        data["advantage"], data["target"] = advantages(data["reward"], data["value"], self.brain.value(obs), data["failed"], data["timeout"], self.cfg.gamma, self.cfg.lam)
        return data, obs

    def learn(self, data: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg, brain = self.cfg, self.brain
        flat = {k: v.flatten(0, 1) for k, v in data.items()}
        std = brain.log_std.detach().clamp(*STD_RANGE).exp()
        total = flat["obs"].shape[0]
        size = total // cfg.batches
        kls, losses = [], []
        for _ in range(cfg.epochs):
            order = torch.randperm(total, device=flat["obs"].device)
            for b in range(cfg.batches):
                i = order[b * size : (b + 1) * size]
                dist = brain.distribution(flat["obs"][i])
                ratio = (dist.log_prob(flat["action"][i]).sum(-1) - flat["logp"][i]).exp()
                gain = flat["advantage"][i]
                gain = (gain - gain.mean()) / (gain.std() + 1e-6)
                policy_loss = -torch.min(ratio * gain, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * gain).mean()
                value = brain.value(flat["obs"][i])
                old = flat["value"][i]
                clipped = old + (value - old).clamp(-cfg.clip * 5, cfg.clip * 5)
                value_loss = torch.max((value - flat["target"][i]).square(), (clipped - flat["target"][i]).square()).mean()
                loss = policy_loss + cfg.value * value_loss - cfg.entropy * dist.entropy().sum(-1).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), cfg.grad)
                self.optimizer.step()
                with torch.no_grad():
                    now = dist.stddev
                    kl = ((std / now).square() + ((dist.mean - flat["mean"][i]) / now).square() - 1 + 2 * (now / std).log()).sum(-1).mean() / 2
                    kls.append(kl)
                    losses.append(value_loss.detach())
            # Too big a change: smaller steps. Too small: larger ones.
            kl = torch.stack(kls[-cfg.batches :]).mean().item()
            if kl > cfg.kl * 2:
                self.rate = max(1e-5, self.rate / 1.5)
            elif kl < cfg.kl / 2:
                self.rate = min(1e-3, self.rate * 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.rate
        brain.norm.update(flat["obs"])
        return {"kl": kl, "value_loss": torch.stack(losses).mean().item(), "std": brain.log_std.clamp(*STD_RANGE).exp().mean().item(), "rate": self.rate}
