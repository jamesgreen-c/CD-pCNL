"""Training and optimiser configuration for persistent-chain gradient EM."""
from dataclasses import dataclass, field
from typing import Callable

import optax


@dataclass(frozen=True)
class OptimConfig:
    optimizer: Callable = optax.adam
    lr: float | Callable = 1e-3
    max_grad_norm: float | None = 10.
    decay_steps: int | None = None
    decay_rate: float | None = None
    staircase: bool = False

    def schedule(self):
        if callable(self.lr) or self.decay_steps is None:
            return self.lr
        return optax.exponential_decay(self.lr, self.decay_steps, self.decay_rate,
                                       staircase=self.staircase)

    def build(self):
        transforms = []
        if self.max_grad_norm is not None:
            transforms.append(optax.clip_by_global_norm(self.max_grad_norm))
        transforms.append(self.optimizer(self.schedule()))
        return optax.chain(*transforms)


@dataclass(frozen=True)
class Config:
    updates: int = 1000
    initial_burnin: int = 100
    burnin: int = 0
    samples: int = 5
    optim: OptimConfig = field(default_factory=OptimConfig)

    @classmethod
    def from_args(cls, args):
        return cls(args.updates, args.initial_burnin, args.burnin, args.samples,
                   OptimConfig(lr=args.lr, max_grad_norm=args.max_grad_norm,
                               decay_steps=args.decay_steps, decay_rate=args.decay_rate))
