from typing import Any, Dict


def parse_linear_warmup_steps(train_args: Dict[str, Any]) -> int:
    """Parse train.linear_warmup_steps (0 disables, N > 0 enables)."""
    value = train_args.get('linear_warmup_steps', 0)
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError("linear_warmup_steps must be a non-negative integer")
    try:
        numeric = float(value)
        steps = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"linear_warmup_steps must be a non-negative integer, got {value!r}")
    if steps < 0 or numeric != float(steps):
        raise ValueError(
            f"linear_warmup_steps must be a non-negative integer, got {value!r}")
    return steps


class LinearWarmupScheduler:
    """
    Linear LR warmup wrapper around another scheduler (or NoopScheduler).
    """

    def __init__(self, optimizer, scheduler, warmup_steps: int,
                 initial_step: int = 0):
        warmup_steps = int(warmup_steps)
        initial_step = int(initial_step)
        if warmup_steps <= 0:
            raise ValueError("linear warmup requires warmup_steps > 0")
        if initial_step < 0:
            raise ValueError("initial_step must be >= 0")
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_steps = warmup_steps
        self.completed_updates = initial_step
        self._scheduled_lrs = [
            float(group['lr']) for group in optimizer.param_groups
        ]
        self._apply()

    def scale(self) -> float:
        return min(1.0, float(self.completed_updates + 1) /
                   float(self.warmup_steps))

    def _apply(self) -> None:
        scale = self.scale()
        for group, scheduled_lr in zip(
                self.optimizer.param_groups, self._scheduled_lrs):
            group['lr'] = scheduled_lr * scale

    def step(self) -> None:
        for group, scheduled_lr in zip(
                self.optimizer.param_groups, self._scheduled_lrs):
            group['lr'] = scheduled_lr
        self.scheduler.step()
        self.completed_updates += 1
        self._scheduled_lrs = [
            float(group['lr']) for group in self.optimizer.param_groups
        ]
        self._apply()
