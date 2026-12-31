import math

import torch
from typing import Any, Dict, List, Optional


def parse_schedule_free_config(train_args: Dict[str, Any]) -> Dict[str, float]:
    """Parse optional Schedule-Free tuning args from the train config."""
    defaults = {
        'sf_beta': 0.9,
        'sf_r': 0.0,
        'sf_weight_lr_power': 2.0,
    }
    out = {}
    for key, default in defaults.items():
        raw = train_args.get(key, default)
        if raw is None:
            raw = default
        if isinstance(raw, bool):
            raise ValueError(f"{key} must be a number, got {raw!r}")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number, got {raw!r}")
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite, got {raw!r}")
        out[key] = value
    if not (0.0 < out['sf_beta'] < 1.0):
        raise ValueError("sf_beta must be in (0, 1)")
    if out['sf_r'] < 0.0:
        raise ValueError("sf_r must be >= 0")
    if out['sf_weight_lr_power'] < 0.0:
        raise ValueError("sf_weight_lr_power must be >= 0")
    return out


class ScheduleFreeWrapper:
    """
    Schedule-Free iterate averaging wrapper.

    z: fast iterate updated by the wrapped optimizer
    x: online weighted average of z (returned in eval mode)
    y = beta * x + (1 - beta) * z `interpolation used for gradients in train mode.

    With constant base LR and the default `r=0, weight_lr_power=2` 
    the averaging coefficient is the universal: c_t = 1 / (t + 1)
    """

    is_schedule_free = True

    def __init__(self, base, beta: float = 0.9,
                 weight_lr_power: float = 2.0, r: float = 0.0):
        if not (0.0 < beta < 1.0):
            raise ValueError("Schedule-Free beta must be in (0, 1)")
        if weight_lr_power < 0.0:
            raise ValueError("Schedule-Free weight_lr_power must be >= 0")
        if r < 0.0:
            raise ValueError("Schedule-Free r must be >= 0")
        self.base = base
        self.beta = float(beta)
        self.weight_lr_power = float(weight_lr_power)
        self.r = float(r)
        # Parameter tensor -> {'z': fast iterate, 'x': averaged iterate}.
        self.state: Dict[torch.Tensor, Dict[str, torch.Tensor]] = {}
        self.train_mode = False
        self._ensure_group_state()

    def _ensure_group_state(self):
        for group in self.param_groups:
            group.setdefault('k', 0)
            group.setdefault('weight_sum', 0.0)
            group.setdefault('lr_max', 0.0)

    @property
    def param_groups(self):
        return self.base.param_groups

    def branch_lrs(self):
        return self.base.branch_lrs()

    def groups_with_branch(self):
        return self.base.groups_with_branch()

    def zero_grad(self, set_to_none: bool = True):
        return self.base.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def train(self):
        """Switch model parameters from averaged x to gradient point y."""
        if not self.train_mode:
            for group in self.param_groups:
                for p in group['params']:
                    st = self.state.get(p)
                    if st is None:
                        continue
                    p.copy_(st['x']).lerp_(st['z'], 1.0 - self.beta)
        self.train_mode = True

    @torch.no_grad()
    def eval(self):
        """Switch model parameters from gradient point y to averaged x."""
        if self.train_mode:
            for group in self.param_groups:
                for p in group['params']:
                    st = self.state.get(p)
                    if st is None:
                        continue
                    p.copy_(st['x'])
        self.train_mode = False

    @torch.no_grad()
    def step(self, closure=None):
        if not self.train_mode:
            raise RuntimeError(
                "ScheduleFreeWrapper.step() called in eval mode; call "
                "optimizer.train() before training forwards/backward")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        pending = []
        for group in self.param_groups:
            # Initialise z/x for new parameters, 
            # then let the wrapped optimizer update z while p temporarily holds z.
            # Gradients were computed at y and stay attached to p.
            for p in group['params']:
                st = self.state.get(p)
                if st is None:
                    z = torch.clone(p.detach(),
                                    memory_format=torch.preserve_format)
                    x = torch.clone(p.detach(),
                                    memory_format=torch.preserve_format)
                    st = {'z': z, 'x': x}
                    self.state[p] = st
                p.copy_(st['z'])

            k = int(group.get('k', 0))
            lr = float(group['lr'])
            # Keep the official Schedule-Free weighting formula.
            # With a constant LR this reduces to weight_sum = (k+1) * lr^power and ckp1 = 1/(k+1) when r=0.
            lr_max = max(lr, float(group.get('lr_max', 0.0)))
            weight = float((k + 1) ** self.r) * (lr_max ** self.weight_lr_power)
            weight_sum = float(group.get('weight_sum', 0.0)) + weight
            ckp1 = weight / weight_sum if weight_sum > 0 else 0.0
            pending.append((group, k + 1, lr_max, weight_sum, ckp1))

        # Update z with the existing optimizer using gradients at y.
        self.base.step()

        for group, k_new, lr_max, weight_sum, ckp1 in pending:
            for p in group['params']:
                st = self.state[p]
                z, x = st['z'], st['x']
                z.copy_(p)
                x.lerp_(z, ckp1)
                p.copy_(x).lerp_(z, 1.0 - self.beta)
            group['k'] = k_new
            group['weight_sum'] = weight_sum
            group['lr_max'] = lr_max
        return loss

    def state_dict(self) -> Dict[str, Any]:
        sf_groups: List[List[Optional[Dict[str, torch.Tensor]]]] = []
        for group in self.param_groups:
            group_states = []
            for p in group['params']:
                st = self.state.get(p)
                if st is None:
                    group_states.append(None)
                else:
                    group_states.append({'z': st['z'].detach()})
            sf_groups.append(group_states)
        return {
            'schedule_free': {
                'version': 1,
                'beta': self.beta,
                'weight_lr_power': self.weight_lr_power,
                'r': self.r,
            },
            'base': self.base.state_dict(),
            'sf_groups': sf_groups,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if not isinstance(state_dict, dict) or 'schedule_free' not in state_dict:
            raise ValueError(
                "checkpoint has no Schedule-Free optimizer state")
        meta = state_dict.get('schedule_free')
        if not isinstance(meta, dict) or int(meta.get('version', -1)) != 1:
            raise ValueError("unsupported Schedule-Free optimizer state version")
        sf_groups = state_dict.get('sf_groups')
        groups = self.param_groups
        if not isinstance(sf_groups, list) or len(sf_groups) != len(groups):
            raise ValueError(
                "Schedule-Free state does not match optimizer parameter groups")

        # Validate the whole Schedule-Free state before mutating anything
        # so a mismatched checkpoint can safely fall back to fresh state in
        saved_z: List[List[Optional[torch.Tensor]]] = []
        for group, group_states in zip(groups, sf_groups):
            if not isinstance(group_states, list) or len(group_states) != len(group['params']):
                raise ValueError(
                    "Schedule-Free state does not match parameter group size")
            validated_group = []
            for p, st in zip(group['params'], group_states):
                if st is None:
                    validated_group.append(None)
                    continue
                if not isinstance(st, dict) or 'z' not in st:
                    raise ValueError("malformed Schedule-Free parameter state")
                z = st['z']
                if not isinstance(z, torch.Tensor) or z.shape != p.shape:
                    raise ValueError(
                        "Schedule-Free z state does not match parameter shape")
                validated_group.append(z)
            saved_z.append(validated_group)
        if 'base' not in state_dict:
            raise ValueError("checkpoint has no base optimizer state")

        self.base.load_state_dict(state_dict['base'])
        self._ensure_group_state()

        # After loading, the model parameters hold x (checkpoints are saved in eval mode).
        # Rebuild x from p and restore z from the checkpoint.
        self.state = {}
        for group, z_list in zip(self.param_groups, saved_z):
            for p, z in zip(group['params'], z_list):
                if z is None:
                    continue
                z_t = z.detach().to(device=p.device, dtype=p.dtype).clone()
                self.state[p] = {
                    'z': z_t,
                    'x': p.detach().clone(),
                }
        # Model parameters are saved/evaluated averaged x.
        self.train_mode = False
