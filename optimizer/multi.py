from torch.optim import Optimizer


class MultiOptimizer(Optimizer):
    def __init__(self, optimizers, names=None):
        self.optimizers = list(optimizers)
        if not self.optimizers:
            raise ValueError("MultiOptimizer needs at least one optimizer")
        self.branch_names = (
            list(names) if names is not None
            else [str(i) for i in range(len(self.optimizers))]
        )
        if len(self.branch_names) != len(self.optimizers):
            raise ValueError("names must match the number of optimizers")

        all_params = []
        seen = set()
        for opt in self.optimizers:
            for group in opt.param_groups:
                for param in group["params"]:
                    if id(param) not in seen:
                        seen.add(id(param))
                        all_params.append(param)
        if not all_params:
            raise ValueError("MultiOptimizer got no parameters")
        super().__init__(all_params, defaults={})

        self.param_groups = [
            group for opt in self.optimizers for group in opt.param_groups
        ]

    def branch_lrs(self):
        """Current LR of each branch (first param group of its optimizer)."""
        return {
            name: opt.param_groups[0]["lr"]
            for name, opt in zip(self.branch_names, self.optimizers)
        }

    def groups_with_branch(self):
        """Yield ``(branch_name, param_group)`` for every group, in order.

        ``param_groups`` is the flat concatenation of the wrapped optimizers'
        groups, so a scheduler can set a different LR per branch by using this
        mapping (each branch usually has exactly one group).
        """
        for name, opt in zip(self.branch_names, self.optimizers):
            for group in opt.param_groups:
                yield name, group

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = None
        for i, opt in enumerate(self.optimizers):
            loss = opt.step(closure if i == 0 else None)
        return loss

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        optimizers = state_dict["optimizers"]
        if len(optimizers) != len(self.optimizers):
            raise ValueError(
                "loaded optimizer state has a different number of branches")
        for opt, sub_state in zip(self.optimizers, optimizers):
            opt.load_state_dict(sub_state)
        self.param_groups = [
            group for opt in self.optimizers for group in opt.param_groups
        ]
