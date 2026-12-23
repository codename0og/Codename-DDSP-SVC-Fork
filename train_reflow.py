import os
import argparse
import math
import random
import numpy as np
import torch
from torch.optim import lr_scheduler
from optimizer.muon import Muon_AdamW
from optimizer.multi import MultiOptimizer
from logger import utils
from reflow.data_loaders import get_data_loaders
from reflow.vocoder import Vocoder, Unit2Wav


class DecayLR:
    """Cosine / linear LR decay to a floor, held constant after `total_steps`.

    The floor is either `min_lr_ratio * base_lr` (relative, default) or an
    absolute `min_lr` (when provided). Step index is the number of completed
    optimizer updates, so step 0 has the full base LR and step `total_steps`
    is at the floor. This also makes resuming from a checkpoint saved at
    global_step N continue on the same schedule point.
    """

    def __init__(self, optimizer, schedule, total_steps, min_lr_ratio=0.02,
                 initial_step=0, min_lr=None, decay_start=0):
        if schedule not in ('cosine', 'linear'):
            raise ValueError(f"unsupported DecayLR schedule: {schedule}")
        if total_steps <= 0:
            raise ValueError("decay_step must be > 0")
        if not (0 <= decay_start < total_steps):
            raise ValueError("decay_start must satisfy 0 <= decay_start < decay_step")
        if not (0.0 <= min_lr_ratio < 1.0):
            raise ValueError("min_lr_ratio must be in [0, 1)")
        self.optimizer = optimizer
        self.schedule = schedule
        self.total_steps = int(total_steps)
        self.decay_start = int(decay_start)
        self.min_lr_ratio = float(min_lr_ratio)
        self.step_index = int(initial_step)
        self.base_lrs = [float(pg['initial_lr']) for pg in optimizer.param_groups]
        if min_lr is not None:
            # Accept either one absolute floor for every group or one per group
            # (e.g. a separate floor for the DDSP and ReFlow branches).
            if isinstance(min_lr, (list, tuple)):
                min_lrs = [float(v) for v in min_lr]
                if len(min_lrs) != len(self.base_lrs):
                    raise ValueError(
                        "min_lr sequence must match the number of param groups")
            else:
                min_lrs = [float(min_lr)] * len(self.base_lrs)
            if any(v < 0.0 for v in min_lrs):
                raise ValueError("min_lr must be >= 0")
            if any(floor > base_lr for floor, base_lr in zip(min_lrs, self.base_lrs)):
                raise ValueError("min_lr must be <= lr for every param group")
            self.min_lrs = min_lrs
        else:
            self.min_lrs = [base_lr * self.min_lr_ratio for base_lr in self.base_lrs]
        self._apply()

    def _shape(self, step):
        if step <= self.decay_start:
            return 1.0
        progress = min((step - self.decay_start) / (self.total_steps - self.decay_start), 1.0)
        if self.schedule == 'cosine':
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - progress

    def _apply(self):
        shape = self._shape(self.step_index)
        for param_group, base_lr, min_lr in zip(
                self.optimizer.param_groups, self.base_lrs, self.min_lrs):
            param_group['lr'] = min_lr + (base_lr - min_lr) * shape

    def step(self):
        self.step_index += 1
        self._apply()


def parse_args(args=None, namespace=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        help="path to the config file")
    return parser.parse_args(args=args, namespace=namespace)


if __name__ == '__main__':
    # parse commands
    cmd = parse_args()
    
    # load config
    args = utils.load_config(cmd.config)
    print(' > config:', cmd.config)
    print(' >    exp:', args.env.expdir)

    # seed
    train_seed = args.train.get('seed', None)
    if train_seed is not None:
        train_seed = int(train_seed)
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_seed)
        print(' >   seed:', train_seed)
    
    # load vocoder
    vocoder = Vocoder(args.vocoder.type, args.vocoder.ckpt, device=args.device)
    
    # load model
    if args.model.type == 'RectifiedFlow':
        from reflow.solver import train
        model = Unit2Wav(
                    args.data.sampling_rate,
                    args.data.block_size,
                    args.model.win_length,
                    args.data.encoder_out_channels, 
                    args.model.n_spk,
                    args.model.use_norm,
                    args.model.use_attention,
                    args.model.use_pitch_aug,
                    vocoder.dimension,
                    args.model.n_aux_layers,
                    args.model.n_aux_chans,
                    args.model.n_layers,
                    args.model.n_chans,
                    conv_dropout=float(args.model.get('conv_dropout', 0.0)),
                    atten_dropout=float(args.model.get('atten_dropout', 0.1)),
                    drop_path=float(args.model.get('drop_path', 0.0)),
                    reflow_dropout=float(args.model.get('reflow_dropout', 0.0)))
                    
    else:
        raise ValueError(f" [x] Unknown Model: {args.model.type}")
    
    # device
    if args.device == 'cuda':
        torch.cuda.set_device(args.env.gpu_id)
    model.to(args.device)
    
    # load parameters
    # Per-branch learning rates. DDSP is a deterministic conditioning branch
    # (mel/L2 regression) and tolerates only small LRs on tiny datasets, while
    # the ReFlow branch is generative and can take a much larger LR. Splitting
    # them lets one run train both without the DDSP branch self-destructing.
    lr_default = args.train.get('lr', None)
    lr_ddsp = args.train.get('lr_ddsp', lr_default)
    lr_reflow = args.train.get('lr_reflow', lr_default)
    if lr_ddsp is None and lr_reflow is None:
        raise ValueError(" [x] set train.lr_ddsp and/or train.lr_reflow "
                         "(legacy train.lr is used as the fallback)")
    lr_ddsp = float(lr_reflow if lr_ddsp is None else lr_ddsp)
    lr_reflow = float(lr_ddsp if lr_reflow is None else lr_reflow)

    muon_args = {'weight_decay': args.train.weight_decay}
    adamw_args = {'weight_decay': 0}
    if hasattr(model, 'ddsp_model') and hasattr(model, 'reflow_model'):
        branch_optimizers = [
            Muon_AdamW(model.ddsp_model, muon_args=muon_args, adamw_args=adamw_args),
            Muon_AdamW(model.reflow_model, muon_args=muon_args, adamw_args=adamw_args),
        ]
        branch_names = ['ddsp', 'reflow']
        base_lrs = {'ddsp': lr_ddsp, 'reflow': lr_reflow}
    else:
        # Unknown architecture: keep a single branch so training still works.
        branch_optimizers = [
            Muon_AdamW(model, muon_args=muon_args, adamw_args=adamw_args)
        ]
        branch_names = ['all']
        base_lrs = {'all': lr_ddsp}
    optimizer = MultiOptimizer(branch_optimizers, names=branch_names)
    initial_global_step, model, optimizer = utils.load_model(args.env.expdir, model, optimizer, device=args.device)

    # Materialise (branch, group) once: MultiOptimizer.param_groups is the flat
    # concatenation of the branches, so per-branch LRs are just per-group LRs.
    branch_groups = list(optimizer.groups_with_branch())
    lr_desc = ', '.join(f'{name}={base_lrs[name]:g}' for name, _ in branch_groups)

    scheduler_name = str(args.train.get('scheduler', 'step')).lower()
    if scheduler_name == 'step':
        for name, param_group in branch_groups:
            base_lr = base_lrs[name]
            param_group['initial_lr'] = base_lr
            param_group['lr'] = base_lr * args.train.gamma ** max((initial_global_step - 2) // args.train.decay_step, 0)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=args.train.decay_step, gamma=args.train.gamma, last_epoch=initial_global_step-2)
        print(f' > lr (step): {lr_desc}, gamma {args.train.gamma:g} '
              f'every {args.train.decay_step} steps')
    elif scheduler_name in ('cosine', 'linear'):
        decay_steps = int(args.train.get('decay_step', 4000))
        decay_start = int(args.train.get('decay_start', 0))
        min_lr_ratio = float(args.train.get('min_lr_ratio', 0.02))
        min_lr_default = args.train.get('min_lr', None)
        if decay_start < 0 or decay_start >= decay_steps:
            raise ValueError("decay_start must satisfy 0 <= decay_start < decay_step")
        for name, param_group in branch_groups:
            param_group['initial_lr'] = base_lrs[name]
            param_group['lr'] = base_lrs[name]
        min_lrs = [
            args.train.get(f'min_lr_{name}', min_lr_default)
            for name, _ in branch_groups
        ]
        if all(v is not None for v in min_lrs):
            min_lr_arg = [float(v) for v in min_lrs]
            floor_desc = ', '.join(
                f'{name}={floor:g}'
                for (name, _), floor in zip(branch_groups, min_lr_arg))
        elif all(v is None for v in min_lrs):
            min_lr_arg = None
            floor_desc = ', '.join(
                f'{name}={base_lrs[name] * min_lr_ratio:g}'
                for name, _ in branch_groups)
            floor_desc += f' (ratio {min_lr_ratio:g})'
        else:
            raise ValueError(
                "set min_lr (or min_lr_ddsp/min_lr_reflow) for every branch")
        scheduler = DecayLR(optimizer, scheduler_name, decay_steps, min_lr_ratio,
                            initial_step=initial_global_step, min_lr=min_lr_arg,
                            decay_start=decay_start)
        hold_desc = f' (hold until step {decay_start})' if decay_start > 0 else ''
        print(f' > lr schedule ({scheduler_name}): {lr_desc} -> {floor_desc} '
              f'over {decay_steps} steps{hold_desc} (floor held afterwards)')
    else:
        raise ValueError(f" [x] Unknown scheduler: {scheduler_name} "
                         "(expected 'step', 'cosine' or 'linear')")
                        
    # datas
    loader_train, loader_valid = get_data_loaders(args, whole_audio=False)
    
    # run
    train(args, initial_global_step, model, optimizer, scheduler, vocoder, loader_train, loader_valid)
    
