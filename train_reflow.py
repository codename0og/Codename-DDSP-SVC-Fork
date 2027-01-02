import os
import argparse
import math
import random
import numpy as np
import torch

from torch.optim import lr_scheduler

from optimizer.muon import Muon_AdamW
from optimizer.multi import MultiOptimizer
from optimizer.schedule_free import ScheduleFreeWrapper, parse_schedule_free_config
from optimizer.warmup import LinearWarmupScheduler, parse_linear_warmup_steps

from logger import utils

from reflow.data_loaders import get_data_loaders
from reflow.timbre_loss import build_timbre_loss, parse_timbre_config
from reflow.vocoder import Vocoder, Unit2Wav


class DecayLR:
    """
    Cosine / linear LR decay to a floor, held constant after `total_steps`.

    The floor is either `min_lr_ratio * base_lr` (relative, default)
    or an absolute `min_lr` (when provided).
    Step index is the number of completed optimizer updates, 
    so step 0 has the full base LR and step `total_steps` is at the floor.

    This also makes resuming from a checkpoint saved at global_step N continue on the same schedule point.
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
            if isinstance(min_lr, (list, tuple)):
                min_lrs = [float(v) for v in min_lr]
                if len(min_lrs) != len(self.base_lrs):
                    raise ValueError("min_lr sequence must match the number of param groups")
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


class NoopScheduler:
    """
    Placeholder for solver's scheduler.step() calls.

    Schedule-Free averaging replaces the LR schedule;
    the wrapped optimizer's base LR stays constant, so there is no schedule to advance.
    """
    def step(self):
        return None


def parse_freeze_flags(args):
    freeze_ddsp = bool(args.train.get('freeze_ddsp', False))
    freeze_reflow = bool(args.train.get('freeze_reflow', False))
    if freeze_ddsp and freeze_reflow:
        raise ValueError(" [x] freeze_ddsp and freeze_reflow cannot both be true")
    return freeze_ddsp, freeze_reflow


def apply_branch_freeze(model, freeze_ddsp, freeze_reflow):
    """Freeze one model branch in place (no grads, excluded from optimizer)."""
    if not (freeze_ddsp or freeze_reflow):
        return
    if not (hasattr(model, 'ddsp_model') and hasattr(model, 'reflow_model')):
        raise ValueError(" [x] freeze_ddsp/freeze_reflow require a model with ddsp_model and reflow_model")
    if freeze_ddsp:
        for p in model.ddsp_model.parameters():
            p.requires_grad_(False)
    if freeze_reflow:
        for p in model.reflow_model.parameters():
            p.requires_grad_(False)


def parse_args(args=None, namespace=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        help="path to the config file"
    )
    return parser.parse_args(args=args, namespace=namespace)


if __name__ == '__main__':
    # parse commands
    cmd = parse_args()

    # load config
    args = utils.load_config(cmd.config)
    print(' > config:', cmd.config)
    print(' >    exp:', args.env.expdir)
    freeze_ddsp, freeze_reflow = parse_freeze_flags(args)
    freeze_enabled = freeze_ddsp or freeze_reflow
    linear_warmup_steps = parse_linear_warmup_steps(args.train)
    sf_cfg = parse_schedule_free_config(args.train)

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
            reflow_dropout=float(args.model.get('reflow_dropout', 0.0))
        )
    else:
        raise ValueError(f" [x] Unknown Model: {args.model.type}")

    # Optional branch freeze
    apply_branch_freeze(model, freeze_ddsp, freeze_reflow)
    if freeze_enabled:
        frozen_name = 'ddsp' if freeze_ddsp else 'reflow'
        train_name = 'reflow' if freeze_ddsp else 'ddsp'
        print(f' > freeze: {frozen_name} frozen; training {train_name} only')

    # device
    if args.device == 'cuda':
        torch.cuda.set_device(args.env.gpu_id)
    model.to(args.device)

    # Optional frozen timbre auxiliary loss on the DDSP waveform.
    timbre_criterion = None
    timbre_cfg = parse_timbre_config(args.train)
    if timbre_cfg is not None:
        if freeze_ddsp:
            print(' > timbre_loss: ignored because freeze_ddsp is true')
        else:
            timbre_criterion = build_timbre_loss(args, device=args.device)
            print(f' > timbre_loss: weight {timbre_cfg["weight"]:g}, '
                  f'warmup {timbre_cfg["warmup_steps"]} steps, '
                  f'max_samples {timbre_cfg["max_samples"]}, '
                  f'embedder ReDimNet2 B4-LM (vox2)')

    # load parameters Per-branch learning rates.
    lr_default = args.train.get('lr', None)
    lr_ddsp = args.train.get('lr_ddsp', lr_default)
    lr_reflow = args.train.get('lr_reflow', lr_default)
    if lr_ddsp is None and lr_reflow is None:
        raise ValueError(" [x] set train.lr_ddsp and/or train.lr_reflow (legacy train.lr is used as the fallback)")
    lr_ddsp = float(lr_reflow if lr_ddsp is None else lr_ddsp)
    lr_reflow = float(lr_ddsp if lr_reflow is None else lr_reflow)

    muon_args = {'weight_decay': args.train.weight_decay}
    adamw_args = {'weight_decay': 0}
    if hasattr(model, 'ddsp_model') and hasattr(model, 'reflow_model'):
        branch_optimizers = []
        branch_names = []
        base_lrs = {}
        if not freeze_ddsp:
            branch_optimizers.append(
                Muon_AdamW(model.ddsp_model, muon_args=muon_args, adamw_args=adamw_args))
            branch_names.append('ddsp')
            base_lrs['ddsp'] = lr_ddsp
        if not freeze_reflow:
            branch_optimizers.append(
                Muon_AdamW(model.reflow_model, muon_args=muon_args, adamw_args=adamw_args))
            branch_names.append('reflow')
            base_lrs['reflow'] = lr_reflow
    else:
        # Unknown architecture (keep a single branch so training still works.)
        branch_optimizers = [Muon_AdamW(model, muon_args=muon_args, adamw_args=adamw_args)]
        branch_names = ['all']
        base_lrs = {'all': lr_ddsp}
    scheduler_name = str(args.train.get('scheduler', 'step')).lower()
    if scheduler_name not in ('step', 'cosine', 'linear', 'sf'):
        raise ValueError(
            f" [x] Unknown scheduler: {scheduler_name} "
            "(expected 'step', 'cosine', 'linear' or 'sf')")

    base_optimizer = MultiOptimizer(branch_optimizers, names=branch_names)
    if scheduler_name == 'sf':
        # Schedule-Free is a wrapper around the existing branch optimizers, not a DecayLR schedule:
        # it must exist before load_model so saved Schedule-Free z-state can be restored by optimizer.load_state_dict.
        optimizer = ScheduleFreeWrapper(
            base_optimizer,
            beta=sf_cfg['sf_beta'],
            r=sf_cfg['sf_r'],
            weight_lr_power=sf_cfg['sf_weight_lr_power'])
    else:
        optimizer = base_optimizer
    initial_global_step, model, optimizer = utils.load_model(
        args.env.expdir, model, optimizer, device=args.device,
        load_optimizer=not freeze_enabled)
    if freeze_enabled:
        # A frozen-branch run starts a fresh trajectory: 
        # ignore the checkpoint global step (and optimizer state) even if model_0.pt carries a step.
        if initial_global_step != 0:
            print(f' > freeze: ignoring checkpoint global_step '
                  f'{initial_global_step}; starting at step 0')
        else:
            print(' > freeze: starting at step 0')
        initial_global_step = 0

    # Materialise (branch, group) once:
    # MultiOptimizer.param_groups is the flat concatenation of the branches, so per-branch LRs are just per-group LRs.
    branch_groups = list(optimizer.groups_with_branch())
    lr_desc = ', '.join(f'{name}={base_lrs[name]:g}' for name, _ in branch_groups)

    if scheduler_name == 'sf':
        for name, param_group in branch_groups:
            param_group['initial_lr'] = base_lrs[name]
            param_group['lr'] = base_lrs[name]
            param_group['k'] = int(param_group.get('k', 0))
            param_group['weight_sum'] = float(param_group.get('weight_sum', 0.0))
            param_group['lr_max'] = float(param_group.get('lr_max', 0.0))
        scheduler = NoopScheduler()
        print(f' > lr schedule (sf): {lr_desc}, beta {sf_cfg["sf_beta"]:g}, '
              f'r {sf_cfg["sf_r"]:g}, '
              f'weight_lr_power {sf_cfg["sf_weight_lr_power"]:g}, '
              'no decay (Schedule-Free averaging)')

    elif scheduler_name == 'step':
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
                         "(expected 'step', 'cosine', 'linear' or 'sf')")

    if linear_warmup_steps > 0:
        scheduler = LinearWarmupScheduler(
            optimizer, scheduler, linear_warmup_steps,
            initial_step=initial_global_step)
        warmup_lr_desc = ', '.join(
            f'{name}={base_lrs[name] * scheduler.scale():g}'
            for name, _ in branch_groups)
        print(f' > linear lr warmup: {linear_warmup_steps} step(s), '
              f'starting from completed step {initial_global_step} '
              f'(first-update lr: {warmup_lr_desc})')

    # datas
    loader_train, loader_valid = get_data_loaders(
        args, whole_audio=False, load_audio=timbre_criterion is not None)

    # run
    train(args, initial_global_step, model, optimizer, scheduler, vocoder, loader_train, loader_valid,
          timbre_criterion=timbre_criterion)
