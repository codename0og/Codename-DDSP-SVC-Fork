import argparse
import random

import numpy as np
import torch
from torch.optim import lr_scheduler

from optimizer.muon import Muon_AdamW
from optimizer.multi import MultiOptimizer
from optimizer.schedule_free import ScheduleFreeWrapper, parse_schedule_free_config
from optimizer.warmup import LinearWarmupScheduler, parse_linear_warmup_steps

from logger import utils

from reflow.born_again import (
    BornAgainDistiller,
    build_unit2wav,
    parse_born_again_config,
)
from reflow.data_loaders import get_data_loaders
from reflow.timbre_loss import build_timbre_loss, parse_timbre_config
from reflow.vocoder import Vocoder

from train_reflow import (
    DecayLR,
    NoopScheduler,
    apply_branch_freeze,
    parse_freeze_flags,
)


def parse_args(args=None, namespace=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        help="path to the Born-Again config file",
    )
    return parser.parse_args(args=args, namespace=namespace)


if __name__ == '__main__':
    cmd = parse_args()

    # Load config and validate Born-Again settings before touching models.
    args = utils.load_config(cmd.config)
    print(' > config:', cmd.config)
    print(' >    exp:', args.env.expdir)
    ba_cfg = parse_born_again_config(args)
    freeze_ddsp, freeze_reflow = parse_freeze_flags(args)
    freeze_enabled = freeze_ddsp or freeze_reflow
    linear_warmup_steps = parse_linear_warmup_steps(args.train)
    sf_cfg = parse_schedule_free_config(args.train)

    amp_dtype_name = str(args.train.get('amp_dtype', 'fp32')).lower()
    amp_dtype_map = {
        'fp32': None,
        'fp16': torch.float16,
        'bf16': torch.bfloat16,
    }
    if amp_dtype_name not in amp_dtype_map:
        raise ValueError(' [x] Unknown amp_dtype: ' + amp_dtype_name)
    amp_dtype = amp_dtype_map[amp_dtype_name]

    # Seed (same convention as train_reflow.py).
    train_seed = args.train.get('seed', None)
    if train_seed is not None:
        train_seed = int(train_seed)
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_seed)
        print(' >   seed:', train_seed)

    # Load vocoder.
    vocoder = Vocoder(args.vocoder.type, args.vocoder.ckpt, device=args.device)

    # Student model uses the normal main-config architecture.
    model = build_unit2wav(args, vocoder, args.model)

    # Optional branch freeze (same semantics as train_reflow.py).
    apply_branch_freeze(model, freeze_ddsp, freeze_reflow)
    if freeze_enabled:
        frozen_name = 'ddsp' if freeze_ddsp else 'reflow'
        train_name = 'reflow' if freeze_ddsp else 'ddsp'
        print(f' > freeze: {frozen_name} frozen; training {train_name} only')

    # Distillation into a frozen branch is a no-op; disable it explicitly so
    # the branch is not asked to backpropagate through frozen outputs.
    if freeze_ddsp and ba_cfg['ddsp_weight'] > 0.0:
        print(' > born_again: ddsp distillation disabled because freeze_ddsp is true')
        ba_cfg['ddsp_weight'] = 0.0
    if freeze_reflow and ba_cfg['reflow_weight'] > 0.0:
        print(' > born_again: reflow distillation disabled because freeze_reflow is true')
        ba_cfg['reflow_weight'] = 0.0
    if float(args.model.get('t_start', 0.0)) >= 1.0 and ba_cfg['reflow_weight'] > 0.0:
        print(' > born_again: reflow distillation disabled because model.t_start >= 1.0')
        ba_cfg['reflow_weight'] = 0.0
    if ba_cfg['ddsp_weight'] == 0.0 and ba_cfg['reflow_weight'] == 0.0:
        raise ValueError(
            ' [x] no Born-Again distillation term remains after freeze/t_start checks')

    # Device.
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

    # Load teachers and build the distiller. Teachers stay outside the student
    # model, optimizer and saved checkpoints.
    born_again = BornAgainDistiller(
        ba_cfg, args, vocoder, device=args.device, amp_dtype=amp_dtype)

    # Per-branch optimizer and LR schedule (mirrors train_reflow.py).
    lr_default = args.train.get('lr', None)
    lr_ddsp = args.train.get('lr_ddsp', lr_default)
    lr_reflow = args.train.get('lr_reflow', lr_default)
    if lr_ddsp is None and lr_reflow is None:
        raise ValueError(
            " [x] set train.lr_ddsp and/or train.lr_reflow "
            "(legacy train.lr is used as the fallback)")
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
        if initial_global_step != 0:
            print(f' > freeze: ignoring checkpoint global_step '
                  f'{initial_global_step}; starting at step 0')
        else:
            print(' > freeze: starting at step 0')
        initial_global_step = 0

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
        scheduler = lr_scheduler.StepLR(
            optimizer, step_size=args.train.decay_step, gamma=args.train.gamma,
            last_epoch=initial_global_step - 2)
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
        scheduler = DecayLR(
            optimizer, scheduler_name, decay_steps, min_lr_ratio,
            initial_step=initial_global_step, min_lr=min_lr_arg,
            decay_start=decay_start)
        hold_desc = f' (hold until step {decay_start})' if decay_start > 0 else ''
        print(f' > lr schedule ({scheduler_name}): {lr_desc} -> {floor_desc} '
              f'over {decay_steps} steps{hold_desc} (floor held afterwards)')
    else:
        raise ValueError(
            f" [x] Unknown scheduler: {scheduler_name} "
            "(expected 'step', 'cosine', 'linear' or 'sf')")

    if linear_warmup_steps > 0:
        scheduler = LinearWarmupScheduler(
            optimizer, scheduler, linear_warmup_steps,
            initial_step=initial_global_step)
        print(f' > linear lr warmup: {linear_warmup_steps} step(s), '
              f'starting from completed step {initial_global_step}')

    # Data.
    loader_train, loader_valid = get_data_loaders(
        args, whole_audio=False, load_audio=timbre_criterion is not None)

    # Run the standard training/validation loop with the BA distillation hook.
    from reflow.solver import train
    train(args, initial_global_step, model, optimizer, scheduler, vocoder,
          loader_train, loader_valid, timbre_criterion=timbre_criterion,
          born_again=born_again)
