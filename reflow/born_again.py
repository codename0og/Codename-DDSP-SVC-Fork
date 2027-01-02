import contextlib
import math
import os
import re

import torch
import torch.nn.functional as F

from .vocoder import Unit2Wav


_ARCH_RE = re.compile(
    r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*-\s*(\d+)\s*[xX×]\s*(\d+)\s*$"
)
_ARCH_KEYS = ("n_aux_layers", "n_aux_chans", "n_layers", "n_chans")
_MODEL_DIMS = (
    "n_aux_layers",
    "n_aux_chans",
    "n_layers",
    "n_chans",
)
_TEACHER_BOOL_KEYS = (
    "use_norm",
    "use_attention",
    "use_pitch_aug",
)


def parse_arch(value):
    match = _ARCH_RE.match(str(value))
    if match is None:
        raise ValueError(
            f"invalid teacher arch {value!r}; expected 'LAYERSxCHANS-LAYERSxCHANS' "
            "(for example '6x512-6x1024' for a 6x512 DDSP + 6x1024 ReFlow model)"
        )
    return {key: int(v) for key, v in zip(_ARCH_KEYS, match.groups())}


def parse_born_again_config(args):
    """Validate and normalize the ``born_again`` section of the config."""
    cfg = args.get("born_again", None) if isinstance(args, dict) else None
    if not cfg:
        raise ValueError(" [x] train_ba.py requires a born_again section in the config")
    cfg = dict(cfg)

    teachers_raw = cfg.get("teachers", None)
    if not isinstance(teachers_raw, list) or len(teachers_raw) == 0:
        raise ValueError(" [x] born_again.teachers must be a non-empty list")

    base_model_cfg = dict(args.model)
    teachers = []
    seen_names = set()
    weight_sum = 0.0

    for index, raw in enumerate(teachers_raw):
        if not isinstance(raw, dict):
            raise ValueError(f" [x] born_again.teachers[{index}] must be a mapping")
        spec = dict(raw)
        ckpt = spec.get("ckpt", spec.get("path", None))
        if not ckpt:
            raise ValueError(
                f" [x] born_again.teachers[{index}] is missing ckpt/path")
        name = str(spec.get("name", f"teacher_{index + 1}"))
        if name in seen_names:
            raise ValueError(f" [x] duplicate born_again teacher name: {name}")
        seen_names.add(name)

        weight = float(spec.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f" [x] born_again.teachers[{index}].weight must be > 0")
        weight_sum += weight

        model_cfg = dict(base_model_cfg)
        for key in _MODEL_DIMS:
            if spec.get(key, None) is not None:
                model_cfg[key] = int(spec[key])

        arch_value = spec.get("arch", None)
        if arch_value is not None:
            parsed = parse_arch(arch_value)
            for key, value in parsed.items():
                explicit = spec.get(key, None)
                if explicit is not None and int(explicit) != value:
                    raise ValueError(
                        f" [x] teacher '{name}': arch {arch_value!r} disagrees "
                        f"with explicit {key}={explicit}")
                model_cfg[key] = value

        for key in _TEACHER_BOOL_KEYS:
            if spec.get(key, None) is not None:
                model_cfg[key] = bool(spec[key])
        if spec.get("n_spk", None) is not None:
            model_cfg["n_spk"] = int(spec["n_spk"])

        # Teachers are always evaluated in eval mode; keep their construction
        # free of dropout/drop_path so checkpoints load identically either way.
        model_cfg["conv_dropout"] = 0.0
        model_cfg["atten_dropout"] = 0.0
        model_cfg["drop_path"] = 0.0
        model_cfg["reflow_dropout"] = 0.0

        teachers.append({
            "name": name,
            "ckpt": str(ckpt),
            "weight": weight,
            "model_cfg": model_cfg,
        })

    for teacher in teachers:
        teacher["weight"] = teacher["weight"] / weight_sum

    ddsp_weight = float(cfg.get("ddsp_weight", 0.5))
    reflow_weight = float(cfg.get("reflow_weight", 0.2))
    if not math.isfinite(ddsp_weight) or ddsp_weight < 0.0:
        raise ValueError(" [x] born_again.ddsp_weight must be >= 0")
    if not math.isfinite(reflow_weight) or reflow_weight < 0.0:
        raise ValueError(" [x] born_again.reflow_weight must be >= 0")
    if ddsp_weight == 0.0 and reflow_weight == 0.0:
        raise ValueError(
            " [x] born_again needs ddsp_weight and/or reflow_weight > 0")

    warmup_steps = int(cfg.get("warmup_steps", 0))
    if warmup_steps < 0:
        raise ValueError(" [x] born_again.warmup_steps must be >= 0")

    margin = float(cfg.get("margin", 0.0))
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(" [x] born_again.margin must be >= 0")

    return {
        "teachers": teachers,
        "ddsp_weight": ddsp_weight,
        "reflow_weight": reflow_weight,
        "warmup_steps": warmup_steps,
        "selective": bool(cfg.get("selective", True)),
        "margin": margin,
    }


def build_unit2wav(args, vocoder, model_cfg=None):
    """Build a ``Unit2Wav`` from the main config plus optional model overrides."""
    cfg = dict(args.model)
    if model_cfg is not None:
        cfg.update(dict(model_cfg))
    if args.model.type != "RectifiedFlow":
        raise ValueError(f" [x] Unknown Model: {args.model.type}")
    return Unit2Wav(
        args.data.sampling_rate,
        args.data.block_size,
        int(cfg.get("win_length", 2048)),
        args.data.encoder_out_channels,
        int(cfg.get("n_spk", 1)),
        bool(cfg.get("use_norm", False)),
        bool(cfg.get("use_attention", False)),
        bool(cfg.get("use_pitch_aug", False)),
        vocoder.dimension,
        int(cfg.get("n_aux_layers", 3)),
        int(cfg.get("n_aux_chans", 256)),
        int(cfg.get("n_layers", 6)),
        int(cfg.get("n_chans", 512)),
        conv_dropout=float(cfg.get("conv_dropout", 0.0)),
        atten_dropout=float(cfg.get("atten_dropout", 0.1)),
        drop_path=float(cfg.get("drop_path", 0.0)),
        reflow_dropout=float(cfg.get("reflow_dropout", 0.0)),
    )


def _resolve_teacher_checkpoint(path):
    if os.path.isdir(path):
        candidates = []
        for filename in os.listdir(path):
            match = re.fullmatch(r"model_(\d+)\.pt", filename)
            if match is not None:
                candidates.append((int(match.group(1)), filename))
        if not candidates:
            raise FileNotFoundError(
                f" [x] teacher directory contains no model_<step>.pt: {path}")
        candidates.sort()
        path = os.path.join(path, candidates[-1][1])
    if not os.path.isfile(path):
        raise FileNotFoundError(f" [x] teacher checkpoint not found: {path}")
    return path


def _load_teacher(teacher_cfg, args, vocoder, device):
    model = build_unit2wav(args, vocoder, teacher_cfg["model_cfg"])
    ckpt_path = _resolve_teacher_checkpoint(teacher_cfg["ckpt"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(
            f" [x] unexpected teacher checkpoint format in {ckpt_path} "
            "(expected a dict with a 'model' state_dict)")
    try:
        model.load_state_dict(ckpt["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f" [x] failed to load teacher '{teacher_cfg['name']}' from "
            f"{ckpt_path}. Check its born_again arch/model dimensions "
            f"against the checkpoint. Original error:\n{exc}"
        ) from exc
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, ckpt_path


class BornAgainDistiller:
    """Frozen multi-teacher output/velocity distillation."""

    def __init__(self, cfg, args, vocoder, device, amp_dtype=None):
        self.cfg = cfg
        self.vocoder = vocoder
        self.device = torch.device(device)
        self.ddsp_weight = float(cfg["ddsp_weight"])
        self.reflow_weight = float(cfg["reflow_weight"])
        self.warmup_steps = int(cfg["warmup_steps"])
        self.selective = bool(cfg["selective"])
        self.margin = float(cfg["margin"])
        self.amp_dtype = amp_dtype

        self.names = []
        self.prior_weights = []
        self.models = []
        for teacher_cfg in cfg["teachers"]:
            model, ckpt_path = _load_teacher(
                teacher_cfg, args, vocoder, self.device)
            self.names.append(teacher_cfg["name"])
            self.prior_weights.append(float(teacher_cfg["weight"]))
            self.models.append(model)
            print(
                f" [Born-Again] teacher {teacher_cfg['name']}: "
                f"weight {teacher_cfg['weight']:.3f} | {ckpt_path}")

        mode = "selective" if self.selective else "fixed"
        print(
            f" [Born-Again] ddsp_weight={self.ddsp_weight:g}, "
            f"reflow_weight={self.reflow_weight:g}, "
            f"warmup={self.warmup_steps}, mode={mode}"
        )

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype)

    def weight_at(self, step):
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, max(0.0, float(step) / float(self.warmup_steps)))

    def prepare_batch(self, data):
        """Run frozen teacher DDSP branches once per batch.

        Returns cached teacher mels/errors, or None when DDSP distillation is
        disabled.
        """
        if self.ddsp_weight <= 0.0:
            return None

        with torch.no_grad(), self._autocast():
            units = data["units"].float()
            f0 = data["f0"].float()
            volume = data["volume"].float()
            spk_id = data["spk_id"]
            aug_shift = data.get("aug_shift", None)
            gt_mel = data["mel"].float()

            mels = []
            errors = []
            for model in self.models:
                ddsp_wav, _ = model.ddsp_model(
                    units, f0, volume,
                    spk_id=spk_id,
                    aug_shift=aug_shift,
                    infer=True,
                )
                mel = self.vocoder.extract(ddsp_wav).float()
                if mel.shape != gt_mel.shape:
                    raise RuntimeError(
                        f" [x] teacher DDSP mel shape {tuple(mel.shape)} "
                        f"does not match GT mel shape {tuple(gt_mel.shape)}")
                err = F.mse_loss(
                    mel, gt_mel, reduction="none"
                ).mean(dim=(1, 2))
                mels.append(mel)
                errors.append(err)
        return {"mels": mels, "errors": errors}

    def _effective_weights(self, teacher_errors, student_error):
        """Per-sample teacher weights; returns (weights, active_mask)."""
        if self.selective:
            masks = [
                (err < student_error - self.margin).float()
                for err in teacher_errors
            ]
        else:
            masks = [torch.ones_like(student_error) for _ in teacher_errors]

        effective = [
            mask * prior
            for mask, prior in zip(masks, self.prior_weights)
        ]
        denominator = sum(effective)
        active = denominator > 0.0
        safe_denominator = denominator.clamp_min(1e-12)
        weights = [
            value / safe_denominator * active.float()
            for value in effective
        ]
        return weights, active

    def _mean_teacher_weights(self, weights, active):
        active_f = active.float()
        total = active_f.sum().clamp_min(1.0)
        return {
            name: float((weight * active_f).sum().item() / total.item())
            for name, weight in zip(self.names, weights)
        }

    def __call__(self, step, ddsp_mel, reflow_state, teacher_cache, gt_mel):
        scale = self.weight_at(step)
        ddsp_kd_weight = self.ddsp_weight * scale
        reflow_kd_weight = self.reflow_weight * scale

        zero = ddsp_mel.float().new_zeros(())
        ddsp_kd = zero
        reflow_kd = zero
        teacher_stats = {}

        if self.ddsp_weight > 0.0:
            if teacher_cache is None:
                raise RuntimeError(
                    " [x] Born-Again DDSP cache missing; prepare_batch was not called")
            student_mel = ddsp_mel.float()
            gt = gt_mel.float()
            student_err = F.mse_loss(
                student_mel.detach(), gt, reduction="none"
            ).mean(dim=(1, 2))

            ddsp_errors = [e.to(student_err.device) for e in teacher_cache["errors"]]
            weights, active = self._effective_weights(
                ddsp_errors, student_err)
            target = sum(
                w[:, None, None] * teacher_mel
                for w, teacher_mel in zip(weights, teacher_cache["mels"])
            )
            per_sample = ((student_mel - target) ** 2).mean(dim=(1, 2))
            ddsp_kd = (per_sample * active.float()).mean()
            teacher_stats = self._mean_teacher_weights(weights, active)

        if self.reflow_weight > 0.0 and reflow_state is not None:
            cond = reflow_state["cond"]
            x_t = reflow_state["x_t"]
            t = reflow_state["t"]
            v_pred = reflow_state["v_pred"].float()
            v_target = reflow_state["v_target"].float()
            student_err = (
                (v_pred.detach() - v_target) ** 2
            ).mean(dim=(1, 2, 3))

            teacher_vs = []
            teacher_errors = []
            with torch.no_grad():
                for model in self.models:
                    with self._autocast():
                        v_teacher = model.reflow_model.velocity_fn(
                            x_t, 1000.0 * t, cond).float()
                    teacher_vs.append(v_teacher)
                    teacher_errors.append(
                        ((v_teacher - v_target) ** 2).mean(dim=(1, 2, 3))
                    )

            weights, active = self._effective_weights(
                teacher_errors, student_err)
            target = sum(
                w[:, None, None, None] * v_teacher
                for w, v_teacher in zip(weights, teacher_vs)
            )
            per_sample = ((v_pred - target) ** 2).mean(dim=(1, 2, 3))
            reflow_kd = (per_sample * active.float()).mean()
            if self.ddsp_weight <= 0.0:
                teacher_stats = self._mean_teacher_weights(weights, active)

        total = ddsp_kd_weight * ddsp_kd + reflow_kd_weight * reflow_kd
        return {
            "total": total,
            "ddsp": ddsp_kd.detach(),
            "reflow": reflow_kd.detach(),
            "ddsp_weight": ddsp_kd_weight,
            "reflow_weight": reflow_kd_weight,
            "teacher_weights": teacher_stats,
        }
