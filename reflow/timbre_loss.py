from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchaudio.transforms import Resample

from redimnet2 import load_local


_PRETRAINED_CHECKPOINT = (
    Path(__file__).resolve().parent.parent / "pretrain" / "redimnet2" / "b4-vox2-lm.pt"
)


def parse_timbre_config(train_args):
    """Return a validated timbre-loss config, or None when disabled."""
    cfg = train_args.get("timbre_loss", None)
    if not cfg:
        return None

    weight = float(cfg.get("weight", 0.0))
    if weight < 0.0:
        raise ValueError("train.timbre_loss.weight must be >= 0")
    if weight == 0.0:
        return None

    warmup_steps = int(cfg.get("warmup_steps", 0))
    if warmup_steps < 0:
        raise ValueError("train.timbre_loss.warmup_steps must be >= 0")

    max_samples = int(cfg.get("max_samples", 16))
    if max_samples < 0:
        raise ValueError("train.timbre_loss.max_samples must be >= 0")

    return {
        "weight": weight,
        "warmup_steps": warmup_steps,
        "max_samples": max_samples,
    }


def timbre_loss_enabled(train_args):
    return parse_timbre_config(train_args) is not None


def build_timbre_loss(args, device):
    cfg = parse_timbre_config(args.train)
    if cfg is None:
        return None
    return TimbreEmbeddingLoss(
        cfg,
        sample_rate=int(args.data.sampling_rate),
        device=device,
    )


class TimbreEmbeddingLoss:
    """``1 - cosine(embed(ddsp_wav), embed(gt_wav))`` with a frozen embedder."""

    def __init__(self, cfg, sample_rate, device):
        self.weight = float(cfg["weight"])
        self.warmup_steps = int(cfg["warmup_steps"])
        self.max_samples = int(cfg.get("max_samples", 16))
        self.device = torch.device(device)

        self.resampler = Resample(
            orig_freq=int(sample_rate),
            new_freq=16000,
            lowpass_filter_width=64,
        ).to(self.device)

        self.embedder = self._load_embedder(self.device)
        self.embedder.eval()
        for param in self.embedder.parameters():
            param.requires_grad_(False)

    @staticmethod
    def _load_embedder(device):
        if not _PRETRAINED_CHECKPOINT.is_file():
            raise FileNotFoundError(
                "Timbre loss requires the ReDimNet2 checkpoint at "
                f"{_PRETRAINED_CHECKPOINT}. Download b4-vox2-lm.pt from "
                "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b4-vox2-lm.pt "
                "and place it there."
            )
        print(
            " [Timbre Loss] loading frozen ReDimNet2 B4-LM (vox2) "
            f"from {_PRETRAINED_CHECKPOINT}"
        )
        model = load_local(str(_PRETRAINED_CHECKPOINT))
        model.eval()
        return model.to(device)

    def weight_at(self, step):
        if self.warmup_steps <= 0:
            return self.weight
        ramp = min(1.0, max(0.0, float(step) / float(self.warmup_steps)))
        return self.weight * ramp

    def _backbone_checkpointed(self, feat):
        """Run the backbone with per-stage activation checkpointing.

        A 2 s crop of a 45-row batch fits comfortably in 12 GB only when the
        six backbone stages are not all kept alive for backward.
        """
        backbone = self.embedder.backbone
        _, _, _, frames = feat.size()
        feat = feat[..., :(frames // backbone.time_stride) * backbone.time_stride]

        x = backbone.stem(feat)
        if backbone.agg_gnorm:
            x = backbone.stem_gnorm(x)
        outputs_1d = [x]
        for stage_ind in range(backbone.num_stages):
            def run_stage(prev, _stage=stage_ind):
                return tuple(backbone.run_stage(list(prev), _stage))
            outputs_1d.extend(
                checkpoint(run_stage, tuple(outputs_1d), use_reentrant=False))

        x = backbone.fin_wght1d(outputs_1d)
        x = backbone.fin_to2d(x)
        return backbone.head(x)

    def _extract_embedding(self, wav):
        """
        Differentiable equivalent of ReDimNet2Wrap.forward.
        """
        model = self.embedder
        wav = wav.float()

        if getattr(model, "pad_right_samples", None) is not None:
            wav = F.pad(wav, (0, int(model.pad_right_samples)))

        spec = model.spec
        if hasattr(spec, "spec_norm"):
            # torchaudio MelBanks variant
            feat = spec.torchfbank(wav) + 1e-6
            feat = feat.log()
            feat = spec.spec_norm(feat)
        else:
            # TFMelBanks variant used by the released models
            feat = spec.torchfbank(wav) + spec.eps
            feat = feat.log()
            feat = feat - feat.mean(dim=-1, keepdim=True)

        if feat.ndim == 3:
            feat = feat.unsqueeze(1)

        if torch.is_grad_enabled() and feat.requires_grad:
            out = self._backbone_checkpointed(feat)
        else:
            out = model.backbone(feat)

        if out.ndim == 4:
            batch, channels, freqs, frames = out.size()
            out = out.reshape(batch, channels * freqs, frames)
        if getattr(model, "before_pool_offset", None) is not None:
            out = out[:, :, model.before_pool_offset:]

        out = model.linear(model.bn(model.pool(out)))
        if getattr(model, "bn2", None) is not None:
            out = model.bn2(out)
        return F.normalize(out, dim=-1, eps=1e-8)

    def __call__(self, pred_wav, target_wav, aug_shift=None):
        """Return (raw cosine loss, mean cosine), both scalar tensors."""
        device = pred_wav.device

        indices = None
        if aug_shift is not None:
            shift = aug_shift.detach().float().reshape(aug_shift.shape[0], -1)
            indices = torch.nonzero(shift.abs().amax(dim=-1) == 0.0, as_tuple=False).squeeze(1)

        if indices is not None and indices.numel() == 0:
            zero = pred_wav.float().sum() * 0.0
            return zero, pred_wav.new_tensor(0.0)

        if indices is not None:
            if self.max_samples > 0:
                indices = indices[:self.max_samples]
            pred, target = pred_wav[indices], target_wav[indices]
        elif self.max_samples > 0 and pred_wav.shape[0] > self.max_samples:
            pred, target = pred_wav[:self.max_samples], target_wav[:self.max_samples]
        else:
            pred, target = pred_wav, target_wav

        length = min(pred.shape[-1], target.shape[-1])
        pred = pred[..., :length].float()
        target = target[..., :length].to(device=device, dtype=torch.float32)

        with torch.autocast(device_type=device.type, enabled=False):
            pred_16k = self.resampler(pred)
            with torch.no_grad():
                target_16k = self.resampler(target)
                target_emb = self._extract_embedding(target_16k)

            pred_emb = self._extract_embedding(pred_16k)
            cosine = F.cosine_similarity(pred_emb, target_emb, dim=-1, eps=1e-8)
            loss = (1.0 - cosine).mean()

        return loss, cosine.detach().mean()
