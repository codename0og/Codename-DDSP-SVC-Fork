import argparse
import math
import os
import re
import torch


def load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"unexpected checkpoint format in {path}")
    return ckpt


def infer_step(path, fallback):
    m = re.search(r"(\d+)(?=\.[^.]+$)", os.path.basename(path))
    return int(m.group(1)) if m else fallback


def ordinal_weights(n, budget, kernel, decay, sigma):
    if n == 0 or budget <= 0.0:
        return []
    raw = []
    for rank in range(1, n + 1):  # 1 = closest to center (L1/R1), n = farthest
        if kernel == "geom":
            w = decay ** (rank - 1)
        elif kernel == "inv":
            w = 1.0 / (rank ** decay)
        elif kernel == "linear":
            w = max(0.0, (n + 1 - rank) / n)
        elif kernel == "gauss":
            w = math.exp(-0.5 * (rank / sigma) ** 2)
        else:
            raise ValueError(f"unknown kernel: {kernel}")
        raw.append(w)
    total = sum(raw)
    if total <= 0.0:
        raise ValueError("side weights summed to 0; adjust kernel/decay/sigma")
    return [budget * (w / total) for w in raw]


def main():
    parser = argparse.ArgumentParser(
        description="Ordinal distance-weighted merge: L1..Lk < center > R1..Rm.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-center", required=True, help="main/center checkpoint path")
    parser.add_argument("-left", nargs="*", default=[], help="left checkpoints ordered L1 L2 L3 ... (nearest to farthest)")
    parser.add_argument("-right", nargs="*", default=[], help="right checkpoints ordered R1 R2 R3 ... (nearest to farthest)")
    parser.add_argument("-out", required=True, help="output checkpoint path")
    parser.add_argument("-center-weight", type=float, default=0.5, help="budget reserved for -center (0..1)")
    parser.add_argument("-left-share", type=float, default=0.5, help="share of (1 - center_weight) for -left when both sides exist")
    parser.add_argument("-kernel", choices=["geom", "inv", "linear", "gauss"], default="geom", help="distance falloff curve")
    parser.add_argument("-decay", type=float, default=None, help="shared decay (overrides -left-decay/-right-decay if set)")
    parser.add_argument("-left-decay", type=float, default=0.5, help="left falloff parameter (geom: ratio, inv: power)")
    parser.add_argument("-right-decay", type=float, default=0.5, help="right falloff parameter (geom: ratio, inv: power)")
    parser.add_argument("-sigma", type=float, default=1.5, help="rank sigma for -kernel gauss")
    parser.add_argument("-step", type=int, default=None, help="explicit global_step to write")
    args = parser.parse_args()

    if not (0.0 <= args.center_weight <= 1.0):
        parser.error("-center-weight must be in [0, 1]")
    if not (0.0 <= args.left_share <= 1.0):
        parser.error("-left-share must be in [0, 1]")

    left_decay = args.decay if args.decay is not None else args.left_decay
    right_decay = args.decay if args.decay is not None else args.right_decay

    left = list(args.left)
    right = list(args.right)
    rem = 1.0 - args.center_weight

    if left and right:
        left_budget = rem * args.left_share
        right_budget = rem * (1.0 - args.left_share)
        center_budget = args.center_weight
    elif left:
        left_budget, right_budget, center_budget = rem, 0.0, args.center_weight
    elif right:
        left_budget, right_budget, center_budget = 0.0, rem, args.center_weight
    else:
        left_budget, right_budget, center_budget = 0.0, 0.0, 1.0

    entries = [(args.center, center_budget, "C")]
    for i, (p, w) in enumerate(zip(left, ordinal_weights(len(left), left_budget, args.kernel, left_decay, args.sigma)), 1):
        entries.append((p, w, f"L{i}"))
    for i, (p, w) in enumerate(zip(right, ordinal_weights(len(right), right_budget, args.kernel, right_decay, args.sigma)), 1):
        entries.append((p, w, f"R{i}"))

    # Collapse duplicates if the same checkpoint appears in more than one slot.
    plan_map = {}
    for p, w, tag in entries:
        ap = os.path.abspath(p)
        if ap not in plan_map:
            plan_map[ap] = [p, 0.0, []]
        plan_map[ap][1] += w
        plan_map[ap][2].append(tag)

    plan = list(plan_map.values())
    total_w = sum(w for _, w, _ in plan)
    for item in plan:
        item[1] /= total_w

    print("[*] ordinal merge plan:")
    for p, w, tags in plan:
        print(f"    {w:.4f}  {','.join(tags):>6}  {p}")

    acc = {}
    ref_keys = None
    ref_dtype = {}
    ref_buffers = {}

    for path, weight, _ in plan:
        ckpt = load_state(path)
        sd = ckpt["model"]
        if ref_keys is None:
            ref_keys = list(sd.keys())
            for k, v in sd.items():
                if v.is_floating_point():
                    ref_dtype[k] = v.dtype
                    acc[k] = torch.zeros_like(v, dtype=torch.float64)
                else:
                    ref_buffers[k] = v.clone()
        else:
            if list(sd.keys()) != ref_keys:
                raise RuntimeError(f"state dict keys differ in {path}")
            for k, v in sd.items():
                ref_shape = acc[k].shape if k in ref_dtype else ref_buffers[k].shape
                if v.shape != ref_shape:
                    raise RuntimeError(f"shape mismatch for {k} in {path}")
                if k in ref_buffers and not torch.equal(v, ref_buffers[k]):
                    raise RuntimeError(f"non-float buffer differs for {k} in {path}")

        for k, v in sd.items():
            if k in ref_dtype:
                acc[k] += v.to(torch.float64) * weight

    out_sd = {
        k: (acc[k].to(ref_dtype[k]) if k in ref_dtype else ref_buffers[k])
        for k in ref_keys
    }

    center_ckpt = load_state(args.center)
    out_step = args.step if args.step is not None else center_ckpt.get("global_step", infer_step(args.center, 0))

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({"global_step": out_step, "model": out_sd}, args.out)
    print(f"[*] saved -> {args.out} (global_step={out_step})")


if __name__ == "__main__":
    main()