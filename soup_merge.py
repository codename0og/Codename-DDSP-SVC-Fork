import argparse
import os
import sys

import torch

def load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"unexpected checkpoint format in {path}")
    return ckpt

def main():
    parser = argparse.ArgumentParser(
        description="Average checkpoints (uniform soup) from one training run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-start", type=int, required=True, help="first checkpoint step to include")
    parser.add_argument("-end", type=int, required=True, help="last checkpoint step to include")
    parser.add_argument("-interval", type=int, required=True, help="step spacing between saved checkpoints")
    parser.add_argument("-expdir", default=os.path.join("exp", "reflow-test"), help="experiment directory")
    parser.add_argument("-out", default=None, help="output checkpoint path (default: <expdir>/soup_<start>_<end>.pt)",)
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("-interval must be > 0")
    if args.end < args.start:
        parser.error("-end must be >= -start")

    expdir = os.path.abspath(args.expdir)
    if not os.path.isdir(expdir):
        parser.error(f"experiment directory not found: {expdir}")

    steps = list(range(args.start, args.end + 1, args.interval))
    if not steps:
        parser.error("empty step range")
    if steps[-1] != args.end:
        print(f"[!] note: -end {args.end} is not aligned to start + k*interval; "
              f"last included checkpoint will be {steps[-1]}")

    paths = []
    missing = []
    for s in steps:
        p = os.path.join(expdir, f"model_{s}.pt")
        if os.path.isfile(p):
            paths.append((s, p))
        else:
            missing.append(s)

    if missing:
        print(f"error: missing {len(missing)} checkpoint(s): "
              f"{', '.join(map(str, missing[:10]))}"
              + (" ..." if len(missing) > 10 else ""))

        avail = sorted(
            int(name[len("model_"):-len(".pt")])
            for name in os.listdir(expdir)
            if name.startswith("model_") and name.endswith(".pt")
            and name[len("model_"):-len(".pt")].isdigit()
        )
        if avail:
            print(f"       available checkpoints in {expdir}: "
                  f"{avail[0]} .. {avail[-1]} ({len(avail)} total)")
        sys.exit(1)

    print(f"[*] expdir  : {expdir}")
    print(f"[*] range   : {steps[0]} .. {steps[-1]} step {args.interval} "
          f"({len(steps)} checkpoint{'s' if len(steps) != 1 else ''})")
    if len(steps) == 1:
        print("[!] only one checkpoint selected: the 'soup' is just a copy of it")

    # Accumulate in float64 so long soups don't drift.
    acc = {}
    ref_keys = None
    ref_dtype = {}
    first_sd = None
    last_sd = None
    last_step = steps[0]

    for i, (step, path) in enumerate(paths):
        ckpt = load_state(path)
        sd = ckpt["model"]
        if ref_keys is None:
            ref_keys = list(sd.keys())
            for k, v in sd.items():
                if v.is_floating_point():
                    ref_dtype[k] = v.dtype
                    acc[k] = torch.zeros_like(v, dtype=torch.float64)
                else:
                    acc[k] = v.clone()
            first_sd = {k: v.clone() for k, v in sd.items()}
        else:
            if list(sd.keys()) != ref_keys:
                raise RuntimeError(f"state dict keys differ in {path}")
            for k, v in sd.items():
                if v.shape != acc[k].shape:
                    raise RuntimeError(f"shape mismatch for {k} in {path}")
                if not v.is_floating_point():
                    if not torch.equal(v, acc[k]):
                        raise RuntimeError(f"non-float buffer differs for {k} in {path}")

        for k, v in sd.items():
            if v.is_floating_point():
                acc[k] += v.to(torch.float64)

        last_sd = {k: v for k, v in sd.items() if v.is_floating_point()}
        last_step = step
        if (i + 1) % 10 == 0 or (i + 1) == len(paths):
            print(f"    loaded {i + 1}/{len(paths)} (step {step})")

    n = len(paths)
    soup = {}
    for k in ref_keys:
        if k in ref_dtype:
            soup[k] = (acc[k] / n).to(ref_dtype[k])
        else:
            soup[k] = acc[k]

    # Report how far apart the endpoints are ( sanity check )
    if n > 1:
        sq_first = sq_last = dot = 0.0
        for k in ref_keys:
            if k in ref_dtype:
                a = first_sd[k].to(torch.float64).flatten()
                b = last_sd[k].to(torch.float64).flatten()
                sq_first += float((a * a).sum())
                sq_last += float((b * b).sum())
                dot += float((a * b).sum())
        if sq_first > 0 and sq_last > 0:
            rel = ((sq_first + sq_last - 2.0 * dot) / ((sq_first + sq_last) / 2.0)) ** 0.5
            cos = dot / ((sq_first * sq_last) ** 0.5)
            print(f"[*] endpoint distance ({steps[0]} vs {steps[-1]}): "
                  f"rel_L2={rel * 100:.2f}%  cosine={cos:.6f}")
            if rel > 0.10:
                print("[!] endpoints are >10% apart in weight space; "
                      "this range may span more than one basin / regime")

    if args.out is None:
        out_path = os.path.join(expdir, f"soup_{steps[0]}_{steps[-1]}.pt")
    else:
        out_path = args.out
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir and not os.path.samefile(out_dir, expdir):
            print(f"[!] output is outside expdir; inference loads config.yaml from "
                  f"the extra checkpoint's folder, so keep it in {expdir} "
                  f"or copy config.yaml next to it")

    torch.save({"global_step": last_step, "model": soup}, out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[*] saved soup -> {out_path} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    main()
