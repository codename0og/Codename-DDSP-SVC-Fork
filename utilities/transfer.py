import argparse
import os
import sys

import torch

DDSP_PREFIX = "ddsp_model."
REFLOW_PREFIX = "reflow_model."


def load_state(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"unexpected checkpoint format in {path}")
    return ckpt


def split_parts(state_dict, path):
    ddsp = {}
    reflow = {}
    other = []
    for k, v in state_dict.items():
        if k.startswith(DDSP_PREFIX):
            ddsp[k] = v
        elif k.startswith(REFLOW_PREFIX):
            reflow[k] = v
        else:
            other.append(k)
    if not ddsp:
        raise RuntimeError(f"no '{DDSP_PREFIX}*' keys found in {path}")
    if not reflow:
        raise RuntimeError(f"no '{REFLOW_PREFIX}*' keys found in {path}")
    if other:
        raise RuntimeError(
            f"unexpected state_dict keys in {path}: "
            + ", ".join(other[:5])
            + (" ..." if len(other) > 5 else "")
        )
    return ddsp, reflow


def check_compatible(src, dst, src_path, dst_path, part_name):
    missing = sorted(set(src) - set(dst))
    extra = sorted(set(dst) - set(src))
    if missing or extra:
        raise RuntimeError(
            f"{part_name} key mismatch between {src_path} and {dst_path}: "
            f"missing in base={len(missing)}, extra in base={len(extra)}"
        )
    for k in sorted(src):
        a, b = src[k], dst[k]
        if a.shape != b.shape:
            raise RuntimeError(
                f"{part_name} shape mismatch for {k} between "
                f"{src_path} {tuple(a.shape)} and {dst_path} {tuple(b.shape)}"
            )
        if a.dtype != b.dtype:
            raise RuntimeError(
                f"{part_name} dtype mismatch for {k} between "
                f"{src_path} {a.dtype} and {dst_path} {b.dtype}"
            )


def part_summary(part):
    return f"{len(part)} tensors ({sum(v.numel() for v in part.values()):,} values)"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Combine the DDSP half of one checkpoint with the ReFlow half of "
            "another checkpoint."
        )
    )
    parser.add_argument(
        "-mode",
        required=True,
        type=str.lower,
        choices=("reflow", "ddsp"),
        help=(
            "reflow: take the ReFlow part from -reflow and graft it onto the "
            "-ddsp checkpoint (base = -ddsp); "
            "ddsp: take the DDSP part from -ddsp and graft it onto the "
            "-reflow checkpoint (base = -reflow)"
        ),
    )
    parser.add_argument(
        "-ddsp",
        required=True,
        help="checkpoint providing the DDSP part",
    )
    parser.add_argument(
        "-reflow",
        required=True,
        help="checkpoint providing the ReFlow part",
    )
    parser.add_argument(
        "-o",
        required=True,
        help="output checkpoint path",
    )
    args = parser.parse_args()

    ddsp_path = os.path.abspath(args.ddsp)
    reflow_path = os.path.abspath(args.reflow)
    out_path = os.path.abspath(args.o)

    if not os.path.isdir(os.path.dirname(out_path)):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    for src in (ddsp_path, reflow_path):
        if os.path.exists(out_path) and os.path.samefile(out_path, src):
            parser.error(f"output would overwrite input checkpoint: {out_path}")
        elif os.path.normcase(out_path) == os.path.normcase(src):
            parser.error(f"output would overwrite input checkpoint: {out_path}")

    ddsp_ckpt = load_state(ddsp_path)
    reflow_ckpt = load_state(reflow_path)
    ddsp_ddsp, ddsp_reflow = split_parts(ddsp_ckpt["model"], ddsp_path)
    reflow_ddsp, reflow_reflow = split_parts(reflow_ckpt["model"], reflow_path)

    if args.mode == "reflow":
        base_path, base_sd = ddsp_path, dict(ddsp_ckpt["model"])
        base_ckpt = ddsp_ckpt
        base_parts = (ddsp_ddsp, ddsp_reflow)
        src_part, src_part_path, src_part_ckpt = (
            reflow_reflow,
            reflow_path,
            reflow_ckpt,
        )
        src_part_name = "reflow_model"
    else:
        base_path, base_sd = reflow_path, dict(reflow_ckpt["model"])
        base_ckpt = reflow_ckpt
        base_parts = (reflow_ddsp, reflow_reflow)
        src_part, src_part_path, src_part_ckpt = (
            ddsp_ddsp,
            ddsp_path,
            ddsp_ckpt,
        )
        src_part_name = "ddsp_model"

    src_prefix = DDSP_PREFIX if src_part_name == "ddsp_model" else REFLOW_PREFIX
    dst_part = {
        k: v for k, v in base_sd.items() if k.startswith(src_prefix)
    }
    check_compatible(src_part, dst_part, src_part_path, base_path, src_part_name)

    transferred = 0
    for k, v in src_part.items():
        base_sd[k] = v.clone()
        transferred += 1

    out_ckpt = dict(base_ckpt)
    out_ckpt["model"] = base_sd
    torch.save(out_ckpt, out_path)

    kept_name = "ddsp_model" if src_part_name == "reflow_model" else "reflow_model"
    kept_part = base_parts[0] if kept_name == "ddsp_model" else base_parts[1]
    src_step = src_part_ckpt.get("global_step", "?")
    base_step = base_ckpt.get("global_step", "?")
    base_label = "-ddsp" if args.mode == "reflow" else "-reflow"
    src_label = "-reflow" if args.mode == "reflow" else "-ddsp"

    print(f"[*] mode        : {args.mode}")
    print(f"[*] base        : {base_label} {base_path} (global_step {base_step})")
    print(f"[*] source      : {src_label} {src_part_path} (global_step {src_step})")
    print(f"[*] transferred : {src_part_name} {part_summary(src_part)}")
    print(f"[*] kept        : {kept_name} {part_summary(kept_part)}")
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[*] saved -> {out_path} ({size_mb:.1f} MB)")

    config_dir = os.path.dirname(out_path)
    if not os.path.isfile(os.path.join(config_dir, "config.yaml")):
        print(
            f"[!] note: inference reads config.yaml from {config_dir}; "
            "copy config.yaml next to the output checkpoint"
        )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
