import argparse
import os
import sys
import tempfile

import torch


def load_checkpoint(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"unexpected checkpoint format in {path}")
    return ckpt


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reset a checkpoint's global_step to 0 so a merged checkpoint can "
            "be used as model_0.pt in a fresh expdir."
        )
    )
    parser.add_argument("source", help="input checkpoint path (.pt)")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output checkpoint path (must differ from source; see --in-place)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="overwrite the source checkpoint (atomic temp-file replace)",
    )
    parser.add_argument(
        "--drop-optimizer",
        action="store_true",
        help=(
            "remove any saved optimizer state; recommended for a fresh expdir "
            "calibration/polish run so stale optimizer/SF state is not loaded"
        ),
    )
    args = parser.parse_args()

    if args.in_place and args.output:
        parser.error("use either -o/--output or --in-place, not both")
    if not args.in_place and not args.output:
        parser.error("give -o/--output or --in-place")

    src = os.path.abspath(args.source)
    dst = src if args.in_place else os.path.abspath(args.output)
    if (
        not args.in_place
        and os.path.normcase(os.path.normpath(src))
        == os.path.normcase(os.path.normpath(dst))
    ):
        parser.error("output is the same file as source; pass --in-place to overwrite")

    ckpt = load_checkpoint(src)
    old_step = ckpt.get("global_step", "<missing>")
    ckpt["global_step"] = 0

    dropped_optimizer = False
    if args.drop_optimizer and "optimizer" in ckpt:
        del ckpt["optimizer"]
        dropped_optimizer = True

    out_dir = os.path.dirname(dst) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".reset_step_", suffix=".pt", dir=out_dir
    )
    os.close(fd)
    try:
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    print(f"[*] input        : {src}")
    print(f"[*] output       : {dst}")
    print(f"[*] global_step  : {old_step} -> 0")
    print(f"[*] model keys   : preserved")
    if dropped_optimizer:
        print("[*] optimizer    : removed")
    elif "optimizer" in ckpt:
        print(
            "[!] optimizer state still present; use --drop-optimizer for a "
            "fresh expdir run"
        )
    else:
        print("[*] optimizer    : none in checkpoint")
    print(f"[*] saved -> {dst} ({os.path.getsize(dst) / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
