import argparse

from ddsp.units_index import (
    DEFAULT_MIN_TARGET_VOLUME,
    build_units_index,
    default_index_path,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a target-unit retrieval index from preprocessed units."
    )
    parser.add_argument(
        "data_dir",
        type=str,
        help="dataset directory containing a units/ folder (e.g. data/train_esdeath)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="output index path | default: <data_dir>/index/units_flat.index",
    )
    parser.add_argument(
        "--min_volume",
        type=float,
        default=DEFAULT_MIN_TARGET_VOLUME,
        help=(
            "only index target frames with RMS volume at or above this value; "
            "0 disables quality filtering | default: "
            f"{DEFAULT_MIN_TARGET_VOLUME}"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        result = build_units_index(
            args.data_dir,
            args.output,
            min_volume=args.min_volume,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[Index] Error: {exc}")
        raise SystemExit(1)

    print(
        f"[Index] Indexed {result['num_frames']} / {result['total_frames']} "
        f"frames from {result['indexed_files']} / {result['num_files']} files "
        f"(dim={result['dimension']})"
    )
    if result["min_volume"] > 0.0:
        print(
            f"[Index] Filtered {result['dropped_frames']} quiet/breathy frames "
            f"below volume {result['min_volume']}"
        )
    if result["skipped_empty"]:
        print(f"[Index] Skipped {result['skipped_empty']} empty unit file(s)")
    print(f"[Index] Saved index: {result['index_path']}")
    print(f"[Index] Saved metadata: {result['meta_path']}")


if __name__ == "__main__":
    main()
