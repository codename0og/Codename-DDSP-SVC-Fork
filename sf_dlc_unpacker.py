from pathlib import Path
import sys
import torch

if len(sys.argv) < 2:
    print("Usage: py sf_dlc_unpacker.py <path_to_file.sf_dlc> [out_dir]")
    sys.exit(1)

dlc_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("unpacked") / dlc_path.stem
out_dir.mkdir(parents=True, exist_ok=True)

bundle = torch.load(dlc_path, map_location="cpu", weights_only=False)

if isinstance(bundle, dict) and "meta" in bundle:
    (out_dir / "bundle_meta.txt").write_text(str(bundle["meta"]), encoding="utf-8")

files = bundle.get("files", bundle) if isinstance(bundle, dict) else {}

for name, payload in files.items():
    target = out_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)

    if name.endswith(".pt") or isinstance(payload, dict):
        torch.save(payload, target)
        print(f"[saved checkpoint/dict] {target}")
    elif isinstance(payload, (bytes, bytearray)):
        target.write_bytes(payload)
        print(f"[saved bytes]           {target}")
    else:
        target.write_text(str(payload), encoding="utf-8")
        print(f"[saved text]            {target}")

print(f"\nDone. Unpacked to: {out_dir.resolve()}")