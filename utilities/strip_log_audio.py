#!/usr/bin/env python3
"""Strip audio summaries from TensorBoard tfevents files in place.

Usage:
    python strip_log_audio.py "path/to/logs"
    python strip_log_audio.py "path/to/logs" --recursive --backup

If a directory is given, all ``events.out.tfevents.*`` files directly inside
it are processed automatically.  Scalar, image, text, graph, and other
non-audio events are preserved; only audio summaries are removed.

The script writes a temporary file in the same directory and atomically
replaces the original only after the stripped file has been written
successfully.  Stop any process that is still writing to the event file
before running it.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

from google.protobuf.message import DecodeError
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

EVENT_FILE_PREFIX = "events.out.tfevents."


@dataclass
class StripStats:
    records_read: int = 0
    records_written: int = 0
    events_dropped: int = 0
    audio_values_removed: int = 0
    bytes_before: int = 0
    bytes_after: int = 0


def _is_audio_value(value) -> bool:
    """Return True if a Summary.Value stores audio.

    torch.utils.tensorboard writes audio in two possible forms depending on
    version:
    - legacy ``Summary.Value.audio`` protobuf field;
    - a tensor summary tagged with the ``audio`` plugin
      (TensorBoard v2 ``audio`` content, DT_STRING tensor).
    """
    kind = value.WhichOneof("value")
    if kind == "audio":
        return True
    if kind == "tensor":
        plugin = value.metadata.plugin_data.plugin_name.lower()
        if plugin == "audio" or plugin.startswith("audio/"):
            return True
    return False


def _read_exact(stream: BinaryIO, size: int, what: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated TFRecord while reading {what}")
    return data


def _read_record(stream: BinaryIO):
    """Return (raw_record_bytes, payload) or None at EOF."""
    header = stream.read(8)
    if not header:
        return None
    if len(header) != 8:
        raise ValueError("truncated TFRecord header")
    length = struct.unpack("<Q", header)[0]
    length_crc_bytes = _read_exact(stream, 4, "length CRC")
    payload = _read_exact(stream, length, "payload")
    payload_crc_bytes = _read_exact(stream, 4, "payload CRC")

    if struct.unpack("<I", length_crc_bytes)[0] != masked_crc32c(header):
        raise ValueError("TFRecord length CRC mismatch")
    if struct.unpack("<I", payload_crc_bytes)[0] != masked_crc32c(payload):
        raise ValueError("TFRecord payload CRC mismatch")

    raw = header + length_crc_bytes + payload + payload_crc_bytes
    return raw, payload


def _encode_record(payload: bytes) -> bytes:
    header = struct.pack("<Q", len(payload))
    length_crc = struct.pack("<I", masked_crc32c(header))
    payload_crc = struct.pack("<I", masked_crc32c(payload))
    return header + length_crc + payload + payload_crc


def strip_event_file(path: Path, dst_path: Path | None = None) -> StripStats:
    """Filter audio summaries from one tfevents file.

    When dst_path is None the file is read and counted only (dry run).
    When dst_path is provided, the stripped records are written there and
    the source file is left untouched.
    """
    stats = StripStats()
    stats.bytes_before = path.stat().st_size

    src = path.open("rb")
    dst = dst_path.open("wb") if dst_path is not None else None
    try:
        while True:
            record = _read_record(src)
            if record is None:
                break
            raw, payload = record
            stats.records_read += 1

            event = Event()
            try:
                event.ParseFromString(payload)
            except DecodeError as exc:
                raise ValueError(
                    f"failed to parse Event record #{stats.records_read}: {exc}"
                ) from exc

            if event.WhichOneof("what") != "summary":
                if dst is not None:
                    dst.write(raw)
                stats.records_written += 1
                stats.bytes_after += len(raw)
                continue

            values = list(event.summary.value)
            non_audio = [v for v in values if not _is_audio_value(v)]
            removed = len(values) - len(non_audio)
            if removed == 0:
                if dst is not None:
                    dst.write(raw)
                stats.records_written += 1
                stats.bytes_after += len(raw)
                continue

            stats.audio_values_removed += removed
            if non_audio:
                del event.summary.value[:]
                event.summary.value.extend(non_audio)
                new_payload = event.SerializeToString()
                new_record = _encode_record(new_payload)
                if dst is not None:
                    dst.write(new_record)
                stats.records_written += 1
                stats.bytes_after += len(new_record)
            else:
                # The event only carried audio; drop the whole record.
                stats.events_dropped += 1
    finally:
        src.close()
        if dst is not None:
            dst.close()

    return stats


def discover_event_files(target: Path, recursive: bool) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"path does not exist: {target}")

    iterator: Iterable[Path]
    if recursive:
        iterator = target.rglob(EVENT_FILE_PREFIX + "*")
    else:
        iterator = target.glob(EVENT_FILE_PREFIX + "*")
    return sorted(
        p
        for p in iterator
        if p.is_file()
        and not p.name.endswith((".bak", ".tmp"))
    )


def _format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def process_file(path: Path, backup: bool, dry_run: bool) -> str:
    if dry_run:
        stats = strip_event_file(path)
        after = stats.bytes_after
        action = "would strip"
    else:
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
        )
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            stats = strip_event_file(path, tmp_path)
            if stats.audio_values_removed == 0:
                tmp_path.unlink(missing_ok=True)
                return f"{path.name}: no audio summaries found (left unchanged)"
            if backup:
                backup_path = path.with_name(path.name + ".bak")
                shutil.copy2(path, backup_path)
            os.replace(tmp_path, path)
            after = path.stat().st_size
            action = "stripped"
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    if stats.audio_values_removed == 0:
        return f"{path.name}: no audio summaries found"

    return (
        f"{path.name}: {action} {stats.audio_values_removed} audio value(s); "
        f"dropped {stats.events_dropped} audio-only event(s); "
        f"records {stats.records_read} -> {stats.records_written}; "
        f"{_format_size(stats.bytes_before)} -> {_format_size(after)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strip audio summaries from TensorBoard tfevents files in place. "
            "Directories are searched for events.out.tfevents.* automatically."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Log folder(s) containing tfevents files, or event file(s) directly",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Search subdirectories for tfevents files",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Keep original as <filename>.bak before replacing it",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be removed without modifying files",
    )
    args = parser.parse_args(argv)

    files: list[Path] = []
    seen: set[Path] = set()
    for target in args.paths:
        try:
            found = discover_event_files(target, args.recursive)
        except FileNotFoundError as exc:
            print(f"[x] {exc}", file=sys.stderr)
            return 1
        if not found:
            print(
                f"[x] no {EVENT_FILE_PREFIX}* files found in: {target}",
                file=sys.stderr,
            )
            return 1
        for path in found:
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(path)

    failures = 0
    for path in files:
        try:
            print(process_file(path, backup=args.backup, dry_run=args.dry_run))
        except Exception as exc:
            failures += 1
            print(f"[x] {path}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
