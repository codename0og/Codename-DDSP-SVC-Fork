import argparse
import glob
import os
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


@dataclass
class Detection:
    val_start: int
    train_idx: int
    train_start: int
    corr: float

    @property
    def delta(self):
        return self.train_start - self.val_start


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Match old validation clips against new training clips using "
            "local waveform cross-correlation."
        )
    )
    parser.add_argument("val_dir", type=str, help="directory of old validation wavs")
    parser.add_argument("train_dir", type=str, help="directory of new training wavs")
    parser.add_argument(
        "--sr", type=int, default=8000,
        help="sample rate for matching | default: 8000",
    )
    parser.add_argument(
        "--window", type=float, default=0.5,
        help="correlation window in seconds | default: 0.5",
    )
    parser.add_argument(
        "--hop", type=float, default=0.25,
        help="window hop in seconds | default: 0.25",
    )
    parser.add_argument(
        "--min_corr", type=float, default=0.90,
        help="minimum window correlation to report | default: 0.90",
    )
    parser.add_argument(
        "--refine_corr", type=float, default=0.60,
        help="minimum 25ms block correlation for refining boundaries | default: 0.60",
    )
    parser.add_argument(
        "--min_overlap", type=float, default=0.25,
        help="minimum matched segment length in seconds | default: 0.25",
    )
    parser.add_argument(
        "--select", type=int, default=0,
        help="also rank training files and show the best N-file validation subset",
    )
    return parser.parse_args()


def list_wavs(directory):
    paths = sorted(
        glob.glob(os.path.join(directory, "*.wav"))
        + glob.glob(os.path.join(directory, "*.flac"))
    )
    if not paths:
        raise FileNotFoundError(f"No wav/flac files found in: {directory}")
    return paths


def load_mono(path, sr):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    audio = audio.astype(np.float64)
    audio -= audio.mean()
    return audio


def fill_short_gaps(mask, max_gap):
    if max_gap <= 0 or not mask.any():
        return mask
    out = mask.copy()
    n = len(out)
    last_true = -1
    for i in range(n):
        if out[i]:
            if last_true >= 0 and i - last_true - 1 <= max_gap:
                out[last_true + 1:i] = True
            last_true = i
    return out


def true_runs(mask, min_len):
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        if j - i >= min_len:
            runs.append((i, j))
        i = j
    return runs


def refine_segment(v, t, delta, sr, refine_corr, min_overlap, target_lo, target_hi):
    """Find the matched block run at a fixed sample offset.

    target_lo/target_hi (val samples) come from the coarse window detections
    and are used only to choose which run belongs to this detection group.
    """
    ov_lo = max(0, -delta)
    ov_hi = min(len(v), len(t) - delta)
    if ov_hi <= ov_lo:
        return None

    block = max(1, int(round(0.025 * sr)))
    n_blocks = (ov_hi - ov_lo) // block
    if n_blocks <= 0:
        return None

    v_blocks = v[ov_lo:ov_lo + n_blocks * block].reshape(n_blocks, block)
    t_blocks = t[ov_lo + delta:ov_lo + delta + n_blocks * block].reshape(
        n_blocks, block
    )
    e_v = np.sum(v_blocks * v_blocks, axis=1)
    e_t = np.sum(t_blocks * t_blocks, axis=1)
    denom = np.sqrt(np.maximum(e_v * e_t, 1e-24))
    corr = np.sum(v_blocks * t_blocks, axis=1) / denom

    both_silent = (e_v < 1e-10) & (e_t < 1e-10)
    corr[both_silent] = 1.0
    matched = corr >= refine_corr
    matched = fill_short_gaps(matched, max_gap=max(1, int(round(0.10 * sr / block))))

    min_len_blocks = max(1, int(round(min_overlap * sr / block)))
    runs = true_runs(matched, min_len_blocks)
    if not runs:
        return None

    def overlap_with_target(run):
        a = ov_lo + run[0] * block
        b = ov_lo + run[1] * block
        return max(0, min(b, target_hi) - max(a, target_lo))

    run = max(runs, key=overlap_with_target)
    val_lo = ov_lo + run[0] * block
    val_hi = min(len(v), ov_lo + run[1] * block)
    train_lo = val_lo + delta
    train_hi = min(len(t), val_hi + delta)
    quality = float(np.median(corr[run[0]:run[1]]))
    return val_lo, val_hi, train_lo, train_hi, quality


def merge_groups(detections, delta_tol):
    groups = []
    for det in sorted(detections, key=lambda d: (d.train_idx, d.delta)):
        target = None
        for group in groups:
            if (
                group[0].train_idx == det.train_idx
                and abs(det.delta - np.median([g.delta for g in group])) <= delta_tol
            ):
                target = group
                break
        if target is None:
            groups.append([det])
        else:
            target.append(det)
    return groups


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def greedy_select(segments, val_durations, n_select):
    """Pick training clips maximizing how much of the old validation is covered.

    segments: list of dicts with val_idx, train_idx, val_lo, val_hi.
    """
    resolution = 0.01
    by_train = {}
    for seg in segments:
        b0 = int(round(seg["val_lo"] / resolution))
        b1 = int(round(seg["val_hi"] / resolution))
        if b1 <= b0:
            continue
        blocks = by_train.setdefault(seg["train_idx"], set())
        for b in range(b0, b1):
            blocks.add((seg["val_idx"], b))

    total_val = sum(val_durations)
    matched_blocks = set()
    for blocks in by_train.values():
        matched_blocks |= blocks
    matched_dur = len(matched_blocks) * resolution

    available = set(by_train)
    selected = []
    covered = set()
    while available and len(selected) < n_select:
        best_ti = None
        best_gain = 0
        for ti in sorted(available):
            gain = len(by_train[ti] - covered)
            if gain > best_gain:
                best_gain = gain
                best_ti = ti
        if best_ti is None:
            break
        covered |= by_train[best_ti]
        available.remove(best_ti)
        selected.append({
            "train_idx": best_ti,
            "gain": best_gain * resolution,
            "total_covered": len(covered) * resolution,
            "total_val": total_val,
            "matched_dur": matched_dur,
        })
    return selected, available


def print_selection(selection, remaining, train_paths, trains, segments, val_durations, sr, n_select):
    total_val = sum(val_durations)
    train_durations = [len(t) / sr for t in trains]
    print()
    print(f"=== Best {n_select} validation clips from new dataset (greedy max coverage) ===")
    if not selection:
        print("  (no candidates)")
        return
    print(
        f"  Old validation total: {total_val:.2f}s | "
        f"matched to new clips: {selection[-1]['matched_dur']:.2f}s"
    )
    print()
    for rank, row in enumerate(selection, 1):
        ti = row["train_idx"]
        name = os.path.basename(train_paths[ti])
        dur = train_durations[ti]
        in_val = sum(
            max(0.0, seg["val_hi"] - seg["val_lo"])
            for seg in segments if seg["train_idx"] == ti
        )
        print(
            f"  {rank:2d}. {name:<10s} "
            f"new_old_val={row['gain']:.2f}s "
            f"({row['gain'] / total_val * 100:.1f}% of old val) | "
            f"cumulative={row['total_covered']:.2f}s "
            f"({row['total_covered'] / total_val * 100:.1f}% of old val) | "
            f"file_len={dur:.2f}s matched_in_file={in_val:.2f}s "
            f"({in_val / dur * 100:.0f}% of file)"
        )
    final = selection[-1]
    selected_total_dur = sum(train_durations[r["train_idx"]] for r in selection)
    print()
    print(
        f"  Selected {len(selection)} clip(s): "
        f"{final['total_covered']:.2f}s / {total_val:.2f}s old validation covered "
        f"({final['total_covered'] / total_val * 100:.1f}% of all old val, "
        f"{final['total_covered'] / final['matched_dur'] * 100:.1f}% of matched old val) "
        f"for {selected_total_dur:.2f}s of new-dataset audio"
    )
    print(
        "  Selected names: "
        + ", ".join(os.path.basename(train_paths[r["train_idx"]]) for r in selection)
    )
    if remaining:
        print()
        print("  Other matched clips (would add this much old val):")
        covered = set()
        for r in selection:
            ti = r["train_idx"]
            for seg in segments:
                if seg["train_idx"] == ti:
                    covered.update(
                        (seg["val_idx"], b)
                        for b in range(
                            int(round(seg["val_lo"] / 0.01)),
                            int(round(seg["val_hi"] / 0.01)),
                        )
                    )
        extras = []
        for ti in sorted(remaining):
            blocks = set()
            for seg in segments:
                if seg["train_idx"] == ti:
                    blocks.update(
                        (seg["val_idx"], b)
                        for b in range(
                            int(round(seg["val_lo"] / 0.01)),
                            int(round(seg["val_hi"] / 0.01)),
                        )
                    )
            gain = len(blocks - covered) * 0.01
            in_val = sum(
                max(0.0, seg["val_hi"] - seg["val_lo"])
                for seg in segments if seg["train_idx"] == ti
            )
            extras.append((gain, ti, in_val, train_durations[ti]))
        for gain, ti, in_val, dur in sorted(extras, reverse=True):
            name = os.path.basename(train_paths[ti])
            print(
                f"    - {name:<10s} new_old_val={gain:.2f}s "
                f"file_len={dur:.2f}s matched_in_file={in_val:.2f}s "
                f"({in_val / dur * 100:.0f}% of file)"
            )


def main():
    args = parse_args()
    if args.window <= 0 or args.hop <= 0:
        raise ValueError("--window and --hop must be positive")

    sr = args.sr
    win = int(round(args.window * sr))
    hop = max(1, int(round(args.hop * sr)))
    delta_tol = max(1, int(round(0.02 * sr)))
    min_overlap = int(round(args.min_overlap * sr))

    val_paths = list_wavs(args.val_dir)
    train_paths = list_wavs(args.train_dir)
    vals = [load_mono(p, sr) for p in val_paths]
    trains = [load_mono(p, sr) for p in train_paths]

    starts = []
    ends = []
    chunks = []
    pos = 0
    for t in trains:
        starts.append(pos)
        chunks.append(t)
        pos += len(t)
        ends.append(pos)
    corpus = np.concatenate(chunks)
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)

    n_out = len(corpus) - win + 1
    if n_out <= 0:
        raise ValueError("Training clips are shorter than the matching window")
    valid = np.zeros(n_out, dtype=bool)
    for s, e in zip(starts, ends):
        if e - s >= win:
            valid[s:e - win + 1] = True

    cs = np.concatenate(([0.0], np.cumsum(corpus * corpus)))
    corpus_energy = np.maximum(cs[win:] - cs[:-win], 1e-24)
    nfft = next_fast_len(len(corpus) + win - 1)
    corpus_fft = rfft(corpus, nfft)

    def search_window(window):
        window_fft = rfft(window[::-1], nfft)
        dot = irfft(corpus_fft * window_fft, nfft)[win - 1:win - 1 + n_out]
        energy = float(np.dot(window, window))
        if energy <= 1e-12:
            return None, -1.0
        corr = dot / np.sqrt(corpus_energy * energy)
        corr[~valid] = -2.0
        best = int(np.argmax(corr))
        return best, float(corr[best])

    print(
        f"Matching {len(vals)} validation clip(s) against "
        f"{len(trains)} training clip(s) | sr={sr} window={args.window}s "
        f"hop={args.hop}s min_corr={args.min_corr}"
    )
    print()

    matched_train_files = set()
    all_segments = []
    val_durations = [len(v) / sr for v in vals]

    for vi, (vpath, v) in enumerate(zip(val_paths, vals)):
        last_start = len(v) - win
        if last_start < 0:
            print(f"{os.path.basename(vpath)}: shorter than matching window, skipped")
            continue
        starts_win = sorted(set(list(range(0, last_start + 1, hop)) + [last_start]))
        detections = []
        for vs in starts_win:
            window = v[vs:vs + win]
            best, corr = search_window(window)
            if best is None or corr < args.min_corr:
                continue
            ti = int(np.searchsorted(starts, best, side="right") - 1)
            ts = int(best - starts[ti])
            detections.append(Detection(vs, ti, ts, corr))

        groups = merge_groups(detections, delta_tol)
        segments = []
        for group in groups:
            delta = int(round(float(np.median([d.delta for d in group]))))
            coarse_lo = min(d.val_start for d in group)
            coarse_hi = max(d.val_start + win for d in group)
            ti = group[0].train_idx
            refined = refine_segment(
                v, trains[ti], delta, sr, args.refine_corr,
                args.min_overlap / sr, coarse_lo, coarse_hi,
            )
            if refined is None:
                continue
            val_lo, val_hi, train_lo, train_hi, quality = refined
            if val_hi - val_lo < min_overlap:
                continue
            segments.append({
                "val_idx": vi,
                "train_idx": ti,
                "train_name": os.path.basename(train_paths[ti]),
                "val_lo": val_lo / sr,
                "val_hi": val_hi / sr,
                "train_lo": train_lo / sr,
                "train_hi": train_hi / sr,
                "corr": float(np.median([d.corr for d in group])),
                "block_corr": quality,
            })

        dedup = []
        for seg in sorted(segments, key=lambda s: (s["train_idx"], s["val_lo"])):
            if any(
                prev["train_idx"] == seg["train_idx"]
                and abs(prev["val_lo"] - seg["val_lo"]) < 0.05
                and abs(prev["val_hi"] - seg["val_hi"]) < 0.05
                for prev in dedup
            ):
                continue
            dedup.append(seg)
        segments = sorted(dedup, key=lambda s: (s["val_lo"], s["train_idx"]))

        val_dur = len(v) / sr
        covered = merge_intervals([(s["val_lo"], s["val_hi"]) for s in segments])
        coverage = sum(hi - lo for lo, hi in covered) / val_dur

        print(f"{os.path.basename(vpath)}  ({val_dur:.2f}s)  coverage={coverage * 100:.0f}%")
        if not segments:
            print("  (no match)")
        for seg in segments:
            ti = seg["train_idx"]
            train_dur = len(trains[ti]) / sr
            overlap = seg["val_hi"] - seg["val_lo"]
            matched_train_files.add(ti)
            all_segments.append(seg)
            print(
                f"  -> {seg['train_name']:<10s} "
                f"val[{seg['val_lo']:.2f}-{seg['val_hi']:.2f}] "
                f"train[{seg['train_lo']:.2f}-{seg['train_hi']:.2f}] "
                f"overlap={overlap:.2f}s "
                f"({overlap / val_dur * 100:.0f}% of val, "
                f"{overlap / train_dur * 100:.0f}% of train) "
                f"corr={seg['corr']:.3f} block_corr={seg['block_corr']:.3f}"
            )
        if covered:
            gaps = []
            cursor = 0.0
            for lo, hi in covered:
                if lo - cursor > 0.05:
                    gaps.append((cursor, lo))
                cursor = hi
            if val_dur - cursor > 0.05:
                gaps.append((cursor, val_dur))
            if gaps:
                gap_text = ", ".join(f"{lo:.2f}-{hi:.2f}s" for lo, hi in gaps)
                print(f"  unmatched val range(s): {gap_text}")
        print()

    print(
        f"Matched {len(matched_train_files)} training file(s): "
        + ", ".join(os.path.basename(train_paths[i]) for i in sorted(matched_train_files))
    )

    if args.select > 0:
        selection, remaining = greedy_select(
            all_segments, val_durations, args.select
        )
        print_selection(
            selection, remaining, train_paths, trains, all_segments,
            val_durations, sr, args.select,
        )


if __name__ == "__main__":
    main()
