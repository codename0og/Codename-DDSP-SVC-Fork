import json
import os
from pathlib import Path

import numpy as np
import torch


DEFAULT_INDEX_FILENAME = "units_flat.index"
DEFAULT_RETRIEVAL_K = 8
DEFAULT_MIN_TARGET_VOLUME = 0.05
WEIGHT_EPS = 1e-8


def default_index_path(train_path):
    return os.path.join(train_path, "index", DEFAULT_INDEX_FILENAME)


def resolve_index_path(index_path=None, model_ckpt=None, train_path=None):
    if index_path:
        return os.fspath(index_path)
    candidates = []
    if model_ckpt:
        model_dir = os.path.dirname(os.path.abspath(os.fspath(model_ckpt)))
        candidates.append(os.path.join(model_dir, DEFAULT_INDEX_FILENAME))
        candidates.append(os.path.join(model_dir, "index", DEFAULT_INDEX_FILENAME))
    if train_path:
        candidates.append(default_index_path(train_path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    searched = ", ".join(candidates) if candidates else "(no candidates)"
    raise FileNotFoundError(
        f"No units index found. Searched: {searched}. "
        "Run build_index.py or pass -index_path."
    )


def default_meta_path(index_path):
    return os.path.splitext(index_path)[0] + ".json"


def voiced_cache_path(cache_file_path):
    if cache_file_path.endswith(".npy"):
        return cache_file_path[:-4] + ".voiced.npy"
    return cache_file_path + ".voiced.npy"


def validate_index_rate(value):
    try:
        rate = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("index rate must be a number in [0.0, 1.0]") from exc
    if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
        raise ValueError("index rate must be in [0.0, 1.0]")
    return rate


def smooth_voicing_weights(voiced):
    weights = np.asarray(voiced, dtype=np.float32).reshape(-1)
    if weights.size == 0:
        return weights
    weights = np.clip(weights, 0.0, 1.0)
    if weights.size >= 3:
        padded = np.pad(weights, (1, 1), mode="edge")
        weights = (
            0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
        )
    return weights.astype(np.float32, copy=False)


def build_units_index(
    data_dir,
    output_path=None,
    min_volume=DEFAULT_MIN_TARGET_VOLUME,
):
    data_dir = os.fspath(data_dir)
    min_volume = float(min_volume)
    if not np.isfinite(min_volume) or min_volume < 0.0 or min_volume > 1.0:
        raise ValueError("min target volume must be in [0.0, 1.0]")

    units_dir = os.path.join(data_dir, "units")
    volume_dir = os.path.join(data_dir, "volume")
    if not os.path.isdir(units_dir):
        raise FileNotFoundError(f"Units directory not found: {units_dir}")
    if min_volume > 0.0 and not os.path.isdir(volume_dir):
        raise FileNotFoundError(
            f"Volume directory not found: {volume_dir}. "
            "Pass --min_volume 0 to disable target quality filtering."
        )

    unit_paths = sorted(
        (p for p in Path(units_dir).rglob("*.npy") if p.is_file()),
        key=lambda p: p.relative_to(units_dir).as_posix(),
    )
    if not unit_paths:
        raise FileNotFoundError(f"No .npy unit files found in: {units_dir}")

    arrays = []
    dimension = None
    skipped_empty = 0
    indexed_files = 0
    total_frames = 0
    for path in unit_paths:
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2-D unit array, got {arr.shape} in {path}")
        if arr.shape[0] == 0:
            skipped_empty += 1
            continue
        if dimension is None:
            dimension = int(arr.shape[1])
        elif arr.shape[1] != dimension:
            raise ValueError(
                f"Inconsistent unit dimension in {path}: "
                f"expected {dimension}, got {arr.shape[1]}"
            )

        total_frames += int(arr.shape[0])
        if min_volume > 0.0:
            volume_path = os.path.join(
                volume_dir, os.path.relpath(path, units_dir)
            )
            if not os.path.isfile(volume_path):
                raise FileNotFoundError(
                    f"Volume file not found for {path}: {volume_path}. "
                    "Pass --min_volume 0 to disable target quality filtering."
                )
            volume = np.load(volume_path, mmap_mode="r")
            if volume.ndim != 1:
                raise ValueError(
                    f"Expected a 1-D volume array, got {volume.shape} "
                    f"in {volume_path}"
                )
            if volume.shape[0] != arr.shape[0]:
                raise ValueError(
                    f"Volume/unit frame mismatch for {path}: "
                    f"units={arr.shape[0]}, volume={volume.shape[0]}"
                )
            keep = np.isfinite(volume) & (volume >= min_volume)
            if not keep.any():
                continue
            arr = arr[keep]

        arrays.append(np.asarray(arr, dtype=np.float32))
        indexed_files += 1

    if not arrays:
        raise ValueError(
            f"No target frames kept from {units_dir} "
            f"(min_volume={min_volume})."
        )

    units = np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(units).all():
        raise ValueError("Unit arrays contain NaN or infinite values")
    dropped_frames = total_frames - int(units.shape[0])

    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "faiss is required to build/use a units index. Install faiss-cpu."
        ) from exc

    index = faiss.IndexFlatL2(dimension)
    index.add(units)

    if output_path is None:
        output_path = default_index_path(data_dir)
    output_path = os.fspath(output_path)
    output_parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_parent, exist_ok=True)
    faiss.write_index(index, output_path)

    meta_path = default_meta_path(output_path)
    meta = {
        "format_version": 3,
        "algorithm": "IndexFlatL2",
        "metric": "l2",
        "weighting": "inverse_distance",
        "query_alignment": "mean_centered",
        "voicing_protection": True,
        "target_filter": {
            "metric": "volume",
            "min_volume": min_volume,
            "total_frames": total_frames,
            "kept_frames": int(units.shape[0]),
            "dropped_frames": dropped_frames,
        },
        "dimension": int(dimension),
        "num_frames": int(units.shape[0]),
        "num_files": int(len(unit_paths)),
        "indexed_files": int(indexed_files),
        "skipped_empty_files": int(skipped_empty),
        "dtype": "float32",
        "retrieval_k": int(DEFAULT_RETRIEVAL_K),
        "index_file": os.path.basename(output_path),
        "target_mean": units.mean(axis=0, dtype=np.float32).tolist(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    return {
        "index_path": output_path,
        "meta_path": meta_path,
        "num_files": len(unit_paths),
        "indexed_files": indexed_files,
        "total_frames": total_frames,
        "num_frames": int(units.shape[0]),
        "dropped_frames": dropped_frames,
        "min_volume": min_volume,
        "dimension": int(dimension),
        "skipped_empty": skipped_empty,
    }


class UnitsIndexRetriever:
    """Retrieve target units with FAISS and blend them into source units."""

    def __init__(self, index_path, expected_dim=None, k=DEFAULT_RETRIEVAL_K):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "faiss is required to use a units index. Install faiss-cpu."
            ) from exc

        index_path = os.fspath(index_path)
        if not os.path.isfile(index_path):
            raise FileNotFoundError(f"Units index not found: {index_path}")

        self.index_path = index_path
        self.index = faiss.read_index(index_path)
        if self.index.ntotal <= 0:
            raise ValueError(f"Units index is empty: {index_path}")
        if expected_dim is not None and int(self.index.d) != int(expected_dim):
            raise ValueError(
                f"Units index dimension {self.index.d} does not match "
                f"model encoder_out_channels {expected_dim}"
            )

        self._meta = {}
        meta_path = default_meta_path(index_path)
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self._meta = json.load(f)
            meta_dim = self._meta.get("dimension")
            if meta_dim is not None and int(meta_dim) != int(self.index.d):
                raise ValueError(
                    f"Units index metadata dimension {meta_dim} does not match "
                    f"index dimension {self.index.d}"
                )

        vectors = self.index.reconstruct_n(0, self.index.ntotal)
        if vectors is None:
            raise RuntimeError("Failed to reconstruct vectors from the units index")
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.dimension = int(self.index.d)
        self.num_frames = int(self.index.ntotal)
        self.k = min(int(k), self.num_frames)
        if self.k <= 0:
            raise ValueError("Retrieval k must be positive")

        self.target_mean = None
        meta_mean = self._meta.get("target_mean")
        if meta_mean is not None:
            arr = np.asarray(meta_mean, dtype=np.float32)
            if arr.shape == (self.dimension,) and np.isfinite(arr).all():
                self.target_mean = arr
        if self.target_mean is None:
            self.target_mean = self.vectors.mean(axis=0, dtype=np.float32)

    @torch.no_grad()
    def blend(self, units, index_rate, frame_weights=None):
        rate = validate_index_rate(index_rate)
        if rate == 0.0 or units.numel() == 0:
            return units
        if units.dim() != 3:
            raise ValueError(
                f"Expected units of shape [B, T, D], got {tuple(units.shape)}"
            )
        if units.size(-1) != self.dimension:
            raise ValueError(
                f"Unit dimension {units.size(-1)} does not match "
                f"index dimension {self.dimension}"
            )

        batch_size, n_frames, dim = units.shape
        if frame_weights is None:
            weights_f = np.ones((batch_size, n_frames), dtype=np.float32)
        else:
            if isinstance(frame_weights, torch.Tensor):
                weights_f = frame_weights.detach().cpu().numpy()
            else:
                weights_f = frame_weights
            weights_f = np.array(weights_f, dtype=np.float32, copy=True)
            if weights_f.ndim == 1:
                if weights_f.shape[0] != n_frames:
                    raise ValueError(
                        f"frame_weights length {weights_f.shape[0]} does not "
                        f"match unit frames {n_frames}"
                    )
                weights_f = np.tile(weights_f[None, :], (batch_size, 1))
            elif weights_f.shape != (batch_size, n_frames):
                raise ValueError(
                    f"frame_weights shape {weights_f.shape} does not match "
                    f"units batch/frames {(batch_size, n_frames)}"
                )
            np.nan_to_num(
                weights_f, copy=False, nan=0.0, posinf=1.0, neginf=0.0
            )
            np.clip(weights_f, 0.0, 1.0, out=weights_f)

        effective_rate = rate * weights_f
        active_mask = effective_rate > 0.0
        if not active_mask.any():
            return units

        units_np = (
            units.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
            .reshape(batch_size, n_frames, dim)
        )
        weight_sum = weights_f.sum(axis=1, keepdims=True)
        weighted_units = np.sum(
            units_np * weights_f[:, :, None], axis=1, dtype=np.float32
        )
        source_mean = np.divide(
            weighted_units,
            weight_sum,
            out=np.zeros_like(weighted_units),
            where=weight_sum > 0,
        )

        active_flat = np.flatnonzero(active_mask.reshape(-1))
        flat_units = units_np.reshape(-1, dim)
        active_units = flat_units[active_flat]
        batch_indices = active_flat // n_frames
        queries = (
            active_units
            - source_mean[batch_indices]
            + self.target_mean[None, :]
        )

        retrieved = np.empty_like(active_units)
        chunk_size = 2048
        for start in range(0, queries.shape[0], chunk_size):
            end = min(start + chunk_size, queries.shape[0])
            score, neighbor_idx = self.index.search(
                queries[start:end], self.k
            )
            score = np.maximum(score, np.float32(WEIGHT_EPS))
            neighbor_weights = np.float32(1.0) / score
            neighbor_sum = neighbor_weights.sum(axis=1, keepdims=True)
            neighbor_weights = np.divide(
                neighbor_weights,
                neighbor_sum,
                out=np.zeros_like(neighbor_weights),
                where=neighbor_sum > 0,
            )
            retrieved[start:end] = np.sum(
                self.vectors[neighbor_idx] * neighbor_weights[:, :, None],
                axis=1,
                dtype=np.float32,
            )

        active_indices_t = torch.from_numpy(active_flat).to(
            device=units.device, dtype=torch.long
        )
        out_flat = units.reshape(-1, dim).clone()
        source_active = out_flat.index_select(0, active_indices_t).to(
            dtype=torch.float32
        )
        retrieved_t = torch.from_numpy(retrieved).to(
            device=units.device, dtype=torch.float32
        )
        alpha = torch.from_numpy(
            effective_rate.reshape(-1)[active_flat]
        ).to(device=units.device, dtype=torch.float32).unsqueeze(1)
        blended = (
            (1.0 - alpha) * source_active + alpha * retrieved_t
        ).to(dtype=units.dtype)
        out_flat.index_copy_(0, active_indices_t, blended)
        return out_flat.reshape(batch_size, n_frames, dim)
