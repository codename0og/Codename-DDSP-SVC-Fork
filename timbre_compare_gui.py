import os
import queue
import sys
import threading
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reflow.timbre_loss import TimbreEmbeddingLoss  # noqa: E402

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    HAS_DND = True
except ImportError:
    from tkinter import Tk as TkinterDnD

    DND_FILES = None
    HAS_DND = False

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402


SAMPLE_RATE = 16000
SEG_SECONDS = 2.0
HOP_SECONDS = 1.0
SEG_SAMPLES = int(SAMPLE_RATE * SEG_SECONDS)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_SECONDS)
AUDIO_TYPES = (
    ("Audio files", "*.wav *.flac *.ogg *.mp3 *.m4a"),
    ("All files", "*.*"),
)


class TimbreAnalyzer:
    """Frozen ReDimNet2 embedder, cached for repeated comparisons."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.device_name = torch.cuda.get_device_name(0)
        else:
            self.device_name = "CPU"
        self.loss = TimbreEmbeddingLoss(
            {"weight": 1.0, "warmup_steps": 0, "max_samples": 0},
            sample_rate=SAMPLE_RATE,
            device=self.device,
        )
        self.batch_size = 16 if self.device.type == "cuda" else 4

    @staticmethod
    def _load_audio(path):
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
        except Exception:
            import librosa

            mono, sr = librosa.load(path, sr=None, mono=True)
        duration = len(mono) / float(sr)
        if sr != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=int(sr),
                new_freq=SAMPLE_RATE,
                lowpass_filter_width=64,
            )
            with torch.inference_mode():
                mono = (
                    resampler(torch.from_numpy(mono).unsqueeze(0))
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr), duration

    def _embed(self, wav, starts, progress_cb=None, label=""):
        outputs = []
        total = len(starts)
        with torch.inference_mode():
            for offset in range(0, total, self.batch_size):
                batch_starts = starts[offset : offset + self.batch_size]
                batch = np.empty((len(batch_starts), SEG_SAMPLES), dtype=np.float32)
                for i, start in enumerate(batch_starts):
                    seg = wav[start : start + SEG_SAMPLES]
                    if len(seg) < SEG_SAMPLES:
                        seg = np.pad(seg, (0, SEG_SAMPLES - len(seg)))
                    batch[i] = seg
                x = torch.from_numpy(batch).to(self.device)
                emb = self.loss._extract_embedding(x).float().cpu().numpy()
                outputs.append(emb)
                if progress_cb is not None:
                    progress_cb(min(offset + len(batch_starts), total), total, label)
        return np.concatenate(outputs, axis=0)

    def analyze(self, path_a, path_b, path_source, progress_cb=None):
        if progress_cb is not None:
            progress_cb(0, 1, "Loading audio...")

        wav_a, sr_a, dur_a = self._load_audio(path_a)
        wav_b, sr_b, dur_b = self._load_audio(path_b)
        wav_s, sr_s, dur_s = self._load_audio(path_source)

        common_len = min(len(wav_a), len(wav_b), len(wav_s))
        wav_a = wav_a[:common_len]
        wav_b = wav_b[:common_len]
        wav_s = wav_s[:common_len]

        if common_len <= SEG_SAMPLES:
            all_starts = [0]
        else:
            all_starts = list(range(0, common_len - SEG_SAMPLES + 1, HOP_SAMPLES))
            if all_starts[-1] + SEG_SAMPLES < common_len:
                all_starts.append(common_len - SEG_SAMPLES)

        source_rms = np.array(
            [
                float(np.sqrt(np.mean(wav_s[s : s + SEG_SAMPLES] ** 2)))
                for s in all_starts
            ],
            dtype=np.float64,
        )
        max_rms = float(source_rms.max()) if len(source_rms) else 0.0
        if max_rms > 0:
            active_mask = source_rms >= max(1e-5, 0.01 * max_rms)
        else:
            active_mask = np.zeros_like(source_rms, dtype=bool)
        active_starts = [s for s, keep in zip(all_starts, active_mask) if keep]
        if not active_starts:
            active_starts = all_starts

        if progress_cb is not None:
            progress_cb(0, 3, f"Embedding Model A ({len(active_starts)} windows)...")
        emb_a = self._embed(
            wav_a,
            active_starts,
            progress_cb=(
                None
                if progress_cb is None
                else lambda done, total, _: progress_cb(done, total * 3, "Embedding Model A...")
            ),
            label="A",
        )
        if progress_cb is not None:
            progress_cb(0, 3, f"Embedding Model B ({len(active_starts)} windows)...")
        emb_b = self._embed(
            wav_b,
            active_starts,
            progress_cb=(
                None
                if progress_cb is None
                else lambda done, total, _: progress_cb(
                    len(active_starts) + done, total * 3, "Embedding Model B..."
                )
            ),
            label="B",
        )
        if progress_cb is not None:
            progress_cb(0, 3, f"Embedding Source ({len(active_starts)} windows)...")
        emb_s = self._embed(
            wav_s,
            active_starts,
            progress_cb=(
                None
                if progress_cb is None
                else lambda done, total, _: progress_cb(
                    2 * len(active_starts) + done, total * 3, "Embedding Source..."
                )
            ),
            label="S",
        )

        cos_a = np.sum(emb_a * emb_s, axis=1)
        cos_b = np.sum(emb_b * emb_s, axis=1)
        diff = cos_a - cos_b

        mean_a = float(cos_a.mean())
        mean_b = float(cos_b.mean())
        mean_diff = float(diff.mean())
        med_a = float(np.median(cos_a))
        med_b = float(np.median(cos_b))

        def mean_embedding_cos(emb_x, emb_y):
            mx = emb_x.mean(axis=0)
            my = emb_y.mean(axis=0)
            denom = float(np.linalg.norm(mx) * np.linalg.norm(my))
            return float(np.dot(mx, my) / denom) if denom > 0 else 0.0

        global_a = mean_embedding_cos(emb_a, emb_s)
        global_b = mean_embedding_cos(emb_b, emb_s)

        n = len(diff)
        if n > 1:
            se = float(diff.std(ddof=1) / np.sqrt(n))
            ci_low = mean_diff - 1.96 * se
            ci_high = mean_diff + 1.96 * se
        else:
            se = 0.0
            ci_low = ci_high = mean_diff

        if ci_low <= 0.0 <= ci_high:
            verdict = "Too close to call from timbre similarity alone."
            winner = "tie"
        elif mean_diff > 0:
            verdict = (
                "Model A leaks more source timbre (closer to Source). "
                "Model B is less source-like -> better Esdeath-preservation candidate."
            )
            winner = "B"
        else:
            verdict = (
                "Model B leaks more source timbre (closer to Source). "
                "Model A is less source-like -> better Esdeath-preservation candidate."
            )
            winner = "A"

        win_a = float(np.mean(diff > 0))
        win_b = float(np.mean(diff < 0))
        return {
            "winner": winner,
            "verdict": verdict,
            "device": f"{self.device.type} ({self.device_name})",
            "mean_a": mean_a,
            "mean_b": mean_b,
            "median_a": med_a,
            "median_b": med_b,
            "global_a": global_a,
            "global_b": global_b,
            "delta": mean_diff,
            "se": se,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "win_a": win_a,
            "win_b": win_b,
            "n_windows": n,
            "n_total_windows": len(all_starts),
            "durations": (dur_a, dur_b, dur_s),
            "sr_original": (sr_a, sr_b, sr_s),
            "files": (path_a, path_b, path_source),
        }


_analyzer = None


def get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = TimbreAnalyzer()
    return _analyzer


class TimbreCompareApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Timbre Leak Compare - ReDimNet2 B4-LM (vox2)")
        self.root.geometry("820x700")
        self.root.minsize(720, 620)
        self.root.configure(bg="#f3f4f6")

        self.paths = {"a": "", "b": "", "source": ""}
        self.slot_widgets = {}
        self.result_queue = queue.Queue()
        self.running = False
        self.status_var = tk.StringVar(value="Drop files below, then click Analyze.")
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_ui()
        self.root.after(100, self._poll_queue)

    def _build_ui(self):
        outer = tk.Frame(self.root, bg="#f3f4f6", padx=18, pady=14)
        outer.pack(fill="both", expand=True)

        tk.Label(
            outer,
            text="Source-Timbre Leakage Comparison",
            font=("Segoe UI", 16, "bold"),
            bg="#f3f4f6",
            fg="#111827",
        ).pack(anchor="w")
        dnd_text = (
            "Drag and drop one audio file into each box, or click a box to browse."
            if HAS_DND
            else "tkinterdnd2 is unavailable: click a box to browse."
        )
        tk.Label(
            outer,
            text=dnd_text + "  Higher cosine to Source = more source timbre leakage.",
            font=("Segoe UI", 9),
            bg="#f3f4f6",
            fg="#4b5563",
        ).pack(anchor="w", pady=(2, 12))

        slots = [
            ("a", "Model A output"),
            ("b", "Model B output"),
            ("source", "Source used for conversion"),
        ]
        for key, title in slots:
            self._make_drop_slot(outer, key, title)

        options = tk.Frame(outer, bg="#f3f4f6")
        options.pack(fill="x", pady=(12, 6))
        tk.Label(
            options,
            text=f"Segmentation: {SEG_SECONDS:g} s windows, {HOP_SECONDS:g} s hop, "
            "near-silent source windows skipped.",
            font=("Segoe UI", 9),
            bg="#f3f4f6",
            fg="#4b5563",
        ).pack(side="left")

        button_row = tk.Frame(outer, bg="#f3f4f6")
        button_row.pack(fill="x", pady=(6, 8))
        self.analyze_button = tk.Button(
            button_row,
            text="Analyze",
            command=self._start_analyze,
            font=("Segoe UI", 10, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=24,
            pady=7,
            cursor="hand2",
            state="disabled",
        )
        self.analyze_button.pack(side="left")
        self.clear_button = tk.Button(
            button_row,
            text="Clear",
            command=self._clear,
            font=("Segoe UI", 10),
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
            state="disabled",
        )
        self.clear_button.pack(side="left", padx=(8, 0))
        self.device_label = tk.Label(
            button_row,
            text="",
            font=("Segoe UI", 9),
            bg="#f3f4f6",
            fg="#6b7280",
        )
        self.device_label.pack(side="right")

        self.progress = ttk.Progressbar(
            outer,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
        )
        self.progress.pack(fill="x", pady=(2, 4))
        tk.Label(
            outer,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            bg="#f3f4f6",
            fg="#374151",
            anchor="w",
        ).pack(fill="x", pady=(0, 10))

        result_frame = tk.Frame(
            outer,
            bg="white",
            highlightbackground="#d1d5db",
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        result_frame.pack(fill="both", expand=True)
        self.verdict_label = tk.Label(
            result_frame,
            text="No result yet.",
            font=("Segoe UI", 13, "bold"),
            bg="white",
            fg="#111827",
            justify="left",
            anchor="w",
            wraplength=740,
        )
        self.verdict_label.pack(fill="x", anchor="w")
        self.score_labels = tk.Label(
            result_frame,
            text="",
            font=("Segoe UI", 10),
            bg="white",
            fg="#1f2937",
            justify="left",
            anchor="w",
        )
        self.score_labels.pack(fill="x", anchor="w", pady=(8, 4))
        self.detail_text = tk.Text(
            result_frame,
            height=9,
            wrap="word",
            font=("Consolas", 9),
            relief="flat",
            bg="white",
            fg="#374151",
            state="disabled",
        )
        self.detail_text.pack(fill="both", expand=True, pady=(4, 0))

        tk.Label(
            outer,
            text="Timbre similarity is a proxy for source leakage, not a full quality score. "
            "Lower source similarity is better only if the output still sounds like Esdeath.",
            font=("Segoe UI", 8),
            bg="#f3f4f6",
            fg="#6b7280",
            wraplength=770,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def _make_drop_slot(self, parent, key, title):
        frame = tk.Frame(
            parent,
            bg="white",
            highlightbackground="#cbd5e1",
            highlightthickness=1,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        frame.pack(fill="x", pady=4)
        name_label = tk.Label(
            frame,
            text=title,
            font=("Segoe UI", 10, "bold"),
            bg="white",
            fg="#111827",
            anchor="w",
        )
        name_label.pack(side="left")
        path_label = tk.Label(
            frame,
            text="Drop audio here or click to browse",
            font=("Segoe UI", 9),
            bg="white",
            fg="#9ca3af",
            anchor="w",
            justify="left",
            wraplength=470,
        )
        path_label.pack(side="left", padx=(12, 0), fill="x", expand=True)
        browse_button = tk.Button(
            frame,
            text="Browse",
            command=lambda k=key: self._browse(k),
            font=("Segoe UI", 9),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        browse_button.pack(side="right")

        self.slot_widgets[key] = {
            "frame": frame,
            "name": name_label,
            "path": path_label,
            "browse": browse_button,
        }

        for widget in (frame, name_label, path_label):
            widget.bind("<Button-1>", lambda _e, k=key: self._browse(k))
            if HAS_DND:
                try:
                    widget.drop_target_register(DND_FILES)
                    widget.dnd_bind("<<Drop>>", lambda e, k=key: self._on_drop(e, k))
                except Exception:
                    pass

    def _set_path(self, key, path):
        path = os.path.abspath(os.path.expanduser(path.strip()))
        if not os.path.isfile(path):
            messagebox.showerror("Invalid file", f"File not found:\n{path}")
            return
        self.paths[key] = path
        label = self.slot_widgets[key]["path"]
        label.configure(text=os.path.basename(path), fg="#111827")
        self.slot_widgets[key]["frame"].configure(highlightbackground="#22c55e")
        self._update_buttons()

    def _browse(self, key):
        if self.running:
            return
        initial = os.path.dirname(self.paths.get(key) or "") or str(REPO_ROOT)
        path = filedialog.askopenfilename(
            title=f"Select audio for {key}",
            initialdir=initial if os.path.isdir(initial) else str(REPO_ROOT),
            filetypes=AUDIO_TYPES,
        )
        if path:
            self._set_path(key, path)

    def _on_drop(self, event, key):
        if self.running:
            return event.action
        try:
            items = self.root.tk.splitlist(event.data)
        except Exception:
            items = [event.data]
        if items:
            path = items[0].strip("{}")
            self._set_path(key, path)
        return event.action

    def _update_buttons(self):
        ready = all(self.paths.values()) and not self.running
        self.analyze_button.configure(state="normal" if ready else "disabled")
        self.clear_button.configure(state="disabled" if self.running else "normal")

    def _clear(self):
        if self.running:
            return
        self.paths = {"a": "", "b": "", "source": ""}
        for widgets in self.slot_widgets.values():
            widgets["path"].configure(
                text="Drop audio here or click to browse", fg="#9ca3af"
            )
            widgets["frame"].configure(highlightbackground="#cbd5e1")
        self.verdict_label.configure(text="No result yet.", fg="#111827")
        self.score_labels.configure(text="")
        self._set_detail("")
        self.progress_var.set(0.0)
        self.status_var.set("Drop files below, then click Analyze.")
        self._update_buttons()

    def _start_analyze(self):
        if self.running or not all(self.paths.values()):
            return
        self.running = True
        self._update_buttons()
        self.verdict_label.configure(
            text="Analyzing timbre against source...", fg="#111827"
        )
        self.score_labels.configure(text="")
        self._set_detail("")
        self.progress_var.set(0.0)
        self.status_var.set("Starting analysis...")

        paths = dict(self.paths)
        threading.Thread(
            target=self._worker,
            args=(paths["a"], paths["b"], paths["source"]),
            daemon=True,
        ).start()

    def _worker(self, path_a, path_b, path_source):
        try:
            self.result_queue.put(("progress", 0, "Loading ReDimNet2 model..."))
            analyzer = get_analyzer()
            result = analyzer.analyze(
                path_a,
                path_b,
                path_source,
                progress_cb=lambda done, total, msg: self.result_queue.put(
                    ("progress", 0 if total <= 0 else 100.0 * done / total, msg)
                ),
            )
            self.result_queue.put(("done", result))
        except Exception as exc:
            traceback.print_exc()
            self.result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_queue(self):
        try:
            while True:
                item = self.result_queue.get_nowait()
                kind = item[0]
                if kind == "progress":
                    _, pct, msg = item
                    self.progress_var.set(float(pct))
                    self.status_var.set(msg)
                elif kind == "done":
                    self.running = False
                    self.progress_var.set(100.0)
                    self.status_var.set("Done.")
                    self.device_label.configure(text=f"Device: {item[1]['device']}")
                    self._show_result(item[1])
                    self._update_buttons()
                elif kind == "error":
                    self.running = False
                    self.status_var.set("Analysis failed.")
                    messagebox.showerror("Timbre comparison failed", item[1])
                    self._update_buttons()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _set_detail(self, text):
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", text)
        self.detail_text.configure(state="disabled")

    def _show_result(self, result):
        winner = result["winner"]
        if winner == "tie":
            fg = "#374151"
        else:
            fg = "#b45309"
        self.verdict_label.configure(text=result["verdict"], fg=fg)

        delta = result["delta"]
        sign = "+" if delta >= 0 else ""

        def short_name(path):
            name = os.path.basename(path)
            return name if len(name) <= 52 else name[:49] + "..."

        score_text = (
            f"Model A ({short_name(result['files'][0])})\n"
            f"  source cosine: {result['mean_a']:.4f}\n"
            f"Model B ({short_name(result['files'][1])})\n"
            f"  source cosine: {result['mean_b']:.4f}\n"
            "Higher cosine = closer to source = more source leakage."
        )
        self.score_labels.configure(text=score_text)

        durations = result["durations"]
        compared = min(result["durations"])
        detail_lines = [
            f"Mean segment cosine to source (A - B): {sign}{delta:.4f} "
            f"(95% CI {result['ci_low']:+.4f} to {result['ci_high']:+.4f})",
            f"Median segment cosine: A={result['median_a']:.4f}  "
            f"B={result['median_b']:.4f}",
            f"Global mean-embedding cosine: A={result['global_a']:.4f}  "
            f"B={result['global_b']:.4f}",
            f"Closer to source per window: A={result['win_a'] * 100:.1f}%  "
            f"B={result['win_b'] * 100:.1f}%  "
            f"({result['n_windows']} active / {result['n_total_windows']} windows)",
            f"Durations: A={durations[0]:.2f}s  B={durations[1]:.2f}s  "
            f"Source={durations[2]:.2f}s  (compared first {compared:.2f}s)",
            "",
            f"Model A: {result['files'][0]}",
            f"Model B: {result['files'][1]}",
            f"Source:  {result['files'][2]}",
        ]
        self._set_detail("\n".join(detail_lines))


def main():
    if hasattr(sys, "frozen"):
        pass
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    app = TimbreCompareApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
