import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr

REPO = Path(__file__).resolve().parent
CACHE = REPO / "cache" / "gui"
OUT_DIR = CACHE / "outputs"
DEFAULT_CONFIG = REPO / "configs" / "reflow.yaml"
SKIP_DIRS = {".git", "cache", "pretrain", "__pycache__", ".venv", "node_modules", "utilities", "WORKSPACE"}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_original(uploaded, need_config=False):
    """Find the local repo file matching an uploaded Gradio copy."""
    uploaded = Path(uploaded)
    name, size = uploaded.name, uploaded.stat().st_size
    hits = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if name not in files:
            continue
        p = Path(root) / name
        try:
            if not p.is_file() or p.stat().st_size != size:
                continue
        except OSError:
            continue
        if need_config and not (p.parent / "config.yaml").exists():
            continue
        hits.append(p)
    if len(hits) > 1:
        digest = _sha256(uploaded)
        hits = [p for p in hits if _sha256(p) == digest]
    return hits[0] if hits else None


def _resolve_model(uploaded):
    if not uploaded:
        raise gr.Error("Drop a model checkpoint (.pt).")
    original = _find_original(uploaded, need_config=True)
    if original is not None:
        return str(original), ""
    uploaded = Path(uploaded)
    config = uploaded.parent / "config.yaml"
    warning = ""
    if not config.exists():
        shutil.copy2(DEFAULT_CONFIG, config)
        warning = ("No matching repo model/config found; using "
                   "configs/reflow.yaml as the model config.")
    return str(uploaded), warning


def _safe_suffix(suffix):
    suffix = (suffix or "").strip()
    if suffix.lower().endswith(".wav"):
        suffix = suffix[:-4]
    suffix = re.sub(r'[<>:"/\\|?*]', "_", suffix).strip()
    if not suffix:
        raise gr.Error("Enter an output suffix (e.g. _out).")
    return suffix


def _number(value, label, integer=False):
    try:
        return int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise gr.Error(f"{label} must be a valid number.")


def infer(
    audio_path,
    model_path,
    suffix,
    key,
    formant,
    spk_id,
    step,
    method,
    t_start,
    seed,
    rtol,
    atol,
    max_nfe,
):
    if not audio_path:
        raise gr.Error("Drop an input audio file.")

    model, warning = _resolve_model(model_path)
    original_input = _find_original(audio_path)
    source = original_input or Path(audio_path)
    suffix = _safe_suffix(suffix)
    out_dir = original_input.parent if original_input else OUT_DIR
    out_path = out_dir / f"{source.stem}{suffix}.wav"
    if original_input and out_path.resolve() == original_input.resolve():
        raise gr.Error("Output would overwrite the input; use a non-empty suffix.")
    out_dir.mkdir(parents=True, exist_ok=True)

    key = _number(key, "Pitch shift")
    formant = _number(formant, "Formant shift")
    spk_id = _number(spk_id, "Speaker ID", integer=True)
    step = _number(step, "Inference steps", integer=True)
    t_start = _number(t_start, "ReFlow Start Time (t_start)")
    seed = _number(seed, "Seed", integer=True)
    if step < 1:
        raise gr.Error("Inference steps must be at least 1.")
    if not 0.0 <= t_start <= 1.0:
        raise gr.Error("ReFlow Start Time (t_start) must be between 0.0 and 1.0.")
    if method not in ("dopri5", "euler", "rk4"):
        raise gr.Error("Solver must be dopri5, euler, or rk4.")

    cmd = [
        sys.executable, str(REPO / "main_reflow.py"),
        "-i", str(audio_path),
        "-m", model,
        "-o", str(out_path),
        "-id", str(spk_id),
        "-k", str(key),
        "-f", str(formant),
        "-step", str(step),
        "-method", method,
        "-ts", str(t_start),
        "-seed", str(seed),
    ]
    if method == "dopri5":
        rtol = _number(rtol, "rtol")
        atol = _number(atol, "atol")
        max_nfe = _number(max_nfe, "max-nfe", integer=True)
        if rtol <= 0 or atol <= 0 or max_nfe < 1:
            raise gr.Error("rtol/atol must be positive and max-nfe at least 1.")
        cmd += ["-rtol", str(rtol), "-atol", str(atol), "-max-nfe", str(max_nfe)]

    proc = subprocess.run(
        cmd, cwd=REPO, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    log = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0 or not out_path.exists():
        tail = "\n".join(log.splitlines()[-20:])
        raise gr.Error(f"Inference failed:\n{tail}")

    lines = [f"Saved: {out_path.resolve()}"]
    if warning:
        lines.append(warning)
    if original_input is None:
        lines.append(
            "Input was outside the project folder; output is in cache/gui/outputs "
            "(use the download button above)."
        )
    return str(out_path), "\n".join(lines)


def build_ui():
    with gr.Blocks(title="DDSP-SVC ReFlow Inference", analytics_enabled=False) as demo:
        gr.Markdown(
            "Drag & drop an input audio file and a model checkpoint (`.pt`). "
            "Output is written as `<input name><suffix>.wav`."
        )
        with gr.Row():
            audio_in = gr.Audio(
                label="Input audio", sources=["upload"], type="filepath",
                elem_id="input_audio",
            )
            model_in = gr.File(
                label="Model checkpoint (.pt)", file_types=[".pt"],
                type="filepath", elem_id="model_input",
            )
        suffix = gr.Textbox(
            label="Output suffix", value="_out", placeholder="_v3",
            info="Output name: <input name><suffix>.wav",
        )
        with gr.Row():
            key = gr.Number(label="Pitch shift (-k, semitones)", value=0, step=1)
            formant = gr.Number(label="Formant shift (-f, semitones)", value=0, step=1)
            spk_id = gr.Number(label="Speaker ID (-id)", value=1, precision=0)
            seed = gr.Number(label="Seed", value=1234, precision=0)
        with gr.Row():
            step = gr.Number(
                label="Inference steps (-step)", value=20, precision=0, minimum=1,
            )
            method = gr.Radio(
                choices=["dopri5", "euler", "rk4"], value="dopri5",
                label="Solver (-method)",
            )
            t_start = gr.Number(
                label="ReFlow Start Time (t_start)", value=0.0,
                minimum=0.0, maximum=1.0, step=0.05,
                info="0.0 = full ReFlow usage; 1.0 = ReFlow bypass (DDSP only)",
            )
        with gr.Group(visible=True) as dopri_box:
            with gr.Row():
                rtol = gr.Number(label="rtol (DOPRI5)", value=3e-4, step=1e-5)
                atol = gr.Number(label="atol (DOPRI5)", value=3e-6, step=1e-6)
                max_nfe = gr.Number(
                    label="max-nfe (DOPRI5)", value=1000, precision=0, minimum=1,
                )
        run = gr.Button("Infer", variant="primary", elem_id="run_infer")
        out_audio = gr.Audio(
            label="Output", type="filepath", interactive=False,
            buttons=["download"], elem_id="output_audio",
        )
        status = gr.Textbox(label="Status", lines=3, interactive=False)

        method.change(
            lambda m: gr.update(visible=(m == "dopri5")),
            inputs=method, outputs=dopri_box,
        )
        run.click(
            infer,
            inputs=[
                audio_in, model_in, suffix, key, formant, spk_id, step,
                method, t_start, seed, rtol, atol, max_nfe,
            ],
            outputs=[out_audio, status],
        )
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.queue()
    ui.launch(
        inbrowser=True,
        allowed_paths=[str(REPO)],
        max_file_size="1gb",
    )
