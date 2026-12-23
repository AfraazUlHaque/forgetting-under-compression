"""Gradio demo (CPU): does a forgotten class come back when tokens are merged?

Upload an image, move the merge-rate slider and compare Original, Unlearned and Retrained.
Models are read from demo/models/ (copy final.pt files there, see demo/README.md). Without
them the app still runs, but says the models are NOT RUN instead of showing predictions.

Run: python demo/app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import torch

from src.cifar_meta import CLASSES
from src.data import preprocess_pil
from src.models import create_vit, reduced_forward
from src.schedule import tokens_per_layer, vit_gmacs
from src.tome import Reducer

MODEL_DIR = Path(os.environ.get("DEMO_MODEL_DIR", Path(__file__).parent / "models"))  # env: code testing only
NAMES = ["original", "unlearned", "retrained"]


def load_models() -> tuple[dict, dict]:
    meta_path = MODEL_DIR / "meta.json"
    if not meta_path.exists():
        return {}, {}
    meta = json.loads(meta_path.read_text())
    models = {}
    for n in NAMES:
        m = create_vit(meta.get("model", "deit_tiny_patch16_224"), 100, pretrained=False)
        m.load_state_dict(torch.load(MODEL_DIR / f"{n}.pt", map_location="cpu", weights_only=True))
        models[n] = m.eval()
    return models, meta


MODELS, META = load_models()


@torch.no_grad()
def predict(image, r: int, mode: str):
    if not MODELS:
        msg = "**Models: NOT RUN.** Train them (see README) and copy them into `demo/models/`."
        return {}, {}, {}, msg
    x = preprocess_pil(image)
    forget = META["forget_class"]
    outs, lines = [], []
    for n in NAMES:
        t0 = time.perf_counter()
        logits, _, trace = reduced_forward(MODELS[n], x, Reducer(r=int(r), mode=mode), return_trace=True)
        ms = 1000 * (time.perf_counter() - t0)
        p = logits.softmax(-1)[0]
        top = p.topk(5)
        outs.append({CLASSES[i]: float(v) for v, i in zip(top.values, top.indices)})
        pred = CLASSES[int(p.argmax())]
        flag = " **<- forgotten class predicted**" if pred == forget else ""
        lines.append(f"| {n} | {pred}{flag} | {float(p[CLASSES.index(forget)]):.3f} | {ms:.0f} ms |")
    sched = tokens_per_layer(197, int(r), 12)
    md = (f"Forgotten class: **{forget}**. Mode: `{mode}`, r = {int(r)}.\n\n"
          f"Tokens per layer: {' -> '.join(map(str, sched))} "
          f"(analytic {vit_gmacs(int(r)):.2f} GMACs vs {vit_gmacs(0):.2f} at r=0).\n\n"
          "| model | top-1 | P(forgotten class) | measured latency (this CPU) |\n|---|---|---|---|\n" + "\n".join(lines))
    return outs[0], outs[1], outs[2], md


with gr.Blocks(title="Does forgetting survive compression?") as demo:
    gr.Markdown("# Does forgetting survive compression?\nA ViT was made to forget one CIFAR-100 class. "
                "Turn on token merging and watch whether it comes back. Images are shrunk to 32x32 "
                "first, like CIFAR-100.")
    with gr.Row():
        img = gr.Image(type="pil", label="image")
        with gr.Column():
            r = gr.Slider(0, 16, value=0, step=1, label="merges per layer (r)")
            mode = gr.Radio(["tome", "random", "prune"], value="tome", label="token reduction")
            btn = gr.Button("Run")
    with gr.Row():
        o1, o2, o3 = gr.Label(label="Original"), gr.Label(label="Unlearned"), gr.Label(label="Retrained")
    info = gr.Markdown()
    for trigger in (btn.click, r.release, mode.change):
        trigger(predict, [img, r, mode], [o1, o2, o3, info])

if __name__ == "__main__":
    demo.launch()
