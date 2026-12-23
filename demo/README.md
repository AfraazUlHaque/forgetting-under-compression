---
title: Does Forgetting Survive Compression
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# Demo

Prepared for a Hugging Face Space but **not published**. Runs on CPU.

1. After the pilot, copy three checkpoints into `demo/models/`:
   - `checkpoints/original_s0/final.pt` -> `demo/models/original.pt`
   - `checkpoints/unlearn_rl_s0_<class>/final.pt` -> `demo/models/unlearned.pt`
   - `checkpoints/retrained_s0_<class>/final.pt` -> `demo/models/retrained.pt`
2. Write `demo/models/meta.json`: `{"forget_class": "<class>", "model": "deit_tiny_patch16_224"}`
3. `python demo/app.py`

Without models the app starts and says the models are NOT RUN.
