"""DeepFilterNet3 (pretrained) on WAV files. Run with .venv-dfn/bin/python -I.

usage: dfn_enhance.py OUT_DIR IN.wav [IN.wav ...]
Weights are cached by the df package in ~/.cache/DeepFilterNet.
"""
import sys
from pathlib import Path

import soundfile as sf
import torch
from df.enhance import enhance, init_df

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
model, state, _ = init_df(model_base_dir=None, log_level="ERROR")
for p in sys.argv[2:]:
    x, sr = sf.read(p, dtype="float32")
    assert sr == state.sr(), f"{p}: expected {state.sr()} Hz"
    y = enhance(model, state, torch.from_numpy(x)[None])[0].numpy()
    sf.write(out / Path(p).name, y, sr, subtype="FLOAT")
    print("dfn3", Path(p).name, flush=True)
