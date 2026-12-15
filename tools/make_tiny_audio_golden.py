"""Add the numpy runtime's audio to the tiny voice fixtures (mcu/test/fixtures/en_hfc_26k/<row>.npz, key "audio",
float32, seed 7). The C99 (mcu/test/tiny_golden_main.c) and JS (npmpkg/test/tiny.test.mjs) runtimes are gated
against it. Run from the repo root: PYTHONPATH=pypkg python tools/make_tiny_audio_golden.py"""
import json
from pathlib import Path

import numpy as np

from sanotts import nano_tiny, voicepack

root = Path(__file__).resolve().parents[1]
fix = root / "mcu" / "test" / "fixtures" / "en_hfc_26k"
w = nano_tiny.parse_blob(voicepack.load_voice(voice_dir=root / "mcu" / "models" / "en-hfc-26k").model)
for r in json.load(open(fix / "index.json"))["rows"]:
    p = fix / f"{r['name']}.npz"
    z = dict(np.load(p))
    z["audio"] = nano_tiny.synthesize_ids(w, z["ids"], seed=7).astype(np.float32)
    np.savez(p, **z)
    print(r["name"], z["audio"].size, float(np.abs(z["audio"]).max()))
