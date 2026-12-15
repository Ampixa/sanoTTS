"""Convert the tiny voice golden fixtures (mcu/test/fixtures/en_hfc_26k/<row>.npz) into raw little-endian files the
C99 test (mcu/test/tiny_golden_main.c) reads without a numpy parser. numpy only; no sanotts import.

    python tools/tiny_fixtures_to_bin.py <fixture_dir> <out_dir>

Writes, per row: <name>.ids (int32), <name>.dur (int32), <name>.logd (float32), <name>.ctl (float32 [T, 66]),
<name>.audio (float32, the numpy runtime's render, seed 7); rows.txt ("name n_ids frames samples" per line); and
white.bin: reference values of nano_dsp._Synth._white (seed 7) for a few frames, recomputed here with the same formula
in float64, as float32 pairs [frame][slot][re, im] for the frames listed in white_frames.txt.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HOP = 256
N_OUT = 66
WHITE_FRAMES = (0, 1, 2, 111, 4095, 4096, 123456)
WHITE_SLOTS = 257  # noise_fft 512


def _splitmix64(x):
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _white(seed, frames, slots):
    """Same arithmetic as nano_dsp._Synth._white: [slots, len(frames)] complex128."""
    f = np.asarray(frames, dtype=np.uint64)[None, :]
    j = np.arange(slots, dtype=np.uint64)[:, None]
    with np.errstate(over="ignore"):
        key = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) ^ (f << np.uint64(20)) ^ j
    u1 = (_splitmix64(key) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    u2 = (_splitmix64(key ^ np.uint64(0xD1B54A32D192ED03)) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    r = np.sqrt(-2.0 * np.log1p(-u1))
    return r * np.cos(2.0 * math.pi * u2) + 1j * (r * np.sin(2.0 * math.pi * u2))


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    index = src / "index.json"
    if not index.is_file():
        print(f"error: {index} not found", file=sys.stderr)
        return 1
    rows = json.loads(index.read_text())["rows"]
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in rows:
        name = r["name"]
        p = src / f"{name}.npz"
        if not p.is_file():
            print(f"error: {p} not found (fixtures are not versioned; see tools/make_tiny_audio_golden.py)",
                  file=sys.stderr)
            return 1
        z = np.load(p)
        missing = {"ids", "dur", "logd", "ctl", "audio"} - set(z.files)
        if missing:
            print(f"error: {p} lacks {sorted(missing)}", file=sys.stderr)
            return 1
        ids, dur, logd, ctl, audio = (z[k] for k in ("ids", "dur", "logd", "ctl", "audio"))
        n, t = ids.size, int(dur.sum())
        checks = [
            (ids.ndim == 1 and n == r["n_ids"], "ids shape"),
            (dur.shape == (n,) and logd.shape == (n,), "dur/logd shape"),
            (ctl.shape == (t, N_OUT) and t == r["frames"], "ctl shape"),
            (audio.shape == ((t - 1) * HOP,), "audio length"),
            (all(np.all(np.isfinite(a)) for a in (logd, ctl, audio)), "finite"),
        ]
        for ok, what in checks:
            if not ok:
                print(f"error: {name}: unexpected {what}", file=sys.stderr)
                return 1
        ids.astype("<i4").tofile(out / f"{name}.ids")
        dur.astype("<i4").tofile(out / f"{name}.dur")
        logd.astype("<f4").tofile(out / f"{name}.logd")
        ctl.astype("<f4").tofile(out / f"{name}.ctl")
        audio.astype("<f4").tofile(out / f"{name}.audio")
        lines.append(f"{name} {n} {t} {audio.size}")
    (out / "rows.txt").write_text("\n".join(lines) + "\n")
    w = _white(7, WHITE_FRAMES, WHITE_SLOTS).T  # [frames, slots]
    np.stack([w.real, w.imag], -1).astype("<f4").tofile(out / "white.bin")
    (out / "white_frames.txt").write_text(" ".join(str(f) for f in WHITE_FRAMES) + f"\n{WHITE_SLOTS}\n")
    print(f"wrote {len(lines)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
