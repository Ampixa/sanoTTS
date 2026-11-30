#!/usr/bin/env python3
"""Golden dump of pypkg/sanotts/nano_dsp.py for the JavaScript port (web/nano_dsp.js).

Writes tools/fixtures/nano_dsp_golden/{golden.bin,index.json}: every array is raw little-endian data at a byte
offset in golden.bin, described in index.json (dtype, shape, offset). Arrays whose Python dtype is float32 are
stored as float32 (exact); float64 arrays are stored as float64 where small and as float32 where a full-precision
copy would blow the fixture budget (index.json records both the stored dtype and the Python dtype).

Cases:
  real215  a real German mel (nano front of web/voices/german-nano on a fixed sentence; needs piper-tts + espeak)
  rand30   fixed-seed random mel, shaped like the package tests' (standard normal - 4)
  rand64   another fixed-seed random mel, scaled to cover the clamp regions
  edge2    T = 2, the shortest legal utterance

Per case: mel input, controls (head outputs), frame params (f0, amp, env, th), harmonic tables, harmonic part,
noise part (OLA output), final audio, and a DspStream run with irregular push sizes 7/13/1/29 (cycled). To stay under the 3 MB fixture budget only the
first 16 table rows are kept, and the running phase only for cases of <= 32 frames.
Extra weight configurations (random weights, fixed seed, written as deflated .npz next to the dump so the JS
loader's float32 + deflate path is exercised): `alt_clamp` (min phase with the envelope clamp active, the FFT
path; noise_fft 1024) and `alt_nominphase` (theta-only phases; noise_fft 1024); each with one 40-frame mel,
storing controls, audio and the 7/13/1/29 stream push sizes.
Shared: band-interp and min-phase matrices, white-noise spectra (cached frames and frames past the cache),
splitmix64 test vectors.

Run (from the repo root):  python3 tools/dump_nano_dsp_golden.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pypkg"))

from sanotts import nano, nano_dsp  # noqa: E402

VOICE = ROOT / "web/voices/german-nano"
OUT = ROOT / "tools/fixtures/nano_dsp_golden"
SENTENCE = "Guten Morgen, wie geht es Ihnen heute?"
SCHEDULE = (7, 13, 1, 29)
SEED = 7
TABLE_ROWS = 16  # leading rows of each case's harmonic tables kept (a table row is 4 KB)


class Blob:
    def __init__(self):
        self.parts: list[bytes] = []
        self.offset = 0
        self.index: dict = {}

    def add(self, name: str, arr: np.ndarray, store: str | None = None):
        arr = np.asarray(arr)
        py_dtype = str(arr.dtype)
        if store is None:
            store = {"float64": "float64", "float32": "float32", "int64": "int64", "uint64": "uint64",
                     "int32": "int32"}[py_dtype]
        data = np.ascontiguousarray(arr.astype("<" + np.dtype(store).str[1:])).tobytes()
        pad = (-self.offset) % 8
        if pad:
            self.parts.append(b"\0" * pad)
            self.offset += pad
        self.index[name] = {"dtype": store, "python_dtype": py_dtype, "shape": list(arr.shape),
                            "offset": self.offset, "bytes": len(data)}
        self.parts.append(data)
        self.offset += len(data)


def real_mel() -> np.ndarray:
    from sanotts.piper_front import PiperFront  # needs piper-tts and its espeak data
    ids = PiperFront(VOICE / "piper-phoneme-config.json").sentences(SENTENCE)[0]
    meta = nano.parse_meta_header(VOICE / "nano_q8_meta.h")
    fw = nano.NanoWeights((VOICE / "front_q8.bin").read_bytes(), None, meta)
    i = np.asarray(ids, dtype=np.int64)
    dur = nano.duration_forward(fw, i).astype(np.int64)
    plan = nano.acoustic_plan(fw, i, dur)
    return nano.acoustic_frames(fw, plan, 0, plan.frames).astype(np.float32)


def stream(w, mel):
    s, k, outs, i = nano_dsp.DspStream(w, seed=SEED), 0, [], 0
    t = mel.shape[1]
    while k < t:
        b = min(t, k + SCHEDULE[i % len(SCHEDULE)])
        outs.append(s.push(mel[:, k:b], final=b == t))
        k, i = b, i + 1
    return np.concatenate(outs), np.array([o.size for o in outs], dtype=np.int64)


def dump_case(blob: Blob, name: str, w, mel: np.ndarray, table_rows: int):
    t = mel.shape[1]
    h = nano_dsp.controls(w, mel, True, True)
    syn = nano_dsp._Synth(w, SEED)
    f0, amp, env, th = syn.frame_params(h)
    tab = syn.tables(amp, th)
    n = (t - 1) * nano_dsp.HOP
    pos = np.arange(n) / nano_dsp.HOP
    lo = np.minimum(np.floor(pos).astype(np.int64), t - 1)
    hi = np.minimum(lo + 1, t - 1)
    a = np.clip(pos - lo, 0.0, 1.0)
    f0_s = f0[lo] * (1 - a) + f0[hi] * a
    phase = np.remainder(np.cumsum(2.0 * np.pi * f0_s / nano_dsp.SR), 2.0 * np.pi)
    harm = nano_dsp._harm_from_tables(tab, lo, hi, a, phase)
    ola = nano_dsp._OLA(w.noise_fft)
    ola.set_total(t)
    noise = ola.push(env * syn.white(0, t))
    audio = (harm + noise[:n]).astype(np.float32)
    ref = nano_dsp.render(w, mel, seed=SEED)
    if not np.array_equal(audio, ref):
        raise RuntimeError(f"{name}: staged pipeline differs from render()")
    st, sizes = stream(w, mel)
    big = t > 32
    blob.add(f"{name}.mel", mel.astype(np.float32))
    blob.add(f"{name}.controls", h)
    blob.add(f"{name}.f0", f0)
    blob.add(f"{name}.amp", amp, "float32" if big else None)
    blob.add(f"{name}.env", np.ascontiguousarray(env))  # float32 [n_bins, t], as Python returns it
    blob.add(f"{name}.th", th, "float32" if big else None)
    blob.add(f"{name}.tables", tab[:table_rows])
    if t <= 32:  # the running phase is internal to render(); kept in float64 for the small cases only
        blob.add(f"{name}.phase", phase)
    blob.add(f"{name}.harm", harm.astype(np.float32))  # float32 values held in float64: exact
    blob.add(f"{name}.noise", noise, "float32" if big else None)
    blob.add(f"{name}.audio", audio)
    blob.add(f"{name}.stream", st)
    blob.add(f"{name}.stream_sizes", sizes)
    return {"frames": t, "samples": n, "table_rows": table_rows, "audio_peak": float(np.abs(audio).max()),
            "stream_vs_render_max_abs": float(np.abs(st - ref).max()) if st.shape == ref.shape else None,
            "bands_max": float(h[:, 2:2 + w.harm_bands].max())}


def alt_weights(seed, minphase, mp_noclamp, noise_fft, band_bias):
    """Random weights shaped like the package tests' (_weights in tests/test_nano_dsp.py), dim 16, 12/8 bands."""
    r = np.random.default_rng(seed)
    n = lambda *s: r.standard_normal(s) * 0.1  # noqa: E731
    dim, hb, nb = 16, 12, 8
    blk = [{"dw_w": n(dim, 1, 5), "dw_b": n(dim), "n_w": 1 + n(dim), "n_b": n(dim), "p1_w": n(2 * dim, dim),
            "p1_b": n(2 * dim), "p2_w": n(dim, 2 * dim), "p2_b": n(dim), "gamma": 0.1 + n(dim), "left": 3, "right": 1}
           for _ in range(2)]
    head_b = np.concatenate([[0.0, 2.0], np.full(hb, band_bias), np.full(nb, -5.0)])
    head_w = n(2 + hb + nb, dim) * 3.0  # spread the band values so the clamp case really crosses 4
    return nano_dsp.DspWeights(n(dim, 100, 3), n(dim), 1, 1, blk, 1 + n(dim), n(dim), head_w, head_b,
                               n(nano_dsp.N_HARM), minphase, hb, nb, noise_fft, mp_noclamp)


def dump_alt(blob: Blob, name: str, w, mel: np.ndarray):
    path = OUT / f"{name}.npz"
    w.save_npz(path)  # float32 on disk
    z = dict(np.load(path))
    np.savez_compressed(path, **z)  # deflated members
    w = nano_dsp.DspWeights.load_npz(path)  # the float32-rounded weights the JS side loads
    h = nano_dsp.controls(w, mel, True, True)
    audio = nano_dsp.render(w, mel, seed=SEED)
    st, sizes = stream(w, mel)
    blob.add(f"{name}.mel", mel)
    blob.add(f"{name}.controls", h)
    blob.add(f"{name}.audio", audio)
    blob.add(f"{name}.stream_sizes", sizes)  # the stream itself is checked against render() (budget)
    bands = h[:, 2:2 + w.harm_bands]
    return {"weights": str(path.relative_to(ROOT)), "frames": mel.shape[1], "samples": audio.size,
            "minphase": w.minphase, "mp_noclamp": w.mp_noclamp, "noise_fft": w.noise_fft,
            "bands_max": float(bands.max()), "stream_vs_render_max_abs": float(np.abs(st - audio).max()), "audio_peak": float(np.abs(audio).max()),
            "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    w = nano_dsp.DspWeights.load_npz(VOICE / "dsp_decoder.npz")
    blob = Blob()
    cases = {}
    rng = np.random.default_rng(1234)
    mels = {
        "real215": real_mel(),
        "rand30": (rng.standard_normal((100, 30)) - 4.0).astype(np.float32),
        "rand64": (rng.standard_normal((100, 64)) * 3.0 - 4.0).astype(np.float32),
        "edge2": (rng.standard_normal((100, 2)) - 4.0).astype(np.float32),
    }
    for name, mel in mels.items():
        cases[name] = dump_case(blob, name, w, mel, min(TABLE_ROWS, mel.shape[1]))

    OUT.mkdir(parents=True, exist_ok=True)
    alt = {}
    for name, kw in (("alt_clamp", dict(seed=11, minphase=True, mp_noclamp=False, noise_fft=1024, band_bias=3.0)),
                     ("alt_nominphase", dict(seed=12, minphase=False, mp_noclamp=False, noise_fft=1024, band_bias=-3.0))):
        alt[name] = dump_alt(blob, name, alt_weights(**kw), (rng.standard_normal((100, 40)) - 4.0).astype(np.float32))
    if alt["alt_clamp"]["bands_max"] < 4.0:
        raise RuntimeError("alt_clamp does not reach the envelope clamp: the FFT min-phase path is not exercised")

    syn = nano_dsp._Synth(w, SEED)
    blob.add("matrix.him", nano_dsp._band_interp_matrix(w.harm_bands), "float32")
    blob.add("matrix.mpm", nano_dsp._minphase_matrix(w.harm_bands), "float32")
    blob.add("matrix.nim", syn.nim)
    wc = syn.white(0, 40)  # complex128 from the complex64 cache
    blob.add("white.cached_0_40.re", wc.real.astype(np.float32))
    blob.add("white.cached_0_40.im", wc.imag.astype(np.float32))
    wu = syn.white(4094, 4099)  # straddles the cache end: last 2 frames cached, 3 drawn in float64
    blob.add("white.4094_4099.re", wu.real)
    blob.add("white.4094_4099.im", wu.imag)
    keys = np.array([0, 1, 7, 0x9E3779B97F4A7C15, 0xFFFFFFFFFFFFFFFF, 0x123456789ABCDEF0, 1 << 63, 4096 << 20],
                    dtype=np.uint64)
    blob.add("splitmix64.in", keys)
    blob.add("splitmix64.out", nano_dsp._splitmix64(keys))

    OUT.mkdir(parents=True, exist_ok=True)
    data = b"".join(blob.parts)
    (OUT / "golden.bin").write_bytes(data)
    npz = (VOICE / "dsp_decoder.npz").read_bytes()
    meta = {"generator": "tools/dump_nano_dsp_golden.py", "python_module": "pypkg/sanotts/nano_dsp.py",
            "python_module_sha256": hashlib.sha256((ROOT / "pypkg/sanotts/nano_dsp.py").read_bytes()).hexdigest(),
            "numpy": np.__version__, "weights": "web/voices/german-nano/dsp_decoder.npz",
            "weights_sha256": hashlib.sha256(npz).hexdigest(), "seed": SEED, "sentence_real215": SENTENCE,
            "stream_schedule": list(SCHEDULE), "golden_bin_sha256": hashlib.sha256(data).hexdigest(),
            "weights_info": {"minphase": w.minphase, "mp_noclamp": w.mp_noclamp, "noise_fft": w.noise_fft,
                             "harm_bands": w.harm_bands, "noise_bands": w.noise_bands,
                             "left_halo": w.left_halo, "lookahead": w.lookahead},
            "cases": cases, "alt_cases": alt, "arrays": blob.index}
    (OUT / "index.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}/golden.bin ({len(data)} bytes), {len(blob.index)} arrays")
    for k, v in cases.items():
        print(k, v)


if __name__ == "__main__":
    main()
