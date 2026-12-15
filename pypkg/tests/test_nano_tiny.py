"""The tiny voice runtime (sanotts.nano_tiny) against the reference model's golden vectors.

Fixtures: mcu/test/fixtures/en_hfc_26k/<row>.npz (ids, logd, dur, ctl from the float32 reference run of the
float16-rounded weights) and the package mcu/models/en-hfc-26k/. The same fixtures gate the C99 and JS runtimes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sanotts import nano_dsp, nano_tiny, voicepack

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "mcu" / "models" / "en-hfc-26k"
FIX = ROOT / "mcu" / "test" / "fixtures" / "en_hfc_26k"

pytestmark = pytest.mark.skipif(not (PKG / "meta.json").is_file() or not (FIX / "index.json").is_file(),
                                reason="tiny voice fixtures are not in this checkout")


@pytest.fixture(scope="module")
def w():
    pack = voicepack.load_voice(voice_dir=PKG)
    assert isinstance(pack, voicepack.TinyVoicePack)
    return nano_tiny.parse_blob(pack.model)


def rows():
    return [r["name"] for r in json.load(open(FIX / "index.json"))["rows"]]


def test_counts(w):
    meta = json.load(open(PKG / "meta.json"))
    assert w.n_weights == meta["params"] == 26435
    assert nano_tiny.stored_numbers(w) == meta["stored_numbers"] == 26515


@pytest.mark.parametrize("name", rows())
def test_matches_reference(w, name):
    z = np.load(FIX / f"{name}.npz")
    x, dur = nano_tiny.durations(w, z["ids"])
    assert np.array_equal(dur, z["dur"]), "durations differ from the reference"
    ctl = nano_tiny.controls(w, x, dur)
    assert ctl.shape == z["ctl"].shape
    err = np.abs(ctl - z["ctl"]).max()
    assert err < 1e-3, f"controls differ by {err}"  # float32 reference vs float64 here


@pytest.mark.parametrize("name", rows()[:3])
def test_stream_equals_whole(w, name):
    z = np.load(FIX / f"{name}.npz")
    whole = nano_tiny.synthesize_ids(w, z["ids"])
    assert whole.size == (int(z["dur"].sum()) - 1) * 256
    for first, chunk in ((1, 1), (4, 128), (3, 7)):
        parts = list(nano_tiny.stream_ids(w, z["ids"], first_chunk_frames=first, chunk_frames=chunk))
        assert all(p.size for p in parts)
        got = np.concatenate(parts)
        assert got.size == whole.size
        assert np.abs(got - whole).max() < 1e-5


def test_render_controls_matches_dsp_render_path(w):
    """render_controls() is the second half of nano_dsp.render(): the refactor must not move a sample."""
    z = np.load(FIX / f"{rows()[0]}.npz")
    h = z["ctl"].astype(np.float64)
    a = nano_dsp.render_controls(w.synth, h)
    b = nano_tiny.render_controls(w.synth, h)
    assert np.array_equal(a, b) and np.all(np.isfinite(a)) and 0.01 < np.abs(a).max() <= 1.5


def test_rejects_bad_input(w):
    with pytest.raises(ValueError):
        nano_tiny.durations(w, [])
    with pytest.raises(ValueError):
        nano_tiny.durations(w, [1, 9999, 2])
    blob = (PKG / "tiny_f16.bin").read_bytes()
    with pytest.raises(nano_tiny.TinyFormatError):
        nano_tiny.parse_blob(blob[:-2])
    with pytest.raises(nano_tiny.TinyFormatError):
        nano_tiny.parse_blob(b"XXXX" + blob[4:])
