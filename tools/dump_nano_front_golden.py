#!/usr/bin/env python3
"""Golden dump of the German nano voice's Python path (ids -> durations -> mel -> DSP audio) for web/nano_front.js.

Input: a Piper 1.8 render18-held manifest (JSONL with `phoneme_ids` that still include Piper's pad id 0; the nano
voice reads the same ids with pads removed, as sanotts.piper_front produces them). Output:
tools/fixtures/nano_front_golden/{rows.json,golden.bin,index.json}:

  rows.json   every manifest row: id, text, nano ids (pads removed) and the Python durations
  golden.bin  for three rows (shortest, median, longest under 5 s): the whole-utterance mel [100, T] (float32)
              and the engine-path audio (nano_dsp.stream_local, prefix None, seed DEFAULT_NANO_SEED, chunks 4/128,
              clipped to [-1, 1], exactly what Engine.synthesize_ids_stream yields). Python's own stream-vs-render
              gap is recorded per case in index.json (render() output is not stored, to keep the fixture small).

Run:  python3 tools/dump_nano_front_golden.py MANIFEST.jsonl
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
from sanotts.engine import DEFAULT_NANO_SEED, NANO_FIRST_CHUNK_FRAMES  # noqa: E402

VOICE = ROOT / "web/voices/german-nano"
OUT = ROOT / "tools/fixtures/nano_front_golden"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: dump_nano_front_golden.py MANIFEST.jsonl")
    manifest = Path(sys.argv[1])
    rows_in = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = nano.parse_meta_header(VOICE / "nano_q8_meta.h")
    if not nano.is_local(meta):
        raise RuntimeError("the German nano header is expected to be a local-feature voice")
    fw = nano.NanoWeights((VOICE / "front_q8.bin").read_bytes(), None, meta)
    dw = nano_dsp.DspWeights.load_npz(VOICE / "dsp_decoder.npz")
    rows = []
    for r in rows_in:
        ids = [int(i) for i in r["phoneme_ids"] if int(i) != 0]
        d = nano.duration_forward(fw, np.asarray(ids, dtype=np.int64)).astype(np.int64)
        rows.append({"id": r["id"], "text": r["text"], "ids": ids, "durations": d.tolist(), "frames": int(d.sum())})

    by_len = sorted(rows, key=lambda r: r["frames"])
    picks = [by_len[0], by_len[len(by_len) // 2], [r for r in by_len if r["frames"] <= 470][-1]]
    parts, index, offset = [], {}, 0

    def add(name, arr):
        nonlocal offset
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        index[name] = {"dtype": "float32", "shape": list(arr.shape), "offset": offset, "bytes": len(data)}
        parts.append(data)
        offset += len(data)

    cases = {}
    for r in picks:
        ids = np.asarray(r["ids"], dtype=np.int64)
        d = np.asarray(r["durations"], dtype=np.int64)
        plan = nano.acoustic_plan(fw, ids, d)
        mel = nano.acoustic_frames(fw, plan, 0, plan.frames).astype(np.float32)
        pieces = [np.clip(p, -1.0, 1.0).astype(np.float32) for p in
                  nano_dsp.stream_local(fw, dw, None, lambda: list(ids), seed=DEFAULT_NANO_SEED, length_scale=1.0,
                                        first_chunk_frames=NANO_FIRST_CHUNK_FRAMES, chunk_frames=128)]
        stream = np.concatenate(pieces)
        whole = np.clip(nano_dsp.render(dw, mel, seed=DEFAULT_NANO_SEED), -1.0, 1.0).astype(np.float32)
        add(f"{r['id']}.mel", mel)
        add(f"{r['id']}.stream", stream)
        cases[r["id"]] = {"frames": int(plan.frames), "samples": int(stream.size), "first_piece": int(pieces[0].size),
                          "pieces": len(pieces), "python_stream_vs_whole_max_abs": float(np.abs(stream - whole).max()),
                          "rms": float(np.sqrt(np.mean(stream.astype(np.float64) ** 2))),
                          "peak": float(np.abs(stream).max())}

    OUT.mkdir(parents=True, exist_ok=True)
    data = b"".join(parts)
    (OUT / "golden.bin").write_bytes(data)
    (OUT / "rows.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    info = {"generator": "tools/dump_nano_front_golden.py", "manifest": manifest.name,
            "manifest_sha256": sha(manifest), "numpy": np.__version__, "seed": str(DEFAULT_NANO_SEED),
            "first_chunk_frames": NANO_FIRST_CHUNK_FRAMES, "chunk_frames": 128,
            "front_sha256": sha(VOICE / "front_q8.bin"), "header_sha256": sha(VOICE / "nano_q8_meta.h"),
            "dsp_sha256": sha(VOICE / "dsp_decoder.npz"), "nano_py_sha256": sha(ROOT / "pypkg/sanotts/nano.py"),
            "nano_dsp_py_sha256": sha(ROOT / "pypkg/sanotts/nano_dsp.py"),
            "golden_bin_sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows), "cases": cases, "arrays": index}
    (OUT / "index.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows, golden.bin {len(data)} bytes")
    for k, v in cases.items():
        print(k, v)


if __name__ == "__main__":
    main()
