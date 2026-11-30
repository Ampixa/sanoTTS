# Vietnamese nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice vietnamese-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 390 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `vi.plain-heldout-00000`, `vi.plain-heldout-00100`, `vi.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/vietnamese-nano --out tools/fixtures/vietnamese_nano_golden --package-dir <sanotts source tree> --audio-ids vi.plain-heldout-00000,vi.plain-heldout-00100,vi.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/vietnamese-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 1,778,352 | `921c7faa8dbf95c5dd25a8523ce52e196e21fa65e76386de3da6c19af731862c` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 437,382 | `ea86279be18e5615767f3e05b420231fa62642252b0eae1885150b507598cbee` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,251 | `ceb1be57c240512b74619c12d2acb97d1978bd7caa5c4e30da831e4a6b789b7b` |
