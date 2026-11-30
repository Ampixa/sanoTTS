# Russian nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice russian-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 363 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `ru.plain-heldout-00000`, `ru.plain-heldout-00100`, `ru.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/russian-nano --out tools/fixtures/russian_nano_golden --package-dir <sanotts source tree> --audio-ids ru.plain-heldout-00000,ru.plain-heldout-00100,ru.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/russian-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 1,812,528 | `52cbf0470a89a7761aa55889762957018964aa63c2f792531ca60488a1f472ef` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 394,217 | `ac13c2c21cedd6cbefe87e9c442caa768f8129cfbf77e021b7750564a6c4b136` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,252 | `dd6050e4b99aa4f0e28cd2bf26bd898774e65ea4819c41d237197e81114feb50` |
