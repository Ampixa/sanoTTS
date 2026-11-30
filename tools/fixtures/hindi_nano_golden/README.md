# Hindi nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice hindi-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 382 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `hi.plain-heldout-00000`, `hi.plain-heldout-00100`, `hi.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/hindi-nano --out tools/fixtures/hindi_nano_golden --package-dir <sanotts source tree> --audio-ids hi.plain-heldout-00000,hi.plain-heldout-00100,hi.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/hindi-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 1,412,384 | `fc6904f9d3ac4ff5f7c07ef618d37ddfa534b6815b4e5531c14514051f84a1bd` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 441,613 | `059d744a79cca76bc0d4a72f37e13152197cd5700756d51f6fe744cd35f64aa5` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,249 | `e05d3d2b689df1ac3b24b0da53fb5dd93de67f9a93e4e5a9a102f3a7e6bf505b` |
| `known_id_mismatches.json` | rows whose JS ids are known to differ, with the reason; the verifier lists them instead of failing | 723 | `f9e54ab5789c687885da70ffe4225b7b733ab7270384727356cefffdf6fc6520` |
