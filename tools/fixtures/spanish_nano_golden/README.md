# Spanish nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice spanish-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 358 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `es.plain-heldout-00000`, `es.plain-heldout-00100`, `es.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/spanish-nano --out tools/fixtures/spanish_nano_golden --package-dir <sanotts source tree> --audio-ids es.plain-heldout-00000,es.plain-heldout-00100,es.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/spanish-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 1,611,744 | `b9d452e46b94b74ccbc290b41d758d17bf93e6da60aafa942fcb9d88edff37da` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 333,176 | `ac66b72eab5a8deb47acfc1d17894be43e81a836342f96c042f0b3087d343ea1` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,235 | `dc839211b172de9c3e1d9c447f5c36975d8d88492fdc79f4c2dd9d70a035461d` |
| `known_id_mismatches.json` | rows whose JS ids are known to differ, with the reason; the verifier lists them instead of failing | 233 | `7994dd398292523d1ead8512e5a0e3e84e6afbb5b105fdea1496aa2d49e23c92` |
