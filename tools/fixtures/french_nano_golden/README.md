# French nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice french-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 392 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `fr.plain-heldout-00000`, `fr.plain-heldout-00100`, `fr.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/french-nano --out tools/fixtures/french_nano_golden --package-dir <sanotts source tree> --audio-ids fr.plain-heldout-00000,fr.plain-heldout-00100,fr.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/french-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 1,821,072 | `378135a49b22334f7aad82f96f445a785e7babb243cdecb6fad9b1eef1fcb6d3` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 320,369 | `77c2b74bae8ea7f12e6775943b5c3ea42d9603a365563a7a050da8243c29298f` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,251 | `d95425860a11aa6e85aea336b8b0b277d5c93f4c46ac6ad65d6123fd2fb5f7df` |
