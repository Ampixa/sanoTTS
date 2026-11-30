# Italian nano parity fixture

Reference data for `node tools/verify_nano_voice_node.mjs --voice italian-nano` and `npm test` in `npmpkg/`. They check the JS voice against the Python `sanotts` package.

`rows.json` holds all 386 held-out sentences of the source voice's text set (plain and with symbols), with the ids that piper-tts 1.8.0 gives and the durations the Python front end gives for them. `golden.bin` holds the mel and audio for `it.plain-heldout-00000`, `it.plain-heldout-00100`, `it.plain-heldout-00199`. Made with `tools/dump_nano_voice_golden.py --manifest <held-out ids jsonl> --voice-dir web/voices/italian-nano --out tools/fixtures/italian_nano_golden --package-dir <sanotts source tree> --audio-ids it.plain-heldout-00000,it.plain-heldout-00100,it.plain-heldout-00199`; `index.json` records the hashes of the inputs, the weights and the Python sources it was made with.

The sentences are from Wikipedia (CC BY-SA 4.0). The audio is output of the voice in `web/voices/italian-nano`, whose licence is in its README.

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `golden.bin` | float32 mel and Python `stream_local` audio for the rows in `index.json` cases (git-ignored; regenerate as below) | 2,135,776 | `4f7933ddbf850fd5cb006849efce79130f2e1adfcfb93767fa63f825e776ac01` |
| `rows.json` | every held-out row: text, Python Piper 1.8 ids (pad 0 removed), Python durations, frames | 366,707 | `ec8047f12e555a6ad779753b24eae8baaca2090cb73c00a2906559eb8791bf3d` |
| `index.json` | array offsets and shapes, input/model/code hashes, per-case metrics | 2,252 | `45f18de6f386892fc57003ebcffea8f47ba131fc2c79ec7c58d3e18ccdc2543f` |
