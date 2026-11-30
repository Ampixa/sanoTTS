# nano front golden fixtures (German nano, text -> audio)

- Made with `python3 tools/dump_nano_front_golden.py <held-out ids jsonl>` (numpy 2.5.3) from the 382 German held-out
  sentences with their piper-tts 1.8.0 ids (input sha256
  `e9dd2e2dd7bfdc63220255e9ed042e1ef6e110ee961bd865c57c24891025971b`). Weights come from `web/voices/german-nano/`.
  `index.json` records the sha256 of the weights, header, `nano.py` and `nano_dsp.py`.
- Purpose: reference data for `tools/verify_nano_front_node.mjs` and `npmpkg/test/piper_nano.test.mjs`. They
  check that the JS runtime matches the Python package.

| file | role | bytes | sha256 |
|---|---|---|---|
| `rows.json` | every manifest row: id, text, nano ids (Piper ids with pad 0 removed; multi-sentence rows concatenated, as the manifest stores them) and the Python `duration_forward` output over those ids | 379936 | `a68ea59c3f0e442acfa2260d92df064b3f528823489f75146705c407211334ce` |
| `golden.bin` | float32 arrays for 3 single-sentence rows: whole-utterance mel [100, T] and the engine-path audio (stream_local, seed 2236265385529901705, chunks 4/128, clipped) | 1647344 | `7bd14084c9b1cb2c7e9193093824c39791fe0aa3eaf5758d02991e5562b1bc5a` |
| `index.json` | array index plus per-case metadata (frames, first piece, piece count, Python stream-vs-render gap, rms) | 2371 | `d4b07b41b3d7482503fd948aced45804f6bb8a73a340d45fd80a7cb2ea8b57e4` |

- Value: both checks pass against these files: ids 382/382, durations 382/382, mel 7.6e-6, audio 8.5e-5.
- Licence and usage: the texts are Wikipedia sentences (wikimedia/wikipedia 20231101.de, CC BY-SA 4.0). The audio and
  mel are output of the German nano voice (see `web/voices/german-nano/README.md`).
