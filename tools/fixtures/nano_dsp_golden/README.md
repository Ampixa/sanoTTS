# nano_dsp golden fixtures

- Command: `python3 tools/dump_nano_dsp_golden.py`, run with numpy 2.5.3 from the repo root. Inputs:
  `pypkg/sanotts/nano_dsp.py` and `web/voices/german-nano/{dsp_decoder.npz,front_q8.bin,nano_q8_meta.h,piper-phoneme-config.json}`.
  `index.json` records the sha256 of the module and the weights.
- Purpose: reference outputs for `tools/verify_nano_dsp_node.mjs`, which checks `web/nano_dsp.js` against Python.
  Every array is described in `index.json` (dtype, Python dtype, shape, byte offset into `golden.bin`).

| file | role | bytes | sha256 |
|---|---|---|---|
| `golden.bin` | raw little-endian arrays: 4 cases (real215 German mel, rand30, rand64, edge2) with mel, controls, f0, amp, env, th, first 16 table rows, phase (small cases), harmonic part, noise part, audio, DspStream output (7/13/1/29) and push sizes; 2 alt cases (controls, audio, push sizes); matrices; white noise; splitmix64 vectors | 2828040 | `f72624403b4b17d34d063c3248ab61dfe5a1839c985073c9f09b20fe00ee4f9e` |
| `index.json` | array index plus case metadata | 12432 | `519995dbcefdabb0f4815fd5c410eb0d18e4c3b73bac5ac3851f6238d7156291` |
| `alt_clamp.npz` | random test weights (seed 11, dim 16), deflated float32; min phase with the envelope clamp active | 34873 | `b13db9e48e02f1ee37ca3f8953af13dcecb3152d50b6a772f39ac6f7245f8d46` |
| `alt_nominphase.npz` | random test weights (seed 12, dim 16), deflated float32; theta-only phases | 34895 | `a50c979974b7fa3ada9ce42325d290ed282afbc8b54a527e9de89e9184d3ea5f` |

- Value: the verifier passes against these files (2026-11-28; final audio max |diff| 1.3e-7, noise
  bit-identical). The numbers are in `web/README-nano-dsp.md`.
- Reproducible from the inputs above (the `real215` mel also needs `piper-tts` with its espeak data); the script
  output is deterministic.
- Licence: test data from the German nano voice (see `web/voices/german-nano/README.md`).
