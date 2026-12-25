# Slovak nano voice (`sk-nano`)

A 110,143-parameter Slovak voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `sk`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `30917c5dd951194281766dfa67c05768b34703ece872a66f8da6a9de0eec4313` |
| `front_q8.bin` | 99,216 | `e44310bbb041f79c5251930b9c3262f9bf2aaabe9bef5d304fd7ea8e3f36ef18` |
| `meta.json` | 791 | `bbf287e16be7efa6125c4a95c823b979441603569834b1cb95e257f9cc79e167` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,151 | `3dd2ed090b681d8ddd9117c8413d9c8a5b56e6845b7bdcae8e2269447917e464` |

## License & Attribution

Source dataset (OHF-Voice Lili / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice sk-nano`).
