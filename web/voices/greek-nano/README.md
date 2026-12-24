# Greek nano voice (`greek-nano`)

A 110,143-parameter Greek voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `el`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `44b00cc3f81f553794576f2e900902a36eabc285f2df213f3c626cfe5ab47dfa` |
| `front_q8.bin` | 99,216 | `6bebeaef6560220c05aae901355e65232ca9a39b539ae6ecb9ec7d52184b74c3` |
| `meta.json` | 790 | `5f156389ecfeced74328cda182ef2ff0d50c39824a4b00ad48de9abf6ba4afa2` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,119 | `b612d17c62dd01b48ccfa9b0b11ab147ec50eb3802dd4f76e6a6838900b018c1` |

## License & Attribution

Source dataset (Greek Rapunzelina / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/greek-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
