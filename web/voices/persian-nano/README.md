# Persian nano voice (`persian-nano`)

A 110,143-parameter Persian voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `fa`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `4a2e1943cf350be0416fabae7014eb88e8b2174f708f79d244a6c3a777c562a4` |
| `front_q8.bin` | 99,216 | `62e5f22e2a5bb91ba579f2405fcddb345ae1dde3676026abcf5ee0217829f632` |
| `meta.json` | 792 | `cfd75bfd653bd42e4f488e8a0d8278d8e80ddca15b7a7f39e5c6b7ab0650f59a` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,067 | `fd8f253ea8b1233416d13fecc224ac72aede19e6eaf10a8ec9002dae46969130` |

## License & Attribution

Source dataset (Datacula Persian / Amir): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/persian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
