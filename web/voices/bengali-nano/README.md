# Bengali nano voice (`bengali-nano`)

A 110,143-parameter Bengali voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `bn`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `8d378eb2a7fb270d8fba997f393ce5001bbd2852ca33fefdc365a04464c22c2f` |
| `front_q8.bin` | 99,216 | `47ac1d822c6765b9bb8c2eeca247835045c9bea2bc790f7f180fc7bab6b93247` |
| `meta.json` | 792 | `07906ba510db32abc19813688deeadaf62b8399375bc6bcc9fcce044dd5ecbf8` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,556 | `d33f871f293f8351498884ee61b23eba39daf92e760e997d7532d819258788fb` |

## License & Attribution

Source dataset (OpenSLR 37 / Google Indic): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/bengali-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
