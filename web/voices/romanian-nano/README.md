# Romanian nano voice (`romanian-nano`)

A 110,143-parameter Romanian voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `ro`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `30f43154af48ae41bed4fa29d0179cf8613cdea5c13ed988fc8c61eb9a135a01` |
| `front_q8.bin` | 99,216 | `7fa6fb846859f1a7aa32cfaf5e8a04ef7351930f60f1ae869f867fa7939736a6` |
| `meta.json` | 793 | `2f3b6d5f21945b5b77965ad21ebffec427ca8960d1f64ec6ee28dc8292096fd4` |
| `nano_q8_meta.h` | 6,375 | `b33fe62164a3564c2060e48682f151065ed3bccfde83b61e1416bd8cddce0832` |
| `piper-phoneme-config.json` | 6,164 | `676076b40563fd494fca394265b0a90f9a984f2949b89ed3c83447917b3e8f3a` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (OHF-Voice/voice-datasets): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/romanian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
