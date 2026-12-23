# Turkish nano voice (`turkish-nano`)

A 110,143-parameter Turkish voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `tr`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `b0d97d229bf61ba03e508f9a0eb65f9adc082839b518695c64c015ce96246d08` |
| `front_q8.bin` | 99,216 | `bdfff4b67c230a6b2095903e217ee86631a12ba3c13441f5189df5cfaae64825` |
| `meta.json` | 792 | `73344c64a1d08d0c60f9f112680d7d854c45f559493f71fe91bdf92f8d5256c0` |
| `nano_q8_meta.h` | 6,374 | `43157747d9b13f6735a9e2fc0e3165d9c2fd5cf12420858658f83572f90e51a0` |
| `piper-phoneme-config.json` | 6,240 | `78a1d043af1f005527a76cccdde27bd628264db66069f179631288cfc7c92094` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (marytts/dfki-ot-data): CC-BY-NC-SA-4.0 (non-commercial).

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/turkish-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
