# French nano voice (`french-nano`)

A 110,143-parameter French voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `fr`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `0179c3a33b96c95157189e11882cdc38d2f77effeed684efaa24cdd4b68320f1` |
| `front_q8.bin` | 99,216 | `22d2022df970b8ce031e3a8a163bd924db48b5bbc515bd48c5b1785a7a5b2a58` |
| `meta.json` | 791 | `c7b7591fceac2e461c134cc0974f7b7f8e6170e0e81483c3befbc3714ffcb122` |
| `nano_q8_meta.h` | 6,374 | `95b67d619e311b1528b732b5b3868331e13e64bf784cf5c2122e8eca8f1c0f98` |
| `piper-phoneme-config.json` | 3,899 | `94dd54f6eef5921c1905f27f896f2da95b9749e3a21c9f6504ff09a4ea8e7aec` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/french-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
