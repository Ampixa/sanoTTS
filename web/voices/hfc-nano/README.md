# English (HFC) nano voice (`hfc-nano`)

A 110,143-parameter English (HFC) voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `en-us`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `0a381ef4e994129b1b6fa0ed931975baef8233099254bcda95d2a6921a47331d` |
| `front_q8.bin` | 99,216 | `d38dba8a54e9b8d28c7eaeeded594dab41862beb1e0355d1c50c3f915539e247` |
| `meta.json` | 791 | `17e20c047a8856852916b3f9c1685ec79713f452aacd38722d22f102a9ec6c72` |
| `nano_q8_meta.h` | 6,374 | `c5e6e753acafd59c1524deed77938ad44edad7e51766a0c176af81908cccf07b` |
| `piper-phoneme-config.json` | 3,908 | `4cb667204839513e03949dbd25e64192cf02573d0f585eb4fee5aa9bbac91a70` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/hfc-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
