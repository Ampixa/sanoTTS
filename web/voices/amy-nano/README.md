# English (Amy) nano voice (`amy-nano`)

A 110,143-parameter English (Amy) voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `en-us`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `492830b0653f8f2667572cf4ed4dc71dd38d078c619b33138665be72d917459f` |
| `front_q8.bin` | 99,216 | `547089bac430d42b9f33e8799e4b6ea36b6c34749c1ef988231e6089c3c65f0b` |
| `meta.json` | 791 | `8c7200cba3c65a190c444d96935cb493ac1960b2afde8a5f19a90d6c83d55590` |
| `nano_q8_meta.h` | 6,374 | `c5e6e753acafd59c1524deed77938ad44edad7e51766a0c176af81908cccf07b` |
| `piper-phoneme-config.json` | 3,908 | `4cb667204839513e03949dbd25e64192cf02573d0f585eb4fee5aa9bbac91a70` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/amy-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
