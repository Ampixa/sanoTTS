# Hindi nano voice (`hindi-nano`)

A 109,630-parameter Hindi voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `hi`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `2d70dfedf30c798e124bed6a3b2fe47978f0a347ab4dae3c4b248c22585ebe7a` |
| `front_q8.bin` | 97,168 | `08872cb6cb38705269425557e6148baadaca947b4fcd3218e66c914e5d5ac5e1` |
| `meta.json` | 790 | `f3cb3662813dae53e200415e7f8f3ad3f9a1a125cbc7ca0495c81dbcf4bcefeb` |
| `nano_q8_meta.h` | 6,374 | `6b791e9d9e194573dce8af93b98bd031d814f0409bfb609d4783e671b4ca641a` |
| `piper-phoneme-config.json` | 3,552 | `038f71e733dac6c633ee272953b1bf648ae7df49695b96e37713bc949610df54` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/hindi-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
