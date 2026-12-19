# Indonesian nano voice (`indonesian-nano`)

A 109,858-parameter Indonesian voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `id`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `b69077e9ef1758a89ba1f2783cc6bb46705bd1c792ee892204a8f0ff972d75de` |
| `front_q8.bin` | 98,080 | `f74665a44447f7e80ae00021962bd83a11c9bc93998b3cb30b74b915741a4a26` |
| `meta.json` | 795 | `5902e181076f97eeec440edf1974b49120982abdc09acb1c3dfdc0685d8f7256` |
| `nano_q8_meta.h` | 6,374 | `4daa6492e4bbb87cfbfdfdf5c43ca2541d5edea0d34edec4ce1c62f5671a035a` |
| `piper-phoneme-config.json` | 3,647 | `5e54b01d77c29d1d282e7d53b81229143bc8bfa66c8e67fff5eecfa8ab6b0bf0` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/indonesian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
