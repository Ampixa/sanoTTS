# Chinese (Mandarin) nano voice (`chinese-nano`)

A 104,842-parameter Chinese (Mandarin) voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: pinyin lexicon (`g2p-lazy/zh/zh_g2p.mjs`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `94fb974b4fa8881603b70a0c870cdb7f49ac14c57a60845afc5e2bdec146326e` |
| `front_q8.bin` | 78,016 | `12aaf2d2ae4dafd7e88e3fd51e00334e86cdf92627d7e323c7dfbdd9b0a3d1f8` |
| `meta.json` | 791 | `18e49d03437773ce13302f2f3f79be558f16d949b41bf067fd1ee3606dc0835e` |
| `nano_q8_meta.h` | 6,369 | `17ccd8ff3f10a06c4175664c0f8732ad4c8cb584546a2e12f0a18af398043654` |
| `piper-phoneme-config.json` | 2,927 | `e1ec027b7065959643c1463705398d413ed4fdaa626d7d8ef1d12ab87e9a0320` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (BZNSYP / Data-Baker): non-commercial use only. Uses pinyin phoneme IDs.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/chinese-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
