# Arabic (Jordan) nano voice (`arabic-nano`)

A 109,744-parameter Arabic (Jordan) voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: tashkeel diacritizer (`tashkeel/tashkeel.mjs`) + Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `67f6e5dfaeab0a756ffbb207eb0bde66e1af8b8ce28d3d8be39baf55b16fc839` |
| `front_q8.bin` | 97,632 | `b6fdbffff2f35f29428aed16c8283fc3eff4af7ec76a278c325c3b233e3f62d2` |
| `meta.json` | 791 | `b62d60775c39d4cc970254294cc9b507e555003f1b8883c1589ab665450d4ab6` |
| `nano_q8_meta.h` | 6,374 | `7b8176debba2cd4df1ba0894e3fcf170d23ba39a045db55925fd46cafa753c7d` |
| `piper-phoneme-config.json` | 5,024 | `ea6d9b9d9076dbdb6bf5c98c6a141ef154959d2359709b37855727964e7d6c4d` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset: arabicttstrain (see teacher model card). Uses tashkeel diacritization before espeak.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/arabic-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
