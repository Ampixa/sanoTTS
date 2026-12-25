# Kazakh nano voice (`kk-nano`)

A 108,091-parameter Kazakh voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `kk`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `aefbb160ebac41bd186ad85e7ae901de37d059017275f1602cd9ca84fcab4d84` |
| `front_q8.bin` | 91,008 | `291a89a392d9dea953113b7bab7a69811fc73d9df847c0d2595b4a3093ce0706` |
| `meta.json` | 791 | `3ee4d8d64332079a6133250fef821856593c2f1d4cac4decd693a32a6cbcb2d1` |
| `nano_q8_meta.h` | 6,374 | `53206cfacdde8dd69ba1ae34acc3dfc8fbe49e8ca4d5266ee74c84307c428ed9` |
| `piper-phoneme-config.json` | 4,358 | `eb145ac8712b87beda9f0266e95b98cad76acce89d4626cd8b1408234e9842f0` |

## License & Attribution

Source dataset (ISSAI Kazakh TTS): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice kk-nano`).
