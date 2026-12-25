# Catalan nano voice (`ca-nano`)

A 110,143-parameter Catalan voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `ca`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `a242ebaee3955bc2bf5db9efc46f449f2c56829b2909aea9e56c5d05f17f62c8` |
| `front_q8.bin` | 99,216 | `55a2599364edbc79ff2c3a2f611b17c7d341831bc53a903944ce530e24759183` |
| `meta.json` | 792 | `b387737dd5b21f827f06e19089052645abe59e1570f04becfe66e625d737fd9e` |
| `nano_q8_meta.h` | 6,374 | `d0e9806c2fb67adce593bbe705390d1d8025e37351b9771ad690558924a37cf1` |
| `piper-phoneme-config.json` | 6,173 | `b3c310d1a0dacf092ffdf3f2fd7b797ce18d33ebe70e34cf9033a91c9053741d` |

## License & Attribution

Source dataset (UPC FestCat Ona): CC-BY-SA-3.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice ca-nano`).
