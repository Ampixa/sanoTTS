# Kurdish nano voice (`ku-nano`)

A 109,858-parameter Kurdish studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `ku`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `d6590ba84683eb3ca9a04c3cc8ce0e00085b4c68b9145f4a22b5195cf8bbaa76` |
| `front_q8.bin` | 98,080 | `72f6870667b75af8975acbabfb183f77454e386bd1318d1931535e0e00dfc116` |
| `meta.json` | 792 | `86182361519dd0882eadc7ba8846abab577f07898f0e569b22f06e431e839a3a` |
| `nano_q8_meta.h` | 6,374 | `455b882f873204ffdf8faacb8f1f8a0d4d5c789cc1ea19cbdbbd4cf009febd2c` |
| `piper-phoneme-config.json` | 5,131 | `66d0da87aa8e572c7e6ee67647aa6af6008e85e38819679f17dc9b86e3affca8` |

## License & Attribution

Source dataset (Berfin/Renas / Piper): CC-BY-NC-4.0 (non-commercial).

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice ku-nano`).
