# Latvian nano voice (`lv-nano`)

A 109,630-parameter Latvian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `lv`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `d1916d24a20482ebf83c857c65f2d87cb7b1897a4e7cf99f8b04e37480e3bea2` |
| `front_q8.bin` | 97,168 | `08d691e291a6554cf8dee581a4e871fe1aabf6a5764dcb368173ce03db4dc57b` |
| `meta.json` | 792 | `0a7dfe3a85d924462b0590924c511cdd7b735a18c22bca6c67bc4418862608fa` |
| `nano_q8_meta.h` | 6,374 | `72fb04fda4b4e7188a5aa5489af8667de431e404feb76aa89325aa8404a22674` |
| `piper-phoneme-config.json` | 7,242 | `08ae2c297be8aa04f15f3f97b7ffeae0146b30b0bd8f7baebcdc46bc2c2f33dc` |

## License & Attribution

Source dataset (Aivars / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice lv-nano`).
