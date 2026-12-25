# Sinhala nano voice (`si-nano`)

A 110,143-parameter Sinhala voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `si`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `4cdeec6a80d209ddf0badd94bb3f1dba30c676ff32150f46dfde7b02d6a7eba1` |
| `front_q8.bin` | 99,216 | `59d676f23fd5afda05576af6f06823028fb5755936b15aac90afab7ffac00506` |
| `meta.json` | 792 | `09c9542451e4b22e6c27d215c4f623915f0ca607ba50c70d89e08752805ae8f6` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,396 | `6f058dca09261ad6619b2724c322c5a5f3aa8f9182e8f7ce0e436baabbfdc33c` |

## License & Attribution

Source dataset (OpenSLR 30 / Google): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice si-nano`).
