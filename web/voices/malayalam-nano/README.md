# Malayalam nano voice (`ml-nano`)

A 110,143-parameter Malayalam voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `ml`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `cb778cabb62749278b4d92b0ccc2136c5ae3e1137db4749270a3522c07d0306c` |
| `front_q8.bin` | 99,216 | `9817c19cab8dfd629f135a556c74d86b688ed49040be7a979988a3fa557c7300` |
| `meta.json` | 794 | `f298c54c7780e6f51bb34a497bd05a2d9f18d5ea817a48f4b1a24458286a8887` |
| `nano_q8_meta.h` | 6,374 | `a28a5e9ec7d7394f83eaee5b00fff6bcb061b293f635ee4213e5d17b5837b203` |
| `piper-phoneme-config.json` | 6,243 | `c75f0ad795462f6ac30a4461b46e0dce355794a329b19735ea57f270ef556a4b` |

## License & Attribution

Source dataset (Indic-TTS Malayalam / IIT Madras): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice ml-nano`).
