# Icelandic nano voice (`is-nano`)

A 108,091-parameter Icelandic studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `is`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `38f1ee7329a00ae999d89c24aa7f410389405e7b316d884fce9a369164cbbdfa` |
| `front_q8.bin` | 91,008 | `f93840c45422b998b484ec5d91e3ee3117946c512ae18827a2aa425a71fd5f52` |
| `meta.json` | 794 | `5631b76204a997763b7e3a8d0564fc4f236454185df573650f6aa66dde8b2a35` |
| `nano_q8_meta.h` | 6,374 | `bb3676c111a527cca22890151289d2865b7087ef162d119525f47d05e7e7c473` |
| `piper-phoneme-config.json` | 4,162 | `3cae728572fbb397713d047f2299247bb76b62639d9dfdcd65b26c578b8aba45` |

## License & Attribution

Source dataset (Talrómur 1 / CLARIN-IS): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice is-nano`).
