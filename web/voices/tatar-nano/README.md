# Tatar nano voice (`tt-nano`)

A 110,143-parameter Tatar studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `tt`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `2985cd1ba77b662201a35db25499d95082d1194426d7f12ac97ec5c8d6cec883` |
| `front_q8.bin` | 99,216 | `3914d6ac12eaaabcc8bf6672ca03cd26852105d8282624af2ec761835a7ea4f1` |
| `meta.json` | 790 | `86a999fc3dd28cc162e560f38b0ede969d01e82f76c4e5cc4059bb785a92fb18` |
| `nano_q8_meta.h` | 6,374 | `1d35aaa94f62f52fffb8baa9117c3ca74e078c3a8960c40febfbd65dc4d9ddfd` |
| `piper-phoneme-config.json` | 6,191 | `2ba3aa4aacdaa380e1509c2fce672e0ca9c0f1dc9d7a6f34b402dd22b861d9f6` |

## License & Attribution

Source dataset (ISSAI TatarTTS): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice tt-nano`).
