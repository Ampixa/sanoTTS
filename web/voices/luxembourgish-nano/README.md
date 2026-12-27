# Luxembourgish nano voice (`lb-nano`)

A 110,143-parameter Luxembourgish studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `lb`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `a5fb9e54bbf76c4d25e86a631dbc6cf6bb28c7ce0affd6380ef7ad080e3aaee6` |
| `front_q8.bin` | 99,216 | `b019464ac2fadaf8b4be4bed38412d98d904ecf20360913eb06b0ebdbf7e83e7` |
| `meta.json` | 798 | `ba7b1bac803fc67778a841b0c628cbb2e66faf3b2533c98f1dff178bc81a5a00` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,314 | `450afd2a8965cdb71896315fb70ddcfb20701cd73653f9b7fadb1764e38fa29e` |

## License & Attribution

Source dataset (MaryLux): CC-BY-NC-SA-4.0 (non-commercial).

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice lb-nano`).
