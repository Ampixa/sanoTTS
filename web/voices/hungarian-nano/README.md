# Hungarian nano voice (`hu-nano`)

A 110,143-parameter Hungarian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `hu`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `97b90cf5512913703c0bf56b6a279ffc1f5a7e9d62e9292ab3b9b623962edbe2` |
| `front_q8.bin` | 99,216 | `d22d7462916e570898c16c161df56fddb13b6d00da4b6de0ab86686e0f581894` |
| `meta.json` | 794 | `4d9a52871ac10c93a07e668f77cf51e333081a316675d54bd626ba3f1db9ff3a` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,106 | `29471452aad97f5d6143c2fe346bf205cb0e42acdb7b6595413695d792efe5e5` |

## License & Attribution

Source dataset (OHF-Voice Anna / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice hu-nano`).
