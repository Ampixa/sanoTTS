# Swahili nano voice (`sw-nano`)

A 110,143-parameter Swahili voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `sw`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `cd4da22a1c11f38743e47cf308933f8f46897eeab721a67a7536ef87fbf2a388` |
| `front_q8.bin` | 99,216 | `be5b6b027ffbbba781f4462d921aae617e319df48b88d1112b4fd94b5eb441bc` |
| `meta.json` | 792 | `8fd4f14813e13c088118162cd68ae45c2de8e1003cd335e7488ad4a8887c507c` |
| `nano_q8_meta.h` | 6,374 | `fe0ccbeff6b90e198c9a5a0f801752cabd348d4818367a016732273bf90e9801` |
| `piper-phoneme-config.json` | 6,135 | `ca83a8372a7ad5873de00ba3bc7c69110507355407a5faf3e192f5969fb174ad` |

## License & Attribution

Source dataset (Lanfrica Kiswahili TTS): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice sw-nano`).
