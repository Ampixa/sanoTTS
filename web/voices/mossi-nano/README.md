# Mossi nano voice (`mos-nano`)

A 164,725-parameter Mossi front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-mos`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `884a7559a02d790168a3b51dab235229e8506c614e393f779e6e9a733f84efc1` |
| `meta.json` | 854 | `d5fcdd27bcedf0dbf8073f9d3e715395f025552b4223260aaf7e13db38a3bb8f` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 816 | `19a3a900fbfea005321d221826ead9b0a6294d88c83d95e0a47f6dffbc0a37b5` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-mos`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice mos-nano`).
