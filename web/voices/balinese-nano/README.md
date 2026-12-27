# Balinese nano voice (`ban-nano`)

A 163,985-parameter Balinese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ban`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,040 | `c66f44a839839f6fd567965100328e143e15073f58e047e60824fbffbb800505` |
| `meta.json` | 857 | `c22cfedd3187ff125c60652d974166a724f0709b1432ce5697e8459754a6c363` |
| `nano_q8_meta.h` | 6,401 | `95c6071ca2df3de60c20bf0273e9a872913bba7689f5f6e9c5d30fbce1f2729e` |
| `vocab.json` | 675 | `0c21db9196a7c174c2be6ad8d2feda38145743bf86fb4b7c61f47ef1f1036ed0` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ban`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ban-nano`).
