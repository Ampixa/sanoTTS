# Tajik nano voice (`tg-nano`)

A 165,169-parameter Tajik front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-tgk`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `482717a8d31230d06d5d768257755a682fa7800710223fb7ab586b0ab357982d` |
| `meta.json` | 854 | `84eefdce925c8c42c611969e98cffee218c66c66168e660f09fc1da540288caa` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 924 | `947056d94824240ece2cca177a4c191c64859dc4977170ab69d84e877ed58b56` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-tgk`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice tg-nano`).
