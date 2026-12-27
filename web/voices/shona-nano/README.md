# Shona nano voice (`sn-nano`)

A 164,577-parameter Shona front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-sna`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `b961165973bb64b0cce17f5cf2d01371d1590ecb97ae017c7f080b670b962adc` |
| `meta.json` | 854 | `bebb05038a36cfd532093d606257e1790ff333d14b8f8a9635be1222c5cd5814` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 780 | `717e8246e22e1cdb57b0d63f4ad329a44827f78f125e0d481f4ecdeafedbcc80` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-sna`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice sn-nano`).
