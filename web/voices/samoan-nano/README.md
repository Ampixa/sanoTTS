# Samoan nano voice (`sm-nano`)

A 164,059-parameter Samoan front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-smo`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `02c09e11cecaeae7880c6495220246e50e078fe18b0aa123b5ce76582619928a` |
| `meta.json` | 855 | `760ac9a2e2ad8911c161a32eefd248280fc24b596702d29b1b44f9840cf56421` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 693 | `4fb857f40b0c6979322e6c6e5c3362967795ae42c6320245cdb6dda3af9c5a71` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-smo`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice sm-nano`).
