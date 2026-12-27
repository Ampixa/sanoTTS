# Khmer nano voice (`km-nano`)

A 167,611-parameter Khmer front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-khm`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 193,536 | `345f2d3c55a62558328d303d25f921260bd8a327c12df6ae7ce059e973379400` |
| `meta.json` | 854 | `441c48ca4c81a5111295c25c7be40c4ca8e29f51a31c7a1aab61840687cc2615` |
| `nano_q8_meta.h` | 6,415 | `25a05a61c4aa717567454595832626cb5de73b285d4425ab63754c0efba2041a` |
| `vocab.json` | 1,450 | `0735c94d56ecb789a6882ac5d68ad7fe3f28568c3eb6194f9aa79b10c4988384` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-khm`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice km-nano`).
