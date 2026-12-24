# Urdu nano voice (`urdu-nano`)

A 110,143-parameter Urdu voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `ur`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `ca641c5cb3b670dd801020aab629e3c44b02740a61813a147f340280c4c6f58a` |
| `front_q8.bin` | 99,216 | `9fc0131afba4d4977e2ca7d563e356cfdad97d95c39f621e879c99609587c715` |
| `meta.json` | 789 | `86e34d127f1901cddfa9d1229d37186669a2d50381d4cd59228f5cc97aa48250` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 5,236 | `a8385c217a7e276acf5234bf01dbd0adb007a57c32ffbcc57d2db7eac3979bb6` |

## License & Attribution

Source dataset (Aegis Urdu): MIT.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/urdu-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
