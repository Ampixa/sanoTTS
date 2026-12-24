# Korean nano voice (`korean-nano`)

A 110,143-parameter Korean voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `ko`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `6e0835149c20f7e79badbeb373c35e0827b4e2187a473671f182fcb184e2b1e4` |
| `front_q8.bin` | 99,216 | `b481a99af4aecd01f2713e41813b4f5f06a742cfa50ccf37ba18d6e5baa2cf55` |
| `meta.json` | 791 | `1be39eb7cd141deeedd65f765d889700a82710345935e51562198728c81591c3` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,222 | `e48e17b31111ab49e1f2f22cd93954fb0cfdd22a5df338673ef776fd4d4d6508` |

## License & Attribution

Source dataset (KSS Korean Single Speaker): CC-BY-NC-SA-4.0 (non-commercial).

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/korean-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
