# Release notes: browser demo and sanotts-web 0.4.0 (nano voices)

Draft, 2026-11-30. Nothing here is published yet.

## Browser demo (ampixa.com/sanotts)

- Seven languages now default to a nano voice: German, French, Spanish, Italian, Vietnamese, Russian and Hindi.
  Each has 109k-110k parameters and is about 215 KB on the wire. It speaks at 24 kHz and runs in plain JavaScript:
  Piper 1.8 phoneme ids, an int8 front end and a harmonic-plus-noise decoder. No new WebAssembly is needed
  beyond the phonemizer.
- The voices they replace as default stay selectable as "classic" size chips. Their files and URLs are unchanged.
- Word error rate (Whisper, 200 held-out sentences per language, plain / with symbols), nano vs classic:

  | Language | nano | classic |
  |---|---|---|
  | German | 8.33 / 11.41 | 13.6 / 20.24 |
  | French | 7.13 / 10.54 | 11.23 / 13.43 |
  | Spanish | 5.12 / 8.44 | 5.41 / 9.1 |
  | Italian | 4.95 / 6.69 | 6.12 / 9.79 |
  | Vietnamese | 17.61 / 13.77 | 34.35 plain |
  | Russian | 10.35 / 9.15 | not scored |
  | Hindi | 10.73 / 14.43 | not scored |

- Audio starts streaming per sentence. In headless Chrome the first buffer is scheduled 0.14-0.21 s after the
  click, including the download from the same origin, and synthesis runs about 35x faster than real time.
- The page credits each voice's source data. French (SIWIS), Vietnamese (VAIS-1000) and Italian (serena) are CC BY
  4.0 and carry attribution. Hindi (pratham) is CC BY-NC-SA 4.0, for non-commercial use only. Russian (irina,
  RHVoice) has no licence stated by its source.

## sanotts-web 0.4.0 (npm)

- New voices: `french-nano`, `spanish-nano`, `italian-nano`, `vietnamese-nano`, `russian-nano` and `hindi-nano`,
  alongside `german-nano`. `synthesize()` and `synthesizeStream()` pick the runtime from each voice's `meta.json`.
  The first streamed piece is 768 samples.
- The package now ships the browser modules (`nano_piper_voice.js`, `nano_front.js`, `nano_dsp.js`,
  `piper_front.js`) beside `index.js` in `dist/`. Before, they were repo-relative re-exports that broke outside the
  repo. `npm run build` (also run on `npm pack` / `npm publish`) builds `dist/` and checks every copy and every
  relative import.
- `dist/` also ships `snt_g2p_piper18.{js,wasm,data}` for self-hosting. The package is 8.2 MB packed and 16.0 MB
  unpacked, of which 11.6 MB is that phonemizer's espeak data.
- Version 0.4.0, since 0.3.0 is already on npm.

## Phonemizer

- `snt_g2p_piper18` is rebuilt from espeak-ng `724808c`, the commit piper-tts 1.8.0 pins (the build was `212928b`
  before). Its ids match piper-tts 1.8.0 on every held-out row of all seven languages except four Hindi rows. In
  those rows, Devanagari digits after a hyphen (`मार्क-२`) lose some word spaces in the WebAssembly build only.
  This is a known issue and is not fixed.
