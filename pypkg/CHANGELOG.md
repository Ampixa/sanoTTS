# sanotts changelog

## 0.10.0 — 2026-12-25

- **Twenty new clean studio ~110k nano voices (`voices-v6`)**, taking flagship nano coverage from **30 → 50 languages** (`52` flagship ~110k nano voices, `84` total registered voices, `~181–189 KB` gzipped each, `24 kHz`, streaming int8 front end + float16 harmonic-plus-noise DSP decoder):
  - `af-nano` (`af-google-nano`, 110,143 params, CC-BY-SA-4.0, 3.33 UTMOS)
  - `hu-nano` (`hu-anna-nano`, 110,143 params, CC0, 3.29 UTMOS)
  - `lv-nano` (`lv-aivars-nano`, 109,630 params, CC0, 3.04 UTMOS)
  - `sq-nano` (`sq-edon-nano`, 110,143 params, CC0, 3.04 UTMOS)
  - `fi-nano` (`fi-harri-nano`, 110,143 params, CC0, 2.93 UTMOS)
  - `ml-nano` (`ml-arjun-nano`, 110,143 params, CC-BY-4.0, 2.79 UTMOS)
  - `th-nano` (`th-tsync2-nano`, 110,143 params, CC-BY-NC-SA-3.0, non-commercial, 2.77 UTMOS; install `pip install "sanotts[th]"`)
  - `da-nano` (`da-talesyntese-nano`, 109,459 params, CC0, 2.77 UTMOS)
  - `kn-nano` (`kn-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.72 UTMOS)
  - `gu-nano` (`gu-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.71 UTMOS)
  - `sl-nano` (`sl-artur-nano`, 109,630 params, CC-BY-4.0, 2.69 UTMOS)
  - `si-nano` (`si-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.67 UTMOS)
  - `eu-nano` (`eu-antton-nano`, 110,143 params, CC-BY-4.0, 2.65 UTMOS)
  - `bg-nano` (`bg-dimitar-nano`, 110,143 params, CC0, 2.57 UTMOS)
  - `ca-nano` (`ca-ona-nano`, 110,143 params, CC-BY-SA-3.0, 2.51 UTMOS)
  - `et-nano` (`et-news-nano`, 110,143 params, CC-BY, 2.50 UTMOS)
  - `kk-nano` (`kk-issai-nano`, 108,091 params, CC-BY-4.0, 2.45 UTMOS)
  - `sw-nano` (`sw-lanfrica-nano`, 110,143 params, CC-BY-4.0, 2.44 UTMOS)
  - `no-nano` (`no-talesyntese-nano`, 110,143 params, CC0, 2.28 UTMOS)
  - `sk-nano` (`sk-lili-nano`, 110,143 params, CC0, 1.99 UTMOS)
- **Optional `th` extra**: added `pip install "sanotts[th]"` (`piper-tts>=1.8` + `tltk`) for `th-nano`.
- **Browser / `sanotts-web 0.7.0`**: added lazy eSpeak dictionary alias mapping (`nb → no`, `ltg → lv`, `hyw → hy`) in `web/nano_piper_voice.js` and 19 new on-demand eSpeak dicts in `web/g2p-lazy/espeak/` so all 19 new eSpeak studio voices (`afrikaans-nano`, `hungarian-nano`, `latvian-nano`, `albanian-nano`, `finnish-nano`, `malayalam-nano`, `danish-nano`, `kannada-nano`, `gujarati-nano`, `slovenian-nano`, `sinhala-nano`, `basque-nano`, `bulgarian-nano`, `catalan-nano`, `estonian-nano`, `kazakh-nano`, `swahili-nano`, `norwegian-nano`, `slovak-nano`) run live in the browser (**47 languages / 49 Piper ~110k nano voices** + `heart-nano` 104k + `en-hfc-26k`, 100k-class only).

## 0.9.0 — 2026-12-25

- **Thirteen new clean studio ~110k nano voices (`voices-v5`)**, taking flagship nano coverage from **17 → 30 languages** (`32` nano voices, `64` total registered voices, `~181–189 KB` gzipped each, `24 kHz`, streaming int8 front end + float16 harmonic-plus-noise DSP decoder):
  - `nl-nano` (`nl-pim-nano`, 110,143 params, CC0, 3.09 UTMOS)
  - `ta-nano` (`ta-google-nano`, 110,143 params, CC-BY-SA-4.0, 3.23 UTMOS)
  - `bn-nano` (`bn-google-nano`, 110,143 params, CC-BY-SA-4.0, 3.22 UTMOS)
  - `te-nano` (`te-padmavathi-nano`, 109,630 params, CC-BY-4.0, 3.03 UTMOS)
  - `uk-nano` (`uk-mykyta-nano`, 109,459 params, Apache-2.0, 2.91 UTMOS)
  - `ja-nano` (`ja-kokoro-nano`, 110,143 params, CC0, 2.91 UTMOS; install `pip install "sanotts[ja]"`)
  - `el-nano` (`el-rapunzelina-nano`, 110,143 params, CC0, 2.82 UTMOS)
  - `mr-nano` (`mr-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.79 UTMOS)
  - `he-nano` (`he-saspeech-nano`, 110,143 params, non-commercial OpenSLR 134 SASpeech, 2.76 UTMOS)
  - `ko-nano` (`ko-kss-nano`, 110,143 params, non-commercial CC-BY-NC-SA-4.0 KSS, 2.73 UTMOS)
  - `sv-nano` (`sv-nst-nano`, 108,091 params, CC0, 2.63 UTMOS)
  - `ur-nano` (`ur-aegis-nano`, 110,143 params, MIT, 2.46 UTMOS)
  - `fa-nano` (`fa-amir-nano`, 110,143 params, CC0, 2.23 UTMOS)
- **`PiperFront` expanded**: added support for Piper 1.8 `hebrew`, `japanese`, and `thai` phonemizers alongside `espeak` and `pinyin`.
- **Browser / `sanotts-web 0.6.0`**: added lazy on-demand eSpeak dictionary mounting (`web/g2p-lazy/espeak/<lang>_dict`) so all 11 new eSpeak studio voices (`dutch-nano`, `tamil-nano`, `bengali-nano`, `telugu-nano`, `ukrainian-nano`, `greek-nano`, `marathi-nano`, `korean-nano`, `swedish-nano`, `urdu-nano`, `persian-nano`) run live in the browser (`28` languages / `30` nano voices) with zero WASM bloat and bit-exact Python parity.

## 0.8.0 (2026-12-23)

### Voices

- **Seven new flagship ~110k nano voices (`voices-v4`)**, completing flagship 105k–110k nano coverage across all **17 languages (19 nano voices)**:
  - `pt-nano` (`pt-cadu-nano`, 110,143 params, CC0, 6.69% plain / 7.33% symbols WER, 3.27 UTMOS)
  - `cs-nano` (`cs-jirka-nano`, 110,143 params, CC0, 18.74% plain / 17.58% symbols WER, 2.81 UTMOS)
  - `ro-nano` (`ro-mihai-nano`, 110,143 params, CC0, 18.82% plain / 19.79% symbols WER, 3.03 UTMOS)
  - `tr-nano` (`tr-dfki-nano`, 110,143 params, CC-BY-NC-SA-4.0, 10.91% plain / 17.32% symbols WER, 3.23 UTMOS)
  - `pl-nano` (`pl-gosia-nano`, 110,143 params, CC0, 12.06% plain / 13.17% symbols WER, 2.85 UTMOS)
  - `ar-nano` (`ar-kareem-nano`, 109,744 params, 10.13% plain / 21.21% symbols WER, 2.55 UTMOS, with automatic tashkeel diacritization)
  - `zh-nano` (`zh-xiaoya-nano`, 104,842 params, non-commercial BZNSYP, 3.20% plain / 8.94% symbols WER, 2.81 UTMOS)
- **`zh-nano` works out of the box with pure `pip install sanotts`**: `PiperFront` automatically uses the bundled 358 KB MIT `sanotts.zh_g2p` pinyin lexicon when Piper's 152 MB `g2pW` model is not installed.
- **Browser & `sanotts-web 0.5.0`**: `nano_piper_voice.js` natively supports Arabic tashkeel diacritization (`tashkeel.mjs`) and Chinese pinyin (`zh_g2p.mjs`), bringing all 17 flagship languages to ~110k nano in the browser.

## 0.7.1 (2026-12-16)

### Voices

- **en-hfc-26k**, the hfc speaker in **26,435 parameters** (53,254 bytes, float16, 24 kHz, streaming), choose it
  with `voice="en-hfc-26k"` next to `hfc-nano` (110k) and `hfc` (classic). It drives the same harmonic-plus-noise
  synthesizer as the nano voices; the synthesizer adds 80 phase constants, so the file stores 26,515 numbers. On
  the 200 held-out plain English sentences through the package: WER 4.23 %, UTMOS 3.69 (`hfc-nano`: 3.89 %, 4.19).
  The same file runs in the browser and Node (`sanotts-web` 0.4.1) and in the portable C99 runtime (`mcu/`,
  Arduino library 0.2.0). Needs the piper extra: `pip install "sanotts[piper]"`.

### Runtime

- New voice runtime "tiny" (`sanotts.nano_tiny`): a package with meta.json `"runtime": "tiny"` and one blob
  (`tiny_f16.bin`, self-describing header, float16 weights). It streams: the controls of a sentence are computed
  first (a few milliseconds), then the synthesizer runs chunk by chunk.
- `nano_dsp.render_controls()` and `nano_dsp.ControlStream`: the harmonic-plus-noise synthesizer fed with controls
  directly. `nano_dsp.render()` is now `render_controls()` of the decoder's controls, sample for sample the same.
- For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## 0.7.0 (2026-12-13)

### Voices

- **heart** is now the 888,097-parameter voice: heart's own front end with a 75,218-parameter harmonic-plus-noise
  decoder in float16, 3.44 MB instead of 9.14 MB. It streams like heart-nano and downloads into `heart-dsp/` so a
  cached `heart/` from 0.5.x is not reused. On 200 held-out English sentences: WER 2.83 % plain / 6.23 % symbols
  (0.5.8 heart: 3.27 % / 6.48 %), UTMOS 4.05 / 4.09 (3.27 / 3.29).
- **heart-2p27m** keeps the 2,272,145-parameter heart of 0.5.x (`heart/`, neural decoder) unchanged.
- **Twelve new ~110k nano voices** (~215 KB each, 24 kHz, streaming, harmonic-plus-noise decoder):

  | Voice | Language | Params | WER plain | WER symbols | UTMOS plain |
  |---|---|---:|---:|---:|---:|
  | `amy-nano` | English (Amy) | 110,143 | 4.06 % | – | 4.04 |
  | `hfc-nano` | English (HFC) | 110,143 | 3.89 % | 4.03 % | 4.19 |
  | `kristin-nano` | English (Kristin) | 109,630 | 4.57 % | 5.14 % | 4.12 |
  | `de-nano` | German | 110,143 | 8.33 % | 11.41 % | – |
  | `fr-nano` | French | 110,143 | 7.13 % | 10.54 % | 2.74 |
  | `es-nano` | Spanish | 110,143 | 5.12 % | 8.44 % | 2.18 |
  | `it-nano` | Italian | 110,143 | 4.95 % | 6.69 % | 2.91 |
  | `vi-nano` | Vietnamese | 110,143 | 17.61 % | 13.77 % | 1.96 |
  | `ru-nano` | Russian | 109,288 | 10.35 % | 9.15 % | 2.96 |
  | `hi-nano` | Hindi | 109,630 | 10.73 % | 14.43 % | 3.27 |
  | `id-nano` | Indonesian | 109,858 | 8.27 % | 10.79 % | 2.18 |
  | `ne-nano` | Nepali | 110,143 | – | – | 2.10 |

  These twelve voices require the optional extra `pip install "sanotts[piper]"`.
- **Classic multilingual piperlite voices** are also unified in the registry (`ar`, `cs`, `cs-tiny`, `de`,
  `de-tiny`, `es`, `es-tiny`, `fr`, `it`, `it-tiny`, `pt`, `pt-tiny`, `ro`, `ro-tiny`, `ru`, `ru-tiny`, `tr`,
  `tr-tiny`, `zh`), alongside `amy`, `amy-1p1m`, `amy-1p8m`, `hfc`, `kristin`, `id`, `vi`, `heart-nano` (104k),
  and `heart-nano-s`.

### Runtime

- Unified `master` and `release-0.6.0` runtime lines into `0.7.0`: includes the harmonic-plus-noise DSP decoder
  (`sanotts.nano_dsp`), Piper 1.8 espeak front end (`sanotts.piper_front`), calibrated piperlite output adapters,
  espeak-free Chinese pinyin G2P (`sanotts.zh_g2p`), Mexican Spanish normalization (`sanotts.mexican_g2p`),
  parallel Hugging Face package downloads, 96k OOV model (`oov_small_en_us.npz`), clock-time/digit-group
  normalization, and English `"live"`/`"lived"` pronunciation fixes.
- Core `sanotts` remains pure-numpy and MIT; `piper` (`piper-tts>=1.8,<2`), `espeak` (`phonemizer-fork` +
  `espeakng-loader`), and `all` are optional extras.
- For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).
