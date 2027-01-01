# sanotts changelog

## 0.12.0 — 2026-12-30

- **Crossed 401 unique ISO-639-3 languages (72 clean studio + 329 zero-eSpeak MMS long-tail across 343 script/dialect varieties; 449 total registered voices, `voices-v8`):**
  - **Completed ALL 22 official Eighth Schedule Indian languages in clean studio quality (`ai4bharat/Rasa`, CC-BY-4.0, 48 kHz studio speech, zero `espeak-ng`, `102,562` params / `~169 KB`):**
    - `mni-nano` (`mni-rasa-nano`, Manipuri / Meitei, CC-BY-4.0, 2.31 UTMOS)
    - `brx-nano` (`brx-rasa-nano`, Bodo, CC-BY-4.0, 2.98 UTMOS)
    - `sat-nano` (`sat-rasa-nano`, Santali, CC-BY-4.0, 2.39 UTMOS)
  - **+288 new zero-eSpeak MMS long-tail voices (`CC-BY-NC-4.0`, non-commercial)** sharing the single `761 KB` `universal-mms-s128` DSP vocoder (`~180 KB` per language frontend; `287` zero-WASM browser-ready → **`380` unique languages live client-side in browser & Playground**, `1` Python `uroman` voice: `guk-nano`).

## 0.11.0 — 2026-12-27

- **Nineteen new clean studio ~102k–110k nano voices (`voices-v7`)**, taking flagship studio coverage from **50 → 69 languages** (`71` flagship ~102k–110k nano voices, `103` total registered voices, `24 kHz`, streaming int8 front end + float16 harmonic-plus-noise DSP decoder):
  - `lt-nano` (`lt-reginute-nano`, 110,200 params, CC-BY-4.0, 2.89 UTMOS vs 3.64 teacher; teacher voice: Reginutė `lt_LT-reginute1-medium` by [RobertasTa](https://huggingface.co/RobertasTa/lt_LT-reginute1-medium))
  - `xh-nano` (`xh-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.78 UTMOS vs 3.34 teacher)
  - `hy-nano` (`hy-gor-nano`, 109,630 params, GPL-2.0, 2.74 UTMOS vs 3.24 teacher)
  - `tt-nano` (`tt-issai-nano`, 110,143 params, CC-BY-4.0, 2.72 UTMOS vs 3.73 teacher)
  - `is-nano` (`is-bui-nano`, 108,091 params, CC-BY-4.0, 2.70 UTMOS vs 3.45 teacher)
  - `tn-nano` (`tn-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.45 UTMOS vs 2.98 teacher)
  - `st-nano` (`st-google-nano`, 110,143 params, CC-BY-SA-4.0, 2.43 UTMOS vs 3.14 teacher)
  - `lb-nano` (`lb-marylux-nano`, 110,143 params, CC-BY-NC-SA-4.0, non-commercial, 2.41 UTMOS vs 3.32 teacher)
  - `ku-nano` (`ku-berfin-nano`, 109,858 params, CC-BY-NC-4.0, non-commercial, 2.19 UTMOS vs 2.58 teacher)
  - `cy-nano` (`cy-gwryw-nano`, 109,630 params, CC0, 2.16 UTMOS vs 3.18 teacher)
  - `pa-nano` (`pa-rasa-nano`, 102,562 params, CC-BY-4.0, 2.65 UTMOS vs 3.87 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `doi-nano` (`doi-rasa-nano`, 102,562 params, CC-BY-4.0, 2.61 UTMOS vs 3.81 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `sd-nano` (`sd-rasa-nano`, 102,562 params, CC-BY-4.0, 2.52 UTMOS vs 3.85 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `sa-nano` (`sa-rasa-nano`, 102,562 params, CC-BY-4.0, 2.37 UTMOS vs 3.59 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `or-nano` (`or-rasa-nano`, 102,562 params, CC-BY-4.0, 2.33 UTMOS vs 3.51 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `as-nano` (`as-rasa-nano`, 102,562 params, CC-BY-4.0, 2.31 UTMOS vs 3.94 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `kok-nano` (`kok-rasa-nano`, 102,562 params, CC-BY-4.0, 2.30 UTMOS vs 3.34 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `ks-nano` (`ks-rasa-nano`, 102,562 params, CC-BY-4.0, 2.27 UTMOS vs 3.66 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
  - `mai-nano` (`mai-rasa-nano`, 102,562 params, CC-BY-4.0, 2.00 UTMOS vs 2.93 human; zero espeak-ng, install `pip install "sanotts[uroman]"`)
- **New G2P frontends in `PiperFront`**:
  - Added Piper 1.9 `lithuanian` (`lt-nano`) and `rules` (`st-nano`, `tn-nano`, `xh-nano`) phonemizers (`sanotts[piper]` now targets `piper-tts>=1.9.2,<2`).
  - Added pure-Python **`uroman`** frontend (`pip install "sanotts[uroman]"`) for the 9 new `CC-BY-4.0` studio Indian voices trained directly from 48 kHz AI4Bharat Rasa recordings (`pa`, `doi`, `sd`, `sa`, `or`, `as`, `kok`, `ks`, `mai`) — **zero `espeak-ng` and zero GPL runtime dependency**, only `102,562` params (`~169 KB`) each.
- **Fifty-five MMS-only long-tail languages (`voices-v7`, `CC-BY-NC-4.0`, zero `espeak-ng`)** sharing ONE `761 KB` universal harmonic-plus-noise DSP vocoder (`universal-mms-s128`, 382,738 params, cached once across all languages), taking total coverage from **50 → 124 languages (`158` registered voices in Python & Home Assistant, `107` languages live in the browser)**:
  - Pure NumPy (zero optional extras in Python, zero WASM in browser!) for 54 languages + `sanotts[uroman]` for Amharic (`am-nano`): `ms-nano` (Malay), `tl-nano` (Tagalog), `jv-nano` (Javanese), `su-nano` (Sundanese), `ceb-nano` (Cebuano), `my-nano` (Burmese), `km-nano` (Khmer), `lo-nano` (Lao), `mn-nano` (Mongolian), `bo-nano` (Tibetan), `az-nano` (Azerbaijani), `tg-nano` (Tajik), `ky-nano` (Kyrgyz), `ba-nano` (Bashkir), `cv-nano` (Chuvash), `am-nano` (Amharic), `yo-nano` (Yoruba), `ha-nano` (Hausa), `so-nano` (Somali), `om-nano` (Oromo), `rw-nano` (Kinyarwanda), `rn-nano` (Kirundi), `mg-nano` (Malagasy), `ny-nano` (Chichewa), `sn-nano` (Shona), `lg-nano` (Luganda), `ts-nano` (Tsonga), `ki-nano` (Kikuyu), `bem-nano` (Bemba), `ee-nano` (Ewe), `ak-nano` (Akan), `fon-nano` (Fon), `bm-nano` (Bambara), `dyu-nano` (Dyula), `mos-nano` (Mossi), `ff-nano` (Fula), `ach-nano` (Acholi), `teo-nano` (Ateso), `sg-nano` (Sango), `ht-nano` (Haitian Creole), `gn-nano` (Guaraní), `quh-nano` (South Bolivian Quechua), `quy-nano` (Ayacucho Quechua), `ay-nano` (Aymara), `tpi-nano` (Tok Pisin), `fj-nano` (Fijian), `sm-nano` (Samoan), `ilo-nano` (Ilocano), `war-nano` (Waray), `bcl-nano` (Central Bikol), `hil-nano` (Hiligaynon), `min-nano` (Minangkabau), `ace-nano` (Acehnese), `ban-nano` (Balinese), `mad-nano` (Madurese).
- **Shared universal vocoder support**: `sanotts.voicepack`, `web/nano_piper_voice.js`, `sanotts-web 0.8.0`, and Playground now auto-fetch and SHA-256-verify `shared_vocoder` (`universal-mms-s128`) once across all MMS voices.
- **Browser / `sanotts-web 0.8.0`**: added 6 new studio eSpeak voices (`armenian-nano`, `tatar-nano`, `icelandic-nano`, `luxembourgish-nano`, `kurdish-nano`, `welsh-nano`) PLUS 54 zero-WASM MMS long-tail voices — taking live browser coverage from **47 → 107 languages (`109` nano voices + `heart-nano` 104k + `en-hfc-26k`, zero `trellis`)**.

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
