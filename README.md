# sanoTTS — a tiny neural voice that runs anywhere

***sano*** (सानो) — Nepali for **"small."** A family of tiny neural text-to-speech
voices — **104k to 2.3M parameters** — that run with **no cloud and no NPU**:
real-time on a ~$3 ESP32-S3 (out a GPIO into an LM386 and a speaker), or live
in the browser via WASM and JavaScript.

![sanoTTS — tiny neural voices across sixteen languages, browser + $3 chip](docs/assets/saanotts-hero-v2.png)

- smallest neural TTS family known — **8,979 parameters (`2.8 KB` in 1 QR) up to 2.3M parameters**
- **new (2026-12-20) — neural TTS voice in a single QR code (`2,795 bytes`):** all **8,979 weights + 80 synth phases** packed into one scannable Version 40-L QR ([`qr/`](qr/), live scanner & runner at [ampixa.com/Q](https://ampixa.com/Q), **11.04% WER / 2.46 UTMOS** on 200 unseen English sentences)
- runs **real-time on a $3 microcontroller** — measured **RTF 0.383 on an
  ESP32-S3**, 2.6x faster than real time, with the Xtensa LX7 SIMD kernels the
  Arduino library assembles by default ([BOARDS.md](BOARDS.md), 2026-09-04).
  Scalar C on the same board is 1.58, i.e. slower than real time
- runs right in your browser — **WebAssembly & JavaScript**, no server
- **~215 KB to 8.7 MB** per voice depending on architecture and precision — ~215 KB
  for the ~110k nano voices, 3.44 MB for `heart` (888k), ~3 MB fp16, 5.5-8.7 MB fp32
- **new (2026-12-30, `sanotts 0.12.0` & `sanotts-web 0.9.0`, `voices-v8`): 401 unique ISO-639-3 languages (449 voices)!**
  - **72 clean studio languages** (including **all 22 official Indian languages** via Piper + AI4Bharat Rasa `CC-BY-4.0` studio speech) + **329 zero-eSpeak MMS long-tail languages** (343 script/dialect varieties, `CC-BY-NC-4.0` non-commercial) sharing one `761 KB` universal DSP vocoder (`~180 KB` per language).
  - **380 languages run 100% client-side in your browser** (zero server, zero GPU) at [ampixa.com/playground/](https://ampixa.com/playground/) and [ampixa.com/sanotts/](https://ampixa.com/sanotts/).
- **new (2026-12-23, `sanotts 0.8.0` & `sanotts-web 0.5.0`):**
  - **nineteen ~105k–110k-parameter nano voices** (~193–218 KB each, 24 kHz, streaming,
    harmonic-plus-noise decoder) across **all 17 flagship languages**: English (`amy-nano`,
    `hfc-nano`, `kristin-nano`), German (`de-nano`), French (`fr-nano`),
    Spanish (`es-nano`), Italian (`it-nano`), Portuguese (`pt-nano`), Czech (`cs-nano`),
    Romanian (`ro-nano`), Turkish (`tr-nano`, CC-BY-NC-SA-4.0), Polish (`pl-nano`),
    Russian (`ru-nano`), Arabic (`ar-nano`), Chinese (`zh-nano`, 105k, non-commercial BZNSYP),
    Vietnamese (`vi-nano`), Hindi (`hi-nano`), Indonesian (`id-nano`),
    Nepali (`ne-nano`), Dutch (`nl-nano`), Tamil (`ta-nano`), Bengali (`bn-nano`),
    Telugu (`te-nano`), Ukrainian (`uk-nano`), Japanese (`ja-nano`, CC0),
    Greek (`el-nano`), Marathi (`mr-nano`), Hebrew (`he-nano`, non-commercial SASpeech),
    Korean (`ko-nano`, non-commercial KSS), Swedish (`sv-nano`), Urdu (`ur-nano`),
    Persian (`fa-nano`), Afrikaans (`af-nano`), Hungarian (`hu-nano`), Latvian (`lv-nano`),
    Albanian (`sq-nano`), Finnish (`fi-nano`), Malayalam (`ml-nano`),
    Thai (`th-nano`, non-commercial Vaja tsync2), Danish (`da-nano`), Kannada (`kn-nano`),
    Gujarati (`gu-nano`), Slovenian (`sl-nano`), Sinhala (`si-nano`), Basque (`eu-nano`),
    Bulgarian (`bg-nano`), Catalan (`ca-nano`), Estonian (`et-nano`), Kazakh (`kk-nano`),
    Swahili (`sw-nano`), Norwegian (`no-nano`), Slovak (`sk-nano`), Lithuanian (`lt-nano`),
    Xhosa (`xh-nano`), Armenian (`hy-nano`), Tatar (`tt-nano`), Icelandic (`is-nano`),
    Tswana (`tn-nano`), Southern Sotho (`st-nano`), Luxembourgish (`lb-nano`, non-commercial),
    Kurdish (`ku-nano`, non-commercial), Welsh (`cy-nano`), plus 9 `CC-BY-4.0` studio Indian
    voices trained from 48 kHz AI4Bharat Rasa recordings (`102k` params, zero `espeak-ng`,
    `sanotts[uroman]`): Punjabi (`pa-nano`), Dogri (`doi-nano`), Sindhi (`sd-nano`),
    Sanskrit (`sa-nano`), Odia (`or-nano`), Assamese (`as-nano`), Konkani (`kok-nano`),
    Kashmiri (`ks-nano`), and Maithili (`mai-nano`)
  - **heart** upgraded to **888k parameters** (3.44 MB, streaming
    harmonic-plus-noise decoder, UTMOS 4.05, WER 2.83%); the previous 2.27M
    voice stays available as `heart-2p27m`
  - **heart-nano** at **104k parameters** (int8 front end + float16
    harmonic-plus-noise decoder, streaming)
- **124 languages** (**69 clean studio languages** + **55 zero-eSpeak MMS long-tail languages** sharing one `761 KB` universal DSP vocoder; `158` voice entries total) in `pip install sanotts` & Hugging Face, and **107 languages** (`109` nano voices + `heart-nano` 104k + `en-hfc-26k`) live in the browser demo & Playground
- open source, **GPL-3.0** (MIT core Python runtime); **for commercial use or
  licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com)**

## Live demo

**[ampixa.github.io/sanoTTS](https://ampixa.github.io/sanoTTS/)** — every voice
synthesizes your text live in the browser. No server, no upload: text goes
through an espeak-ng-in-WASM phonemizer and that voice's own neural stack, all
client-side.

## Install & use

| Platform | Install | Then |
| --- | --- | --- |
| Python | `pip install sanotts` | `sanotts say "Hello" --voice amy -o hello.wav` |
| Web (npm) | `npm install sanotts-web` | `const tts = await SanoTTS.load(); await tts.synthesize('Hello', {voice:'amy'})` |
| Web (no build) | copy `dist/` + `voices/` | see [Deploy on your own site](#deploy-on-your-own-site) |
| Arduino / PlatformIO | zip-install or `lib_deps = https://github.com/Ampixa/sanoTTS.git` | [`arduino/README.md`](arduino/README.md) |
| Hugging Face | [`huggingface.co/ampixa/sanoTTS`](https://huggingface.co/ampixa/sanoTTS) | voice packages + samples |
| Browser | nothing | [ampixa.github.io/sanoTTS](https://ampixa.github.io/sanoTTS/) |

### The 26,435-parameter English voice: `en-hfc-26k`

The hfc speaker in **26,435 parameters, a single 53 KB file**, on the same harmonic-plus-noise synthesizer as the
nano voices (the file also stores the synthesizer's 80 phase constants: 26,515 numbers). Choose it next to
`hfc-nano` (110k) and the classic `hfc`. The same file runs everywhere:

| Where | How |
| --- | --- |
| Python | `pip install "sanotts[piper]"`, then `sanotts say "The front door is unlocked." --voice en-hfc-26k -o out.wav` |
| Browser / Node | `npm install sanotts-web`, then `await tts.synthesize('Hello', {voice: 'en-hfc-26k'})` |
| C99, any 32-bit MCU | `mcu/src/snt_tiny.c`: no malloc, one arena of about 25-40 KB, streams frame by frame ([`mcu/README.md`](mcu/README.md)) |
| Arduino / PlatformIO | library `SanoTTS` 0.2.0, class `SanoTTSTiny`, example `TinyVoice`; the voice compiles into flash ([`arduino/README.md`](arduino/README.md)) |

On 200 held-out English sentences, rendered end to end through the Python package: **WER 4.23 %, UTMOS 3.69**.
`hfc-nano` (110,143 parameters) scores 3.89 % and 4.19 on the same set: pick the 26k voice for size. The C99 and JavaScript runtimes match the Python one to 1 - 2.5e-8
audio correlation.

What it does not do yet:

- **Text to phonemes is not on the chip.** The voice reads Piper/espeak-ng phoneme ids. Python and the browser make
  them from text; on a microcontroller they come from the host or are prepared at build time
  (`arduino/extras/gen_tiny_phrases.py`). The browser's espeak-ng data (all languages) is 11.6 MB, over 200 times the voice.
- **No board has run it yet.** It compiles for ESP32, ESP32-S3, ESP32-C3, RP2040, RP2350 and Teensy 4.1, adding
  80-122 KB of flash and about 25-40 KB of arena RAM. Its speed on any chip is not yet measured.
- **Commercial use:** for commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

### Neural TTS in a single QR code (`8,979` parameters · `2,795 bytes`)

Every single neural weight (**8,979 parameters**) plus the **80 DSP synthesizer phase constants** of our smallest English voice fits inside **one scannable Version 40-L QR code (`2,795 bytes`, `2.49 bits/param`)**. It runs on the exact same `SNT1` tiny runtime and harmonic-plus-noise synthesizer as `en-hfc-26k`.

[![sanoTTS — 8,979-parameter neural TTS voice inside one QR code](qr/sanotts_9k_qr_poster.png)](https://ampixa.com/Q)

| Model | Params | Stored size | WER (200 EN, Qwen3-ASR 1.7B) | UTMOS22 (mean) |
| --- | ---: | ---: | ---: | ---: |
| `en-hfc-nano` (`0.7.0`) | 110,143 | 203 KB (`q8/f16`) | 3.89% | 4.19 |
| `en-hfc-26k` (`0.7.1`) | 26,435 | 53.3 KB (`f16`) | 4.23% | 3.69 |
| `9.0k` baseline (16-bit) | 8,979 | 18.3 KB (`f16`) | 6.09% | 2.92 |
| **`9.0k` in 1 QR** | **8,979** | **2,795 B (`V40-L QR`)** | **11.04%** | **2.46** *(2.17–2.79 p10–p90)* |

**Verify & run it yourself (0 bytes fetched for weights):**

- **Scan with your phone:** point your camera at [`qr/sanotts_9k_qr.png`](qr/sanotts_9k_qr.png) (or the poster above) → opens [`ampixa.com/Q#<weights>`](https://ampixa.com/Q) and decodes all 8,979 weights locally in RAM from the URL `#fragment`.
- **Run completely offline in Python:**
  ```bash
  python3 qr/qr_to_tts.py --inspect qr/sanotts_9k_qr.png
  python3 qr/qr_to_tts.py qr/sanotts_9k_qr.png "Every weight of this voice fits inside a single QR code." -o out.wav
  ```
- **Honest boundary:** the `2,795-byte` QR holds **100% of the learned neural weights + 80 synth phases** (phoneme encoder, duration predictor, and frame-level pitch/voicing/spectral-envelope predictor). The parameter-free DSP inference code lives in `sanoTTS` (`tiny_voice.js` / `nano_tiny.py` / `snt_tiny.c`), and arbitrary English text-to-phoneme conversion uses `espeak-ng` outside the QR (or pass phoneme IDs directly with `--ids` for zero-network synthesis). See [`qr/README.md`](qr/README.md) for SHA-256 verification digests and byte layout.

### Python

CLI + library; voices download on first use:

```bash
pip install sanotts                  # pure numpy, MIT (heart, heart-nano, amy, kristin, hfc, vi, id, zh)
pip install "sanotts[piper]"         # adds the ~110k Piper nano voices across 59 languages (zh-nano works without extras; ja-nano uses sanotts[ja], th-nano uses sanotts[th])
pip install "sanotts[uroman]"        # adds the 9 CC-BY-4.0 studio Indian voices (102k, zero espeak-ng: pa, doi, sd, sa, or, as, kok, ks, mai)
pip install "sanotts[espeak]"        # adds espeak-ng for the classic European/Arabic piperlite voices

sanotts say "Hello from an 888k voice." --voice heart -o hello.wav
sanotts say "नमस्ते! आज मौसम धेरै राम्रो छ।" --voice ne-nano -o nepali.wav
```

```python
import sanotts
result = sanotts.synthesize("Hello world", voice="heart")   # numpy audio @ 24 kHz
```

Nano voices (24 kHz, streaming, harmonic-plus-noise decoder): `heart` (888k, 3.44 MB),
`heart-nano` (104k), `amy-nano`, `hfc-nano`, `kristin-nano`, `de-nano`, `fr-nano`,
`es-nano`, `it-nano`, `vi-nano`, `ru-nano`, `hi-nano`, `id-nano`, and `ne-nano`
(~110k, ~215 KB each). Classic piperlite voices remain available (`amy`, `amy-1p1m`,
`amy-1p8m`, `hfc`, `kristin`, `vi`, `id`, `zh`, `ar`, `cs`, `de`, `es`, `fr`, `it`,
`pt`, `ro`, `ru`, `tr`, plus `heart-2p27m`).

They are fetched from
[huggingface.co/ampixa/sanoTTS](https://huggingface.co/ampixa/sanoTTS) into
`~/.cache/sanotts/`, and fall back to the GitHub
[voices-v1](https://github.com/Ampixa/sanoTTS/releases/tag/voices-v1) through
[voices-v7](https://github.com/Ampixa/sanoTTS/releases/tag/voices-v7) releases
if Hugging Face cannot be reached. Set `SANOTTS_VOICE_SOURCE=hf` or `=github`
to pin one host. Pure numpy inference, no torch, no onnxruntime.

For commercial use or licensing inquiries, please contact Ampixa Labs
(`ashish@ampixa.com` / https://ampixa.com).

### Arduino / PlatformIO

The `SanoTTS` library lives in [`arduino/`](arduino/): add it to the Arduino
IDE as a .zip library, or in `platformio.ini`:

```ini
lib_deps = https://github.com/Ampixa/sanoTTS.git
```

See [`arduino/README.md`](arduino/README.md) for board support (ESP32-S3 ✓),
memory guidance, and flashing the model blobs
([mcu-kristin-745k-q8.tar.gz](https://github.com/Ampixa/sanoTTS/releases/tag/voices-v1)).

### Hugging Face

Every voice package, plus audio samples, lives at
[huggingface.co/ampixa/sanoTTS](https://huggingface.co/ampixa/sanoTTS). That is
where `pip install sanotts` downloads from by default; the GitHub releases are
the fallback.

### Browser

Nothing to install: [tts.ampixa.com/sanoTTS](https://tts.ampixa.com/sanoTTS).

### Android (system voice, TalkBack)

[sanotts-android](https://github.com/Ampixa/sanotts-android) is an Android
text-to-speech engine built on this runtime. Once installed, sanoTTS appears in
the phone's Text-to-speech settings next to the built-in engines, and TalkBack
and any other app can speak through it: twelve languages, on the device, with
no permissions. It is pre-alpha; it speaks on a Samsung Galaxy A53 (Android 14)
and has not yet been tested with blind or low-vision users.

| Chosen as the phone's voice engine | Text-to-speech settings |
| --- | --- |
| <img src="docs/assets/android-engine-picker.png" alt="sanoTTS in Android's preferred engine list" width="270"> | <img src="docs/assets/android-tts-settings.png" alt="Android Text-to-speech settings with sanoTTS selected" width="270"> |

For your own iOS, Android or Flutter app, the bindings are in
[`mobile/`](mobile/).

### Deploy on your own site

sanoTTS's browser demo runs entirely client-side — WebAssembly, no server —
so "deploying" it just means hosting a handful of static files. Two ways to
do it:

**Option A — `npm install sanotts-web`** ([on npm](https://www.npmjs.com/package/sanotts-web))

```js
import { SanoTTS, playAudio } from 'sanotts-web';

const tts = await SanoTTS.load({
  assetBase: 'https://your-cdn.example.com/sanotts/',   // where you copied dist/
});
const result = await tts.synthesize('Hello from my own server.', {
  voice: 'amy',
  voiceBase: 'https://your-cdn.example.com/sanotts/',   // where you copied voices/
});
playAudio(result);
```

Copy the package's `dist/` (the wasm runtime) and this repo's `web/voices/`
directory to your own static host, then point `assetBase`/`voiceBase` at it.
Everything else — phonemization, synthesis, playback — happens in the
visitor's browser.

**Option B — no build, no npm**

Copy `web/snt_g2p.js`, `web/snt_g2p.wasm`, `web/snt_g2p.data`,
`web/snt_voice.js`, `web/snt_voice.wasm`, and `web/voices/` from this repo
(or scrape them straight from `ampixa.github.io/sanoTTS`) onto your static
host, and load them the same way `web/index.html` does:

```html
<script src="/sanotts/snt_g2p.js"></script>
<script src="/sanotts/snt_voice.js"></script>
<script type="module">
  const [G2P, Voice] = await Promise.all([SaanoG2P(), SaanoVoice()]);
  G2P._snt_g2p_init();
  // ...set voice, phonemize, synthesize — see web/index.html for the full sequence.
</script>
```

**Sizes to plan around:**

- wasm runtime: ~700 KB total gzipped over the wire (espeak-ng G2P
  ships ~2.5 MB uncompressed including its phoneme-table `.data`, ~700 KB
  gzipped; the acoustic/decoder wasm adds another ~40 KB)
- per-voice weights, fetched lazily on first use of that voice and never
  bundled with the runtime:
  - **int8** — heart-nano at **337 KB**, the on-device stack unchanged
  - **fp16** — the ten voices added 2026-09-08 at **~3.0 MB** each; fp16 is the
    reference for these, not an approximation, since every number they have was
    measured on the fp16 package. The browser widens them to fp32 after
    download and checks a sha256 of the widened bytes
  - **fp32** — the twelve older voices, **5.5 to 8.7 MB** (amy 5.6, Vietnamese
    6.0, heart 8.7). Converting these to fp16 would halve them, and is not done
    only because their published output is the fp32 output

**CSP note:** the wasm runtime needs `'wasm-unsafe-eval'` (or
`'unsafe-eval'` on older browsers) in your `script-src` Content-Security-Policy,
for `WebAssembly.instantiate`/`instantiateStreaming`. Nothing else needs
relaxing — the runtime never `eval()`s JavaScript. Most default/modern CSPs
(including having no explicit `script-src`) already allow this.

## How it stacks up

Open small-scale TTS on an honest gate — a diverse 24-sentence set scored with the
**same** no-reference suite (SCOREQ / UTMOS are naturalness predictors, DNSMOS-SIG
is signal quality; higher is better). Parameter counts are inference-time and
exclude the shared external G2P.

![Size comparison: sanoTTS 0.75M-1.8M params vs TinyTTS 1.62M vs Inflect Nano 4.63M vs Kokoro 82M, linear axis](docs/assets/chart-size-comparison.svg)

Kokoro is 36x larger than our largest voice (heart, 2.27M), and 279x larger than
our smallest (heart-nano, 294k).
Shipped-file sizes: sanoTTS amy 2.8 MB fp16 and TinyTTS 3.5 MB fp16, both
verified from the released files; Kokoro's ~330 MB fp32 is its widely cited
public figure.

| System | Params | SCOREQ | UTMOS | DNS-SIG |
| --- | ---: | :---: | :---: | :---: |
| **sanoTTS (amy)** | **1.46 M** | **4.13** | **4.10** | 3.61 |
| sanoTTS (heart) | 2.27 M | 3.48 | 3.38 | 3.51 |
| sanoTTS (heart-nano) | 0.29 M | 2.29 | 2.45 | 3.35 |
| TinyTTS | 1.62 M | 3.94 | 3.65 | **3.62** |
| Inflect Nano | 4.63 M | 3.81 | 3.65 | 3.58 |
| Kitten TTS nano | 15 M | 3.02 | 3.58 | 3.43 |
| _reference (~15 M)_ | _~15 M_ | _4.71_ | _4.47_ | _3.65_ |
| _Kokoro_ | _82 M_ | _4.89_ | _4.52_ | _3.69_ |

Among the systems in this table, sanoTTS amy is the **smallest** and scores
**highest on naturalness (SCOREQ and UTMOS) below the ~15M reference** — beating
TinyTTS while being smaller. This is our own 24-sentence comparison; on the
[Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard)'s
larger sets, several small models (for example Paradee-8M and PiVo-1.4M) have
higher UTMOS than amy.
On DNSMOS-SIG, TinyTTS edges us by 0.01 — no single metric tells the whole story.
It's the only one that runs a full neural stack on a $3 MCU. Parameter count
isn't destiny at this scale: Kitten TTS at 10x the size scores a full SCOREQ
point lower. The frontier only pulls ahead at ~15M-class models and Kokoro (82M,
60x larger) — a gap we don't claim to close. Reproduce it with
`tools/eval_mos_all.py` + `tools/eval_scorecard.py`.

![The size-quality frontier: SCOREQ rising from 3.70 to 4.16 as decoder size grows from 1.09M to 1.84M params, same voice](docs/assets/chart-frontier.svg)

Same voice (amy), same duration/acoustic recipe — only decoder size changes.
Quality lives in the decoder: doubling it from 1.09M to 1.84M params moves
SCOREQ from 3.70 to 4.16.

## The voices

| Language | Voice | Params | SCOREQ | WER |
| --- | --- | ---: | :---: | :---: |
| English 🇺🇸 | amy | 1.45 M | 4.13 | 0.058 ‡ |
| | kristin | 1.40 M | 4.09 | 0.171 ‡ |
| | hfc | 1.83 M | 3.94 | 0.069 ‡ |
| | amy-small | 1.08 M | 3.70 | — |
| | heart (24 kHz) | 2.27 M | 3.48 | 0.080 ‡ |
| | heart-nano (int8, 24 kHz) | 294 k | 2.29 | 0.083 ‡ |
| | robot (on-device, int8) | 567 k | — | — |
| German 🇩🇪 | German | 1.57 M | — | 0.099 |
| | German small | 512 k | — | 0.145 |
| Turkish 🇹🇷 | Turkish | 1.56 M | — | 0.303 |
| | Turkish small | 510 k | — | — |
| Russian 🇷🇺 | Russian | 1.57 M | — | 0.120 |
| | Russian small | 512 k | — | — |
| French 🇫🇷 | French | 1.57 M | — | 0.221 |
| Spanish 🇪🇸 | Spanish | 1.56 M | — | 0.147 |
| | Spanish small | 510 k | — | — |
| Italian 🇮🇹 | Italian | 1.57 M | — | 0.080 |
| | Italian small | 512 k | — | — |
| Portuguese 🇧🇷 | Portuguese | 1.57 M | — | 0.038 |
| | Portuguese small | 512 k | — | — |
| Romanian 🇷🇴 | Romanian | 1.57 M | — | 0.392 |
| | Romanian small | 512 k | — | — |
| Czech 🇨🇿 | Czech | 1.57 M | — | 0.351 |
| | Czech small | 513 k | — | — |
| Arabic 🇯🇴 | Arabic | 1.57 M | — | 0.274 |
| Nepali नेपाली | Nepali | 1.47 M | — | — |
| Hindi हिन्दी | Hindi | 1.50 M | — | — |
| Vietnamese Tiếng Việt | Vietnamese | 1.57 M | 1.53 | 0.468 |
| Indonesian Bahasa | Indonesian | 1.56 M | 1.71 | 0.256 |
| Chinese 中文 | Chinese | 1.55 M | — | 0.262 † |

**Two different questions, and neither column answers the other.** SCOREQ is a
no-reference quality predictor — how it sounds. WER is Whisper word error rate —
whether the words arrive. A voice can score well on one and badly on the other,
and on the two voices where we have both, the second number is much less
flattering: Indonesian reads 0.256 word error, so the words do arrive, and
still scores 1.71 against amy's 4.13.

‡ English WER is measured on a different set from the other languages: 24
diverse held-out English sentences, the same ones the SCOREQ column uses, rather
than the 16 Tatoeba sentences. Corpus WER — total errors over total words —
which is why it is not the mean of the per-clip figures.

Worth reading across that row rather than down it. **heart-nano at 294 k scores
0.083 against heart's 0.080 at 2.27 M** — the same words arrive from a model 7.7
times smaller — while SCOREQ separates them 2.29 against 3.48. That is the whole
point of carrying both columns: shrinking the model cost almost nothing in
intelligibility and a great deal in how it sounds.

† Chinese WER is not the same measurement as the others. Mandarin is not
written with spaces, so there are no word tokens to compare until a segmenter
invents them — this figure segments both sides with jieba, which means part of
it is the segmenter disagreeing with itself rather than the voice being wrong.
The comparable Chinese number is character error rate: **0.201** on the same 24
held-out sentences, against the teacher's 0.188. The voice it replaced scored
0.468.

An empty cell means unmeasured, not zero. The English SCOREQ figures share one
eval set; the Indonesian and Vietnamese ones come from a different set (24
held-out Tatoeba sentences each), so the column ranks within a language rather
than across them — SCOREQ is a predictor trained largely on English and
comparing it across languages is not an established use of it. WER for the
ten languages added on 2026-09-08 comes from 16 held-out Tatoeba sentences each,
out of domain from the corpus they were distilled on — directional, not precise.
Nepali, Hindi and Chinese predate that harness and have neither number.
**No listening test has been run on any non-English voice.**

The "robot" row is the same 567,008-parameter model that runs on the ESP32-S3 —
bit-exact with the chip's own output. (Some older packaging, including the
`mcu-kristin-745k-q8.tar.gz` filename, carries a "745k" label; that was a
directory name, never a parameter count for these binaries.)

`heart` and `heart-nano` are a second recipe: a 100-band mel interface between
the acoustic model and a noise-shaping ConvNeXt + iSTFT decoder, at 24 kHz.
`heart-nano` is the smallest complete neural TTS stack we have built —
duration 22,858 + acoustic 65,299 + decoder 206,122 = 294,279 parameters, shipped
as 337 KB of int8 blobs (`web/voices/heartnano/`) and run in the browser with the
int8 arithmetic of the microcontroller build unchanged (`mcu/src/snt_nano.c`,
golden fixture `mcu/test/fixtures/en_us_e13b`). `heart` ships float32 weights
(`web/voices/heart/`, 9.1 MB): its int8 form fails the 0.98 golden gate at 0.951
minimum correlation, the float build reproduces the training-side output at
1.000000 (`mcu/test/fixtures/en_us_r227f32`). Rebuild both with
`mcu/ports/wasm/build_nano.sh`, gate with `mcu/ports/wasm/verify_nano_node.mjs`.

## Built on sanoTTS

Other people's work, linked because it is theirs and because some of it goes
where we have not.

**[sanoTTS-jp](https://github.com/ayutaz/sanoTTS-jp)** — Japanese, which this
repository does not have. A clean-room reimplementation of the distillation
recipe by [@ayutaz](https://github.com/ayutaz), 559 K parameters, code MIT but
the distributed weights are not (see its `LICENSE-MODEL.md`), teacher
is [piper-plus](https://github.com/ayutaz/piper-plus) (MB-iSTFT-VITS2). It does
the harder half of Japanese **on the chip**: morphological analysis of mixed
kanji/kana and pitch-accent estimation, not just the acoustic model. Browser
demo at [ayutaz.github.io/sanoTTS-jp](https://ayutaz.github.io/sanoTTS-jp/) —
type kanji, it speaks. Inference is dependency-free C99 that never calls
`malloc`.

Hardware ports of it, all M5Stack:
[CoreS3](https://github.com/nnn112358/SanoTTS-jp-M5StackCoreS3) (ESP-IDF),
[Tab5 / ESP32-P4](https://github.com/nnn112358/SanoTTS-jp-Tab5) (PIE SIMD),
[Stack-chan](https://github.com/nnn112358/StackChan-IDF-for-SanoTTS-jp)
(streaming synthesis with avatar lip-sync), and
[RLCD4.2](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2).

**[An independent hardware measurement](https://github.com/magatsux2019/sanotts-atoms3-results)**
of sanoTTS-jp on an M5Stack AtomS3, and worth reading precisely because it does
not agree with the headline: correctness **PASS** (PCM checksum exactly matched
the upstream baseline), repeatability **PASS**, real-time **FAIL** at xRT 1.718
against a threshold of 1.0. Different board, different language, different
model from the one we measure at 0.383 xRT — which is the point. "Runs
real-time on a $3 chip" is a claim about a specific model on specific silicon
with specific kernels, and someone changing any of those may well find
otherwise.

**[kokopop](https://github.com/tterrasson/kokopop)** — a standalone C++ library
for running neural TTS from GGUF with no Python, MIT.

### Voices other people have trained

None of these are in this repository's voice list, and we have not measured
them ourselves; the numbers below are their authors'.

**[Chilean and Colombian Spanish](https://github.com/sauris/sanoTTS-es-cl)** by
[@sauris](https://github.com/sauris). Four Piper teachers fine-tuned on Google's
crowdsourced corpora ([SLR71](https://openslr.org/71) Chile,
[SLR72](https://openslr.org/72) Colombia) with the Latin-American `es-419` espeak
voice, then distilled with this repository's Root-A recipe into eight browser
voices for the sanoTTS wasm runtime: `huemul` and `copihue` (Chile), `vueltiao`
and `chande` (Colombia), each at 1.57 M and at 340 k parameters, plus an int8
`huemul-small` at 333 KB. It also upgrades the browser G2P module to the
espeak-ng version Piper 1.8 uses. The full pipeline is written up so it can be
re-run for another speaker. Live demo at
[sauris.github.io/sanoTTS-es-cl](https://sauris.github.io/sanoTTS-es-cl/).
Code GPL-3.0; the voice weights carry the datasets' CC BY-SA 4.0.

**[Ukrainian, Serhiy](https://huggingface.co/dmytro-m/ua-serhiy-0p58m)** by
[@dmytro-m](https://huggingface.co/dmytro-m) (shared in
[#23](https://github.com/Ampixa/sanoTTS/issues/23)). 575,888 parameters at
22,050 Hz, trained with lexical-stress marks so stress pairs such as *за́мок* /
*замо́к* come out right, distilled from the author's own
[uk_UA-serhiy-high](https://huggingface.co/dmytro-m/uk_UA-serhiy-high) Piper
teacher. It uses this repository's FP16 manifest layout but a different decoder
(an LRC bottleneck with an FSD/iSTFT head), so it runs through its own
`inference.py`, not through the PiperLite runtime in `pypkg/`, the browser or
the MCU. GPL-3.0 (teacher Apache-2.0, corpus MIT).

**[Finnish](https://huggingface.co/AsmoKoskinen/SanoTTS_Finnish_Model)** by
[@AsmoKoskinen](https://huggingface.co/AsmoKoskinen), distilled from the
author's [Finnish Piper voice](https://huggingface.co/AsmoKoskinen/Piper_Finnish_Model),
with an [Arduino Nano ESP32 build](https://huggingface.co/AsmoKoskinen/SanoTTS_Finnish_Arduino_Nano_ESP32).
CC BY-NC 4.0, so non-commercial use only.

### Ports and integrations

- **Other formats:** [sanoTTS-ONNX](https://huggingface.co/mrfakename/sanoTTS-ONNX)
  with a [browser Space](https://huggingface.co/spaces/mrfakename/sanotts) and a
  [WebGPU Space](https://huggingface.co/spaces/mrfakename/sanotts-webgpu)
  (@mrfakename); [SanoTTS-GGUF](https://huggingface.co/remixerdec/SanoTTS-GGUF)
  (@remixerdec); [Sakura-sanoTTS-ONNX](https://huggingface.co/webmp3/Sakura-sanoTTS-ONNX)
  (@webmp3); [sanotts-loom](https://huggingface.co/loom-ai-org/sanotts-loom), the
  published voices as GGUF for [loom.cpp](https://github.com/loom-ai-org/loom.cpp).
- **Apps and plugins:** a [Subtitld add-on](https://github.com/Subtitld/addon-sanotts)
  (pure numpy, GPL-3.0); a one-click
  [Pinokio launcher](https://github.com/PierrunoYT/SanoTTS-Pinokio);
  [heart-tts](https://github.com/tarelerulz/heart-tts), Read Aloud on a Raspberry
  Pi with the heart voices; [HX-SANOTTS](https://github.com/1169892406/HX-SANOTTS),
  an offline announcer plugin with the Chinese voice and its own C kernel; and a
  [Majordomo module](https://github.com/artt652/majordomo-sanotts) with its
  [engine](https://github.com/artt652/sanotts-engine).
- **Front ends:** [sanoTTS-MIT](https://github.com/cb88/sanoTTS-MIT) swaps the
  GPL espeak-ng front end for TinyTTS's ARPAbet-to-IPA front end
  ([#18](https://github.com/Ampixa/sanoTTS/issues/18)).
- **More sanoTTS-jp hardware:** [Arduino on CoreS3](https://github.com/ronron-gh/SanoTTS_Arduino_CoreS3)
  and a [PlatformIO build with lip-sync](https://github.com/nnn112358/SanoTTS-jp-M5StackCoreS3-platformio).

If you have built something, open an issue and it goes here.

## How it works

![text → duration → acoustic → decoder → audio](docs/assets/saanotts-signal-path.png)

espeak-ng provides phoneme IDs; a duration model predicts timing; an acoustic
model predicts generator latents; a decoder renders 22 kHz audio.
The web voices (amy, kristin, hfc, and the other languages) use a compact
time-domain decoder running in fp32 WASM; the on-device model instead uses
a quantized int8 iSTFT decoder, sized to fit and run in real time on the
ESP32-S3. `heart` / `heart-nano` predict a 100-band mel spectrogram and render it
with a noise-fed ConvNeXt + iSTFT decoder at 24 kHz (`mcu/src/snt_nano.c`).

## Train your own voice

The end-to-end recipe is [in the docs](docs/distillation-recipe.md):
build a probe pack → train the duration, acoustic-latent, and decoder models →
joint finetune → export int8. New-language porting is
[`docs/roota-language-porting-recipe.md`](docs/roota-language-porting-recipe.md).

```bash
pip install -e .
# then follow the training recipe in docs/ to make a new voice
```

## Deploy

- **ESP32-S3 talking device** — a standalone WiFi dashboard: type text, the board
  phonemizes (on-chip espeak-ng) and speaks. See
  [`mcu/ports/esp32s3/`](mcu/ports/esp32s3/).
- **Browser** — the full stack in WASM, no server. **[▶ Hear and synthesize all 9
  voices live](https://ampixa.github.io/sanoTTS/)** (GitHub Pages); source in
  [`web/`](web/).
- **Other MCUs** — which chips can run it and how well:
  [`docs/mcu-classes-and-porting.md`](docs/mcu-classes-and-porting.md).

## Verify your result

The eval loop measures what actually matters — intelligibility (Whisper WER),
phoneme-class fidelity, and G2P parity — not just a gameable MOS score:
`tools/eval_scorecard.py`, `tools/eval_phoneme_class_fidelity.py`,
`tools/eval_g2p_parity.py`.

## Layout

[`docs/repository-layout.md`](docs/repository-layout.md). In short: `src/saanotts/`
(package), `tools/` (pipeline + eval commands), `mcu/` (portable C runtime + device
ports), `web/` (browser demo), `configs/` + `data/textsets/` (contracts).

## License

**The inference runtime is MIT. The project as a whole is GPLv3.**

| | Licence |
|---|---|
| Runtime + language bindings (`mcu/src/snt_*.c`, `mcu/include/`, `mobile/`) | **MIT** — see [`LICENSE.MIT`](LICENSE.MIT) |
| Everything else, including the espeak-ng G2P ports and the training tooling | **GPL-3.0-or-later** — see [`LICENSE`](LICENSE) |

The copyleft comes from [espeak-ng](https://github.com/espeak-ng/espeak-ng)
alone, which is used for grapheme-to-phoneme. An earlier version of this note
said piper was GPLv3 too. That needs splitting: the original
[rhasspy/piper](https://github.com/rhasspy/piper) and piper-phonemize are MIT,
and the teacher voices we distil from are MIT data — but `piper-tts` on PyPI,
which our training tools import, is
[OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl) and is
**GPL-3.0-or-later**. It is a training-time tool that the shipped package never
imports, so it does not reach the runtime, but "piper is MIT" is too loose to
leave standing.

The runtime files were audited against that boundary: none of them reference
espeak, and the espeak-ng code lives entirely in the G2P and port layers, which
stay GPLv3. `LICENSE.MIT` lists every covered file and shows the reasoning,
including the upstream licences it was checked against. So you can embed the
runtime in a permissively-licensed project; you cannot embed the espeak-ng G2P
without taking GPLv3 with it.

Copyright (C) 2026 Ampixa.
