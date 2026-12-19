/* TinyVoice.ino -- the 26k-weight "tiny" English voice (en-hfc-26k) on a
 * microcontroller.
 *
 * What it does:
 *   1. Binds the voice blob, which is compiled into flash from
 *      <voices/en_hfc_26k.h> (53,254 bytes, read in place, never copied),
 *      and a 48 KB static arena: the runtime's only RAM.
 *   2. Benchmarks every baked-in sentence once with a counting sink and
 *      prints frames, samples, PCM RMS, synthesis time and the real-time
 *      factor (RTF < 1 means faster than real time on this board).
 *   3. Speaks the sentences in a loop, streaming PCM (24 kHz mono, int16) as
 *      it is synthesized:
 *        - ESP32 / ESP32-S3 / ESP32-C3: I2S to an external DAC such as a
 *          MAX98357A (arduino-esp32 3.x+ ESP_I2S API). Edit the pins below.
 *        - RP2040 / RP2350 (arduino-pico core): I2S to the same kind of DAC.
 *        - any other board: no audio out; the benchmark printout is the
 *          result.
 *      If the board's RTF is above 1, streaming audio will stutter: the
 *      synth cannot keep up with playback. Synthesize into a buffer first on
 *      such boards (24 kHz x 2 bytes = 48 KB per second of audio).
 *
 * The phrases are Piper phoneme ids made on the HOST (tiny_phrases.h, from
 * extras/gen_tiny_phrases.py). This voice does no text-to-phoneme on the
 * chip; to say something else, regenerate that header.
 *
 * For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).
 */
#include <SanoTTSTiny.h>
#include <voices/en_hfc_26k.h>

#include "tiny_phrases.h"

/* The runtime's whole working memory. 48 KB holds sentences of up to ~140
 * phonemes with 256-sample PCM chunks; begin() reports the exact limit. */
static uint8_t g_arena[48 * 1024] __attribute__((aligned(16)));
static SanoTTSTiny tts;

#if defined(ARDUINO_ARCH_ESP32)
#include <ESP_I2S.h>
#define TINY_HAVE_I2S 1
/* I2S pins -- edit to match your DAC wiring. Any free GPIOs work. */
#if defined(CONFIG_IDF_TARGET_ESP32S3)
static const int I2S_BCLK = 5, I2S_LRCLK = 6, I2S_DOUT = 7;
#elif defined(CONFIG_IDF_TARGET_ESP32C3)
static const int I2S_BCLK = 4, I2S_LRCLK = 5, I2S_DOUT = 6;
#else /* classic ESP32 */
static const int I2S_BCLK = 26, I2S_LRCLK = 25, I2S_DOUT = 22;
#endif
static I2SClass i2s;
#elif defined(ARDUINO_ARCH_RP2040)
#include <I2S.h>
#define TINY_HAVE_I2S 1
/* arduino-pico: LRCLK is always BCLK + 1. Edit to match your wiring. */
static const int I2S_BCLK = 26, I2S_DOUT = 28;
static I2S i2s(OUTPUT);
#else
#define TINY_HAVE_I2S 0
#endif

#if TINY_HAVE_I2S
static bool g_audio_ok = false;
#endif

/* ---- benchmark sink: counts samples, accumulates energy and peak ---- */
struct Meter {
    long samples;
    double sumsq;
    float peak;
};

static int meter_cb(const float *pcm, int n, void *user) {
    Meter *m = static_cast<Meter *>(user);
    for (int i = 0; i < n; i++) {
        float v = pcm[i];
        m->sumsq += (double)v * (double)v;
        if (v > m->peak) m->peak = v;
        if (-v > m->peak) m->peak = -v;
    }
    m->samples += n;
    return 0;
}

/* ---- audio sink: float -> int16, straight to I2S ---- */
#if TINY_HAVE_I2S
static int i2s_cb(const float *pcm, int n, void *user) {
    (void)user;
    static int16_t buf[256];
    while (n > 0) {
        int k = n < 256 ? n : 256;
        for (int i = 0; i < k; i++) {
            float v = pcm[i];
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            buf[i] = (int16_t)(v * 32767.0f);
        }
#if defined(ARDUINO_ARCH_ESP32)
        if (i2s.write((const uint8_t *)buf, (size_t)k * sizeof(int16_t)) != (size_t)k * sizeof(int16_t)) {
            Serial.println("I2S write short -- stopping this sentence");
            return 1;
        }
#else
        for (int i = 0; i < k; i++) {
            if (i2s.write16(buf[i], buf[i]) == 0) { /* same sample on both slots; 0 = not written */
                Serial.println("I2S write failed -- stopping this sentence");
                return 1;
            }
        }
#endif
        pcm += k;
        n -= k;
    }
    return 0;
}
#endif

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("SanoTTS TinyVoice (en-hfc-26k)");

    int rc = tts.begin(sanotts_voice_en_hfc_26k, sizeof sanotts_voice_en_hfc_26k, g_arena, sizeof g_arena);
    if (rc != 0) {
        Serial.print("begin() failed: ");
        Serial.println(SanoTTSTiny::errorString(rc));
        return;
    }
    Serial.print("voice ok, arena ");
    Serial.print((unsigned long)sizeof g_arena);
    Serial.print(" B, longest sentence ");
    Serial.print(tts.maxPhonemes());
    Serial.println(" phonemes");

    for (int s = 0; s < TINY_SENTENCE_COUNT; s++) {
        const tiny_sentence &ts = TINY_SENTENCES[s];
        Meter m = {0, 0.0, 0.0f};
        snt_tiny_stats st;
        unsigned long t0 = micros();
        rc = tts.synthesize(ts.ids, ts.n_ids, meter_cb, &m, &st);
        unsigned long us = micros() - t0;
        if (rc != 0) {
            Serial.print("synthesize failed: ");
            Serial.println(SanoTTSTiny::errorString(rc));
            return;
        }
        double audio_s = (double)st.samples / SanoTTSTiny::sampleRate();
        Serial.print("\"");
        Serial.print(ts.text);
        Serial.print("\": ");
        Serial.print(ts.n_ids);
        Serial.print(" ids, ");
        Serial.print(st.frames);
        Serial.print(" frames, ");
        Serial.print(st.samples);
        Serial.print(" samples, rms ");
        Serial.print(m.samples > 0 ? sqrt(m.sumsq / (double)m.samples) : 0.0, 4);
        Serial.print(", peak ");
        Serial.print(m.peak, 3);
        Serial.print(", ");
        Serial.print(us / 1000.0, 1);
        Serial.print(" ms, RTF ");
        Serial.print(audio_s > 0 ? (us / 1e6) / audio_s : 0.0, 3);
        Serial.print(", arena used ");
        Serial.print((unsigned long)st.arena_peak);
        Serial.println(" B");
    }

#if TINY_HAVE_I2S
#if defined(ARDUINO_ARCH_ESP32)
    i2s.setPins(I2S_BCLK, I2S_LRCLK, I2S_DOUT);
    g_audio_ok = i2s.begin(I2S_MODE_STD, SanoTTSTiny::sampleRate(), I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO);
#else
    g_audio_ok = i2s.setBCLK(I2S_BCLK) && i2s.setDATA(I2S_DOUT) && i2s.setBitsPerSample(16) &&
                 i2s.begin(SanoTTSTiny::sampleRate());
#endif
    Serial.println(g_audio_ok ? "I2S ready -- speaking in a loop" : "I2S init failed -- check the pins above");
#else
    Serial.println("no audio output wired for this board in this example; the numbers above are the result");
#endif
}

void loop() {
#if TINY_HAVE_I2S
    if (!g_audio_ok || !tts.ready()) {
        delay(1000);
        return;
    }
    for (int s = 0; s < TINY_SENTENCE_COUNT; s++) {
        const tiny_sentence &ts = TINY_SENTENCES[s];
        int rc = tts.synthesize(ts.ids, ts.n_ids, i2s_cb, nullptr);
        if (rc != 0) {
            Serial.print("synthesize failed: ");
            Serial.println(SanoTTSTiny::errorString(rc));
        }
        delay(400);
    }
    delay(3000);
#else
    delay(1000);
#endif
}
