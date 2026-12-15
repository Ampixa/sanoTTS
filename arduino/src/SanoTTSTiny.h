/* SanoTTSTiny.h -- Arduino/PlatformIO C++ wrapper around the sanoTTS "tiny"
 * voice runtime (snt_tiny.c, a byte-identical copy of mcu/src/snt_tiny.c).
 *
 * The tiny voice (en-hfc-26k): 26,435 float16 weights + 80 synth constants,
 * one 53,254-byte blob that stays in flash (src/voices/en_hfc_26k.h). Piper
 * phoneme ids in, 24 kHz mono float PCM out, streamed through a callback
 * while it is being synthesized. No malloc: you hand begin() one arena.
 *
 * RAM: snt_tiny_arena_bytes() exactly; for this voice about 25.6 KB fixed
 * (with 256-sample PCM chunks) + 164 bytes per phoneme of the longest
 * sentence. It does not grow with the length of the audio.
 *
 * Text -> phoneme ids happens on the HOST (Piper's espeak-ng), not on the
 * chip: see extras/gen_tiny_phrases.py and examples/TinyVoice.
 *
 * Usage:
 *   #include <SanoTTSTiny.h>
 *   #include <voices/en_hfc_26k.h>       // include in ONE .ino/.cpp only
 *   static uint8_t arena[48 * 1024] __attribute__((aligned(16)));
 *   SanoTTSTiny tts;
 *   int rc = tts.begin(sanotts_voice_en_hfc_26k,
 *                      sizeof sanotts_voice_en_hfc_26k, arena, sizeof arena);
 *   if (rc != 0) Serial.println(SanoTTSTiny::errorString(rc));
 *   rc = tts.synthesize(ids, n_ids, my_pcm_callback, my_context);
 */
#ifndef SANOTTS_TINY_WRAPPER_H
#define SANOTTS_TINY_WRAPPER_H

#include <stddef.h>
#include <stdint.h>

#include "snt_tiny.h"

class SanoTTSTiny {
public:
    /* Called with n float samples (24 kHz mono, roughly [-1, 1]) as soon as
     * they are final. Return non-zero to stop synthesis. */
    typedef snt_tiny_pcm_cb PcmCallback;

    SanoTTSTiny();

    /* Validate the voice blob (header, size, every weight finite) and bind
     * the arena (8-byte aligned; 16 recommended). Both must outlive every
     * synthesize() call; nothing is copied. Returns 0 (SNT_TINY_OK) or a
     * negative snt_tiny error code -- see errorString(). Fails with
     * SNT_TINY_E_ARENA if the arena cannot hold even a one-phoneme sentence. */
    int begin(const void *blob, size_t blob_bytes, void *arena, size_t arena_bytes);

    /* Longest sentence (in phoneme ids) the arena holds at the current
     * chunk size; 0 before a successful begin(). */
    int maxPhonemes() const { return max_ids_; }

    /* Speaking rate: > 1 slower, < 1 faster. Returns SNT_TINY_E_PARAM for a
     * non-finite or non-positive value (the old value is kept). */
    int setLengthScale(float length_scale);

    /* Noise seed; 7 (the default) reproduces the reference audio. */
    void setSeed(uint64_t seed) { params_.noise_seed = seed; }

    /* PCM samples per callback (1 .. 65536; default 256). Larger chunks cost
     * 4 bytes of arena each and lower maxPhonemes(). Returns an error and
     * keeps the old value if the arena cannot hold the new size. */
    int setChunkSamples(int chunk_samples);

    /* Synthesize one sentence of Piper phoneme ids. Blocks until done; PCM
     * arrives through cb in chunks while it runs. Returns 0 or a negative
     * snt_tiny error code (SNT_TINY_E_ARENA if n_ids > maxPhonemes()). */
    int synthesize(const int32_t *ids, int n_ids, PcmCallback cb, void *user,
                   snt_tiny_stats *stats = nullptr);

    bool ready() const { return ready_; }
    static const char *errorString(int rc) { return snt_tiny_strerror(rc); }
    static int sampleRate() { return SNT_TINY_SAMPLE_RATE; }

    /* Exact arena bytes for a voice blob, a sentence length and a chunk size,
     * for sizing a buffer up front. Returns 0 or an error code. */
    static int arenaBytes(const void *blob, size_t blob_bytes, int max_ids, int chunk_samples,
                          size_t *bytes_out);

private:
    int fitIds(int chunk_samples) const;

    snt_tiny_model model_;
    snt_tiny_params params_;
    void *arena_;
    size_t arena_bytes_;
    int max_ids_;
    bool ready_;

    SanoTTSTiny(const SanoTTSTiny &) = delete;
    SanoTTSTiny &operator=(const SanoTTSTiny &) = delete;
};

#endif /* SANOTTS_TINY_WRAPPER_H */
