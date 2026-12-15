/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Ampixa
 *
 * The sanoTTS inference runtime is MIT; see LICENSE.MIT for the exact file
 * list and why the split is sound. The repository as a whole is GPL-3.0,
 * because the grapheme-to-phoneme layer embeds espeak-ng. This file does not.
 */
/* snt_tiny.h -- public API of the "tiny" voice runtime (en-hfc-26k: 26,435
 * float16 weights + 80 float32 synth phase constants, one 53,254-byte blob).
 *
 * Pipeline (reference: pypkg/sanotts/nano_tiny.py + nano_dsp.py):
 *   Piper phoneme ids -> token network -> durations (frames per phoneme)
 *   -> frame network, streamed frame by frame -> 66 synth controls per
 *      256-sample frame (log f0, voicing logit, 40 harmonic + 24 noise bands)
 *   -> harmonic-plus-noise synth: 80 pitch-locked harmonics read from a
 *      per-frame minimum-phase wavetable, plus band-shaped white noise
 *      overlap-added through an iSTFT -> float PCM, 24 kHz mono.
 * Output length is (T - 1) * 256 samples for T frames.
 *
 * Same shape as snt_nano.h / snt_tts.h: the caller hands over the weight blob
 * (flash is fine: it is read in place, float16 converted on the fly, never
 * copied) and ONE caller-owned arena. The library never allocates, has no
 * global mutable state, and is reentrant (separate arenas, separate calls).
 * PCM is delivered through a callback in caller-sized chunks while the
 * utterance is being synthesized.
 *
 * ------------------------------------------------------------------------
 * Memory (en-hfc-26k: d = 40, kern = 5, 3 + 3 blocks, noise FFT 512)
 * ------------------------------------------------------------------------
 * Flash: the blob (53,254 B), ~1 KB of const tables (a 257-entry quarter-
 * wave sine table shared by every FFT and the Hann window), and the code.
 * Nothing is precomputed per voice: the 40 x 513 minimum-phase matrix the
 * numpy reference uses (82 KB as float32) is NOT stored; the same phase is
 * computed per frame with two 1024-point real FFTs (cepstral folding),
 * which is the definition the matrix was built from.
 *
 * RAM: the arena only, plus about 1 KB of stack (measured with -fstack-usage
 * on Cortex-M7: snt_tiny_synthesize 616 B + synth_frame 128 B + emit_block
 * 72 B + the FFT) and whatever your callback uses. No globals, no malloc.
 * snt_tiny_arena_bytes() gives the exact arena; for this voice it is
 *     24,448 B fixed (frame-network rings 3.2 KB, two 1027-float wavetables
 *       8.2 KB, one 1024-float FFT buffer 4 KB, noise overlap-add accumulator
 *       and Hann window 4 KB, band-position tables 3.1 KB, scratch)
 *   + 164 B per phoneme of the longest sentence (token states + durations,
 *       held for the whole sentence: the token stage is not streamed)
 *   + 4 B per sample of the PCM chunk you ask for (1,024 B for 256).
 * e.g. 25,648 B for 1 phoneme, 46,464 B for 128, 67,456 B for 256 (chunk
 * 256). It does NOT depend on the number of frames: the frame network and
 * the synth stream with a bounded window, so a 60 s utterance needs the same
 * RAM as a 1 s one.
 *
 * Precision: float32 throughout (single-precision FPUs). Double is used only
 * per FRAME, never per sample: the harmonic running phase is a 64-bit
 * fixed-point turn counter (wraps for free, exact integer accumulation);
 * each frame's per-sample increment and its slope are derived in double.
 * Phase error vs. exact arithmetic: < 3e-14 turns per sample, i.e. < 3e-6
 * turns after one hour of audio -- no drift. Band-position tables are
 * derived in double once per call. Platforms whose double is 32-bit (AVR)
 * are refused by snt_tiny_load() with SNT_TINY_E_UNSUPPORTED.
 *
 * Noise: counter-based splitmix64 + Box-Muller, the exact scheme of
 * nano_dsp._Synth._white (seed 7 by default), so the C output tracks the
 * numpy output sample for sample (to float32 rounding).
 */
#ifndef SNT_TINY_H
#define SNT_TINY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SNT_TINY_SAMPLE_RATE 24000
#define SNT_TINY_HOP 256          /* samples per control frame            */
#define SNT_TINY_N_OUT 66         /* controls per frame                   */
#define SNT_TINY_N_HARM 80        /* harmonics / theta constants          */
#define SNT_TINY_MAX_BLOCKS 8     /* per stage (token / frame)            */
#define SNT_TINY_DEFAULT_SEED 7u
#define SNT_TINY_DEFAULT_MAX_FRAMES 5625      /* 60 s of audio            */
#define SNT_TINY_MAX_FRAMES_LIMIT 8000000     /* (T-1)*256 fits an int    */
#define SNT_TINY_MAX_CHUNK 65536              /* PCM samples per callback */

/* Error codes: 0 is success, every failure is a distinct negative value. */
enum {
    SNT_TINY_OK = 0,
    SNT_TINY_E_ARG = -1,          /* NULL pointer or invalid argument       */
    SNT_TINY_E_MAGIC = -2,        /* not a tiny blob ("SNT1")              */
    SNT_TINY_E_VERSION = -3,      /* unsupported version / header size     */
    SNT_TINY_E_HEADER = -4,       /* inconsistent dimensions in the header */
    SNT_TINY_E_SIZE = -5,         /* blob truncated / size mismatch        */
    SNT_TINY_E_WEIGHTS = -6,      /* non-finite weight or theta            */
    SNT_TINY_E_UNSUPPORTED = -7,  /* valid blob, feature not implemented   */
    SNT_TINY_E_IDS = -8,          /* empty sequence or id out of range     */
    SNT_TINY_E_ARENA = -9,        /* arena too small or misaligned         */
    SNT_TINY_E_FRAMES = -10,      /* fewer than 2 frames                   */
    SNT_TINY_E_TOO_LONG = -11,    /* more frames than params.max_frames    */
    SNT_TINY_E_NONFINITE = -12,   /* a non-finite value inside the network */
    SNT_TINY_E_ABORTED = -13,     /* the PCM/control callback asked to stop */
    SNT_TINY_E_PARAM = -14        /* bad length_scale / chunk / max_frames */
};

/* Parsed view of a blob. Fill it with snt_tiny_load(); treat as read-only.
 * It only points into the blob, so the blob must outlive it. */
typedef struct {
    uint32_t dw_w, dw_b, n_w, n_b, p1_w, p1_b, p2_w, p2_b, gamma; /* f16 idx */
} snt_tiny_block;

typedef struct {
    const uint8_t *blob;
    size_t blob_bytes;
    const uint8_t *theta;         /* 80 little-endian float32              */
    const uint8_t *w16;           /* n_weights little-endian float16       */
    uint32_t n_weights;
    int vocab, e, d, n_tok, n_frm, kern, mult;
    int harm_bands, noise_bands, noise_fft;
    int minphase, mp_noclamp;
    uint32_t emb, proj_w, proj_b, dur_w, dur_b, pos_w, pos_b, head_w, head_b;
    snt_tiny_block tok[SNT_TINY_MAX_BLOCKS];
    snt_tiny_block frm[SNT_TINY_MAX_BLOCKS];
} snt_tiny_model;

/* Per-call settings. Start from snt_tiny_default_params(); every field is
 * validated (no silent defaults for out-of-range values). */
typedef struct {
    float length_scale;   /* > 0, finite; 1.0 = the voice's own rate    */
    uint64_t noise_seed;  /* 7 reproduces the reference fixtures        */
    int max_frames;       /* 2 .. SNT_TINY_MAX_FRAMES_LIMIT; durations
                             summing past this fail with E_TOO_LONG     */
    int chunk_samples;    /* PCM samples per callback, 1 .. MAX_CHUNK;
                             the final chunk may be shorter            */
    /* Optional taps (NULL to skip), for tests and diagnostics: */
    int32_t *dur_out;     /* n_ids frame counts                         */
    float *logd_out;      /* n_ids log-duration head outputs            */
    /* Called once per frame, in order, with the 66 controls (float32)
     * before they are synthesized. Return non-zero to abort. */
    int (*ctl_cb)(int frame, const float *ctl, void *user);
    void *ctl_user;
} snt_tiny_params;

typedef struct {
    int n_ids;
    int frames;           /* T                                          */
    int samples;          /* PCM samples delivered, == (T - 1) * 256    */
    int callbacks;        /* PCM callback invocations                   */
    size_t arena_peak;    /* bytes of the arena actually used           */
} snt_tiny_stats;

/* PCM sink: n float samples (24 kHz mono, roughly [-1, 1]). The pointer is
 * only valid during the call. Return non-zero to abort synthesis. */
typedef int (*snt_tiny_pcm_cb)(const float *pcm, int n, void *user);

/* Validate a blob and bind a model view to it (header, dimensions, exact
 * size, the weight layout, and that every weight and theta is finite). */
int snt_tiny_load(snt_tiny_model *m, const void *blob, size_t blob_bytes);

void snt_tiny_default_params(snt_tiny_params *p);

/* Exact arena bytes snt_tiny_synthesize() needs for up to max_ids phonemes
 * and the given PCM chunk size. The frame count does not enter: RAM is
 * bounded independently of utterance length. */
int snt_tiny_arena_bytes(const snt_tiny_model *m, int max_ids,
                         int chunk_samples, size_t *bytes_out);

/* Synthesize one utterance. The arena must be 8-byte aligned (16 is
 * recommended) and at least snt_tiny_arena_bytes(m, n_ids, chunk). Blocks
 * until done; PCM arrives through cb as it is produced. */
int snt_tiny_synthesize(const snt_tiny_model *m, const snt_tiny_params *p,
                        void *arena, size_t arena_bytes,
                        const int32_t *ids, int n_ids,
                        snt_tiny_pcm_cb cb, void *user,
                        snt_tiny_stats *stats_out);

/* The synth alone: controls [T, 66] row-major float32 -> PCM through cb.
 * Same streaming code path as snt_tiny_synthesize(); exposed so tests can
 * separate synth error from network error. Arena: snt_tiny_arena_bytes(m,
 * 1, chunk) suffices. p->dur_out / logd_out are ignored. */
int snt_tiny_render_controls(const snt_tiny_model *m,
                             const snt_tiny_params *p,
                             void *arena, size_t arena_bytes,
                             const float *ctl, int frames,
                             snt_tiny_pcm_cb cb, void *user,
                             snt_tiny_stats *stats_out);

/* Static, human-readable description of an error code. */
const char *snt_tiny_strerror(int rc);

/* Exposed for the test: in-place real FFT helpers (n = 512 or 1024).
 * Packed spectrum layout: buf[0] = Re X0, buf[1] = Re X[n/2], then
 * buf[2k], buf[2k+1] = Re, Im X[k] for 1 <= k < n/2. rfft is unnormalized;
 * irfft includes 1/n (numpy's conventions). Return 0 or E_ARG. */
int snt_tiny_rfft(float *buf, int n);
int snt_tiny_irfft(float *buf, int n);

/* Exposed for the test: one complex standard-normal noise value of
 * nano_dsp._Synth._white (seed, frame, slot), in float32. */
void snt_tiny_white(uint64_t seed, uint64_t frame, uint64_t slot,
                    float *re, float *im);

#ifdef __cplusplus
}
#endif
#endif
