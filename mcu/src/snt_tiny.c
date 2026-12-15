/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Ampixa
 *
 * The sanoTTS inference runtime is MIT; see LICENSE.MIT for the exact file
 * list and why the split is sound. The repository as a whole is GPL-3.0,
 * because the grapheme-to-phoneme layer embeds espeak-ng. This file does not.
 */
/* snt_tiny.c -- the "tiny" voice runtime. See snt_tiny.h for the API, the
 * memory budget and the precision notes.
 *
 * The specification is the Python reference: pypkg/sanotts/nano_tiny.py
 * (network, blob layout) and pypkg/sanotts/nano_dsp.py (render_controls,
 * _Synth.frame_params / tables / _white, _OLA, _harm_from_tables,
 * _minimum_phase, _band_interp_matrix). Names in comments refer to it.
 *
 * Streaming structure
 * -------------------
 *  1. Token stage over the whole sentence (N rows of d floats, in place):
 *     embedding -> proj -> n_tok blocks -> durations.
 *  2. Frame stage, one frame at a time: the level-0 row of frame t is its
 *     token state plus the position features; each of the n_frm blocks is a
 *     zero-padded depthwise conv of width kern, so level l+1 row t needs
 *     level l rows t-kern/2 .. t+kern/2. Every level keeps a ring of kern
 *     rows; the highest level that can advance always advances first, which
 *     guarantees no ring row is overwritten before its last consumer ran.
 *  3. Synth, one frame at a time: a frame's controls give its f0, 80
 *     harmonic amplitudes and phases (-> a 1024-point wavetable, by one
 *     inverse FFT) and its windowed noise frame (one inverse FFT of
 *     noise_fft points), which is overlap-added. Output block b (256
 *     samples) needs the wavetables of frames b and b+1 and every noise
 *     frame overlapping it, i.e. frames up to b + noise_fft/512.
 */
#include "snt_tiny.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define HDR_BYTES 64u
#define THETA_BYTES (4u * SNT_TINY_N_HARM)
#define TABLE 1024               /* wavetable points per period           */
#define TABW (TABLE + 3)         /* + 1 wrap sample before, 2 after       */
#define MP_FFT 1024              /* minimum-phase FFT size (nano_dsp.N_FFT) */
#define MP_BINS (MP_FFT / 2 + 1)
#define MAX_KERN 31
#define MAX_DIM 1024
#define MAX_MULT 16
#define ALIGN 16u

/* sin(2 pi m / 1024), m = 0..256, rounded to float32 (generated with Python:
 * struct.unpack('<f', struct.pack('<f', math.sin(2*math.pi*m/1024)))).
 * Every FFT twiddle and the Hann window are read from this one table, so
 * results do not depend on the platform's sinf/cosf. */
static const float k_qsin[257] = {
    0.0f, 0.00613588467f, 0.0122715384f, 0.0184067301f, 0.024541229f, 0.030674804f,
    0.0368072242f, 0.0429382585f, 0.0490676761f, 0.0551952459f, 0.061320737f, 0.0674439222f,
    0.0735645667f, 0.0796824396f, 0.0857973099f, 0.0919089541f, 0.0980171412f, 0.104121633f,
    0.110222206f, 0.116318628f, 0.122410677f, 0.128498107f, 0.134580702f, 0.140658244f,
    0.146730468f, 0.152797192f, 0.15885815f, 0.164913118f, 0.170961887f, 0.177004218f,
    0.183039889f, 0.18906866f, 0.195090324f, 0.201104641f, 0.207111374f, 0.213110313f,
    0.219101235f, 0.225083917f, 0.231058106f, 0.237023607f, 0.242980182f, 0.248927608f,
    0.254865646f, 0.260794103f, 0.266712755f, 0.272621363f, 0.27851969f, 0.284407526f,
    0.290284663f, 0.296150893f, 0.302005947f, 0.307849646f, 0.313681751f, 0.319502026f,
    0.32531029f, 0.331106305f, 0.336889863f, 0.342660725f, 0.348418683f, 0.354163527f,
    0.359895051f, 0.365612984f, 0.371317208f, 0.377007425f, 0.382683426f, 0.388345033f,
    0.393992037f, 0.399624199f, 0.405241311f, 0.410843164f, 0.416429549f, 0.422000259f,
    0.427555084f, 0.433093816f, 0.438616246f, 0.444122136f, 0.449611336f, 0.455083579f,
    0.460538715f, 0.465976506f, 0.471396744f, 0.47679922f, 0.482183784f, 0.487550169f,
    0.492898196f, 0.498227656f, 0.50353837f, 0.50883013f, 0.514102757f, 0.519356012f,
    0.524589658f, 0.529803634f, 0.534997642f, 0.540171444f, 0.545324981f, 0.550457954f,
    0.555570245f, 0.560661554f, 0.565731823f, 0.570780754f, 0.575808167f, 0.580813944f,
    0.585797846f, 0.590759695f, 0.59569931f, 0.600616455f, 0.605511069f, 0.610382795f,
    0.615231574f, 0.620057225f, 0.624859512f, 0.629638255f, 0.634393275f, 0.639124453f,
    0.643831551f, 0.64851439f, 0.653172851f, 0.657806695f, 0.662415802f, 0.666999936f,
    0.671558976f, 0.676092684f, 0.680601001f, 0.685083687f, 0.689540565f, 0.693971455f,
    0.698376238f, 0.702754736f, 0.707106769f, 0.711432219f, 0.715730846f, 0.720002532f,
    0.724247098f, 0.728464365f, 0.732654274f, 0.736816585f, 0.740951121f, 0.745057762f,
    0.749136388f, 0.753186822f, 0.757208824f, 0.761202395f, 0.765167236f, 0.769103348f,
    0.773010433f, 0.77688849f, 0.780737221f, 0.784556568f, 0.78834641f, 0.792106569f,
    0.795836926f, 0.799537241f, 0.803207517f, 0.806847572f, 0.81045717f, 0.81403631f,
    0.817584813f, 0.8211025f, 0.824589312f, 0.82804507f, 0.831469595f, 0.834862888f,
    0.838224709f, 0.841554999f, 0.84485358f, 0.848120332f, 0.851355195f, 0.854557991f,
    0.857728601f, 0.860866964f, 0.863972843f, 0.867046237f, 0.870086968f, 0.873094976f,
    0.876070082f, 0.879012227f, 0.881921291f, 0.884797096f, 0.887639642f, 0.890448749f,
    0.893224299f, 0.895966232f, 0.898674488f, 0.901348829f, 0.903989315f, 0.906595707f,
    0.909168005f, 0.91170603f, 0.914209783f, 0.916679084f, 0.919113874f, 0.921514034f,
    0.923879504f, 0.926210225f, 0.928506076f, 0.93076694f, 0.932992816f, 0.935183525f,
    0.937339008f, 0.939459205f, 0.941544056f, 0.943593442f, 0.945607305f, 0.947585583f,
    0.949528158f, 0.95143503f, 0.953306019f, 0.955141187f, 0.956940353f, 0.958703458f,
    0.960430503f, 0.962121427f, 0.963776052f, 0.965394437f, 0.966976464f, 0.968522072f,
    0.970031261f, 0.971503913f, 0.972939968f, 0.974339366f, 0.975702107f, 0.977028131f,
    0.97831738f, 0.979569793f, 0.980785251f, 0.981963873f, 0.983105481f, 0.984210074f,
    0.985277653f, 0.986308098f, 0.987301409f, 0.988257587f, 0.989176512f, 0.990058184f,
    0.990902662f, 0.991709769f, 0.992479563f, 0.993211925f, 0.993906975f, 0.994564593f,
    0.99518472f, 0.995767415f, 0.996312618f, 0.996820271f, 0.997290432f, 0.997723043f,
    0.998118103f, 0.998475552f, 0.99879545f, 0.999077737f, 0.999322355f, 0.999529421f,
    0.999698818f, 0.999830604f, 0.999924719f, 0.999981165f, 1.0f
};

/* ---- little-endian blob readers (no alignment or endianness assumed) --- */

static uint32_t rd_u16(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* IEEE binary16 -> binary32, exact for every finite input (load() rejects
 * inf/NaN). Subnormals are scaled in float, so this does not depend on the
 * FPU's denormal handling. */
static float h2f(uint32_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t ex = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    if (ex == 0u) {
        float v = (float)man * (1.0f / 16777216.0f); /* man * 2^-24 */
        return sign ? -v : v;
    }
    return bits_to_f32(sign | ((ex + 112u) << 23) | (man << 13));
}

static float wt(const snt_tiny_model *m, uint32_t i) {
    const uint8_t *p = m->w16 + 2u * (size_t)i;
    return h2f(rd_u16(p));
}

static float theta(const snt_tiny_model *m, int k) {
    return bits_to_f32(rd_u32(m->theta + 4 * k));
}

/* ---- error strings ------------------------------------------------------ */

const char *snt_tiny_strerror(int rc) {
    switch (rc) {
    case SNT_TINY_OK: return "ok";
    case SNT_TINY_E_ARG: return "invalid argument (NULL pointer or bad count)";
    case SNT_TINY_E_MAGIC: return "not a tiny voice blob (bad magic)";
    case SNT_TINY_E_VERSION: return "unsupported tiny blob version or header size";
    case SNT_TINY_E_HEADER: return "inconsistent dimensions in the tiny blob header";
    case SNT_TINY_E_SIZE: return "tiny blob is truncated or has the wrong size";
    case SNT_TINY_E_WEIGHTS: return "tiny blob holds non-finite weights";
    case SNT_TINY_E_UNSUPPORTED: return "tiny blob uses a feature this runtime does not implement";
    case SNT_TINY_E_IDS: return "empty phoneme id sequence or id out of range";
    case SNT_TINY_E_ARENA: return "arena too small or not 8-byte aligned";
    case SNT_TINY_E_FRAMES: return "utterance has fewer than 2 frames";
    case SNT_TINY_E_TOO_LONG: return "utterance exceeds max_frames";
    case SNT_TINY_E_NONFINITE: return "non-finite value inside the network or synth";
    case SNT_TINY_E_ABORTED: return "aborted by the callback";
    case SNT_TINY_E_PARAM: return "invalid parameter (length_scale, chunk_samples or max_frames)";
    default: return "unknown error";
    }
}

/* ---- blob parsing --------------------------------------------------------- */

typedef struct {
    uint64_t pos, total;
    int overflow;
} cursor;

static uint32_t take(cursor *c, uint64_t n) {
    uint32_t at = (uint32_t)c->pos;
    if (n > c->total || c->pos > c->total - n) {
        c->overflow = 1;
        return 0;
    }
    c->pos += n;
    return at;
}

static void take_block(cursor *c, const snt_tiny_model *m, snt_tiny_block *b) {
    uint64_t d = (uint64_t)m->d, dm = (uint64_t)m->d * (uint64_t)m->mult;
    b->dw_w = take(c, d * (uint64_t)m->kern);
    b->dw_b = take(c, d);
    b->n_w = take(c, d);
    b->n_b = take(c, d);
    b->p1_w = take(c, dm * d);
    b->p1_b = take(c, dm);
    b->p2_w = take(c, d * dm);
    b->p2_b = take(c, d);
    b->gamma = take(c, d);
}

int snt_tiny_load(snt_tiny_model *m, const void *blob, size_t blob_bytes) {
    const uint8_t *b = (const uint8_t *)blob;
    uint32_t flags, n_out, i;
    uint64_t expect;
    cursor c;
    int k;

    if (m == NULL || blob == NULL) return SNT_TINY_E_ARG;
    memset(m, 0, sizeof *m);
    /* The per-frame phase derivation needs a 64-bit double (AVR's is 32-bit).
     * Refuse explicitly instead of drifting quietly. */
    if (DBL_MANT_DIG < 53) return SNT_TINY_E_UNSUPPORTED;
    if (blob_bytes < 4 || memcmp(b, "SNT1", 4) != 0) return SNT_TINY_E_MAGIC;
    if (blob_bytes < HDR_BYTES + THETA_BYTES) return SNT_TINY_E_SIZE;
    if (rd_u16(b + 4) != 1u || rd_u16(b + 6) != HDR_BYTES) return SNT_TINY_E_VERSION;

    m->vocab = (int)rd_u16(b + 8);
    m->e = (int)rd_u16(b + 10);
    m->d = (int)rd_u16(b + 12);
    m->n_tok = (int)rd_u16(b + 14);
    m->n_frm = (int)rd_u16(b + 16);
    m->kern = (int)rd_u16(b + 18);
    m->mult = (int)rd_u16(b + 20);
    n_out = rd_u16(b + 22);
    m->harm_bands = (int)rd_u16(b + 24);
    m->noise_bands = (int)rd_u16(b + 26);
    m->noise_fft = (int)rd_u16(b + 28);
    flags = rd_u16(b + 30);
    m->n_weights = rd_u32(b + 32);

    if (n_out != SNT_TINY_N_OUT || m->harm_bands + m->noise_bands + 2 != SNT_TINY_N_OUT)
        return SNT_TINY_E_HEADER;
    if (m->kern % 2 != 1 || m->vocab < 1 || m->e < 1 || m->d < 1 || m->kern < 1 || m->mult < 1)
        return SNT_TINY_E_HEADER;
    /* linear band interpolation reads bands lo and lo+1 */
    if (m->harm_bands < 2 || m->noise_bands < 2) return SNT_TINY_E_HEADER;

    expect = (uint64_t)HDR_BYTES + THETA_BYTES + 2u * (uint64_t)m->n_weights;
    if ((uint64_t)blob_bytes != expect) return SNT_TINY_E_SIZE;

    /* valid per the format, but beyond what this runtime sizes for */
    if (m->n_tok > SNT_TINY_MAX_BLOCKS || m->n_frm > SNT_TINY_MAX_BLOCKS) return SNT_TINY_E_UNSUPPORTED;
    if (m->kern > MAX_KERN || m->d > MAX_DIM || m->e > MAX_DIM || m->mult > MAX_MULT)
        return SNT_TINY_E_UNSUPPORTED;
    if (flags & ~3u) return SNT_TINY_E_UNSUPPORTED;
    if (m->noise_fft != 512 && m->noise_fft != 1024) return SNT_TINY_E_UNSUPPORTED;
    m->minphase = (flags & 1u) != 0;
    m->mp_noclamp = (flags & 2u) != 0;

    m->blob = b;
    m->blob_bytes = blob_bytes;
    m->theta = b + HDR_BYTES;
    m->w16 = b + HDR_BYTES + THETA_BYTES;

    /* weight layout: parse_blob()'s take() order */
    c.pos = 0;
    c.total = m->n_weights;
    c.overflow = 0;
    m->emb = take(&c, (uint64_t)m->vocab * (uint64_t)m->e);
    m->proj_w = take(&c, (uint64_t)m->d * (uint64_t)m->e);
    m->proj_b = take(&c, (uint64_t)m->d);
    for (k = 0; k < m->n_tok; k++) take_block(&c, m, &m->tok[k]);
    m->dur_w = take(&c, (uint64_t)m->d);
    m->dur_b = take(&c, 1);
    m->pos_w = take(&c, (uint64_t)m->d * 3u);
    m->pos_b = take(&c, (uint64_t)m->d);
    for (k = 0; k < m->n_frm; k++) take_block(&c, m, &m->frm[k]);
    m->head_w = take(&c, (uint64_t)SNT_TINY_N_OUT * (uint64_t)m->d);
    m->head_b = take(&c, SNT_TINY_N_OUT);
    if (c.overflow || c.pos != c.total) {
        memset(m, 0, sizeof *m);
        return SNT_TINY_E_HEADER; /* weights end early, or unused weights */
    }

    for (k = 0; k < SNT_TINY_N_HARM; k++) {
        float v = theta(m, k);
        if (!isfinite(v)) {
            memset(m, 0, sizeof *m);
            return SNT_TINY_E_WEIGHTS;
        }
    }
    for (i = 0; i < m->n_weights; i++) {
        if ((rd_u16(m->w16 + 2u * (size_t)i) & 0x7c00u) == 0x7c00u) { /* inf / NaN */
            memset(m, 0, sizeof *m);
            return SNT_TINY_E_WEIGHTS;
        }
    }
    return SNT_TINY_OK;
}

void snt_tiny_default_params(snt_tiny_params *p) {
    if (p == NULL) return;
    memset(p, 0, sizeof *p);
    p->length_scale = 1.0f;
    p->noise_seed = SNT_TINY_DEFAULT_SEED;
    p->max_frames = SNT_TINY_DEFAULT_MAX_FRAMES;
    p->chunk_samples = SNT_TINY_HOP;
}

static int check_params(const snt_tiny_params *p) {
    if (!isfinite(p->length_scale) || !(p->length_scale > 0.0f)) return SNT_TINY_E_PARAM;
    if (p->max_frames < 2 || p->max_frames > SNT_TINY_MAX_FRAMES_LIMIT) return SNT_TINY_E_PARAM;
    if (p->chunk_samples < 1 || p->chunk_samples > SNT_TINY_MAX_CHUNK) return SNT_TINY_E_PARAM;
    return SNT_TINY_OK;
}

/* ---- arena layout (one function sizes it and carves it) ------------------ */

typedef struct {
    size_t tok_x, dur, tok_ring, y, h, o, lv, ctl;      /* network */
    size_t fft, tab, f0, amp, th, acc, win, hpos, npos, chunk; /* synth */
    size_t total;
} layout;

static int carve(size_t *off, uint64_t count, uint64_t elem, size_t *at) {
    uint64_t start = ((uint64_t)*off + (ALIGN - 1u)) & ~(uint64_t)(ALIGN - 1u);
    uint64_t bytes = count * elem; /* count < 2^43, elem <= 8: no overflow */
    if ((uint64_t)(size_t)(start + bytes) != start + bytes) return SNT_TINY_E_ARENA;
    *at = (size_t)start;
    *off = (size_t)(start + bytes);
    return SNT_TINY_OK;
}

static int plan(const snt_tiny_model *m, int n_ids, int chunk, layout *L) {
    size_t off = 0;
    uint64_t d = (uint64_t)m->d, half = (uint64_t)(m->kern / 2);
    uint64_t nfft = (uint64_t)m->noise_fft, r = nfft / 512u + 1u;
    int rc = 0;
    rc |= carve(&off, (uint64_t)n_ids * d, 4, &L->tok_x);
    rc |= carve(&off, (uint64_t)n_ids, 4, &L->dur);
    rc |= carve(&off, half * d, 4, &L->tok_ring);
    rc |= carve(&off, d, 4, &L->y);
    rc |= carve(&off, d * (uint64_t)m->mult, 4, &L->h);
    rc |= carve(&off, d, 4, &L->o);
    rc |= carve(&off, (uint64_t)(m->n_frm + 1) * (uint64_t)m->kern * d, 4, &L->lv);
    rc |= carve(&off, SNT_TINY_N_OUT, 4, &L->ctl);
    rc |= carve(&off, MP_FFT, 4, &L->fft); /* >= noise_fft */
    rc |= carve(&off, r * TABW, 4, &L->tab);
    rc |= carve(&off, r, 4, &L->f0);
    rc |= carve(&off, SNT_TINY_N_HARM, 4, &L->amp);
    rc |= carve(&off, SNT_TINY_N_HARM, 4, &L->th);
    rc |= carve(&off, nfft, 4, &L->acc);
    rc |= carve(&off, nfft, 4, &L->win);
    rc |= carve(&off, m->minphase ? MP_BINS : 0u, 4, &L->hpos);
    rc |= carve(&off, nfft / 2u + 1u, 4, &L->npos);
    rc |= carve(&off, (uint64_t)chunk, 4, &L->chunk);
    L->total = off;
    return rc ? SNT_TINY_E_ARENA : SNT_TINY_OK;
}

int snt_tiny_arena_bytes(const snt_tiny_model *m, int max_ids, int chunk_samples,
                         size_t *bytes_out) {
    layout L;
    int rc;
    if (m == NULL || bytes_out == NULL || m->blob == NULL) return SNT_TINY_E_ARG;
    if (max_ids < 1) return SNT_TINY_E_IDS;
    if (chunk_samples < 1 || chunk_samples > SNT_TINY_MAX_CHUNK) return SNT_TINY_E_PARAM;
    rc = plan(m, max_ids, chunk_samples, &L);
    if (rc != SNT_TINY_OK) return rc;
    *bytes_out = L.total;
    return SNT_TINY_OK;
}

/* ---- real FFT (radix-2, n = 512 or 1024, twiddles from k_qsin) ------------- */

/* cos and sin of 2 pi m / 1024 */
static void tw1024(unsigned m, float *c, float *s) {
    unsigned q = (m >> 8) & 3u, r = m & 255u;
    switch (q) {
    case 0: *c = k_qsin[256 - r]; *s = k_qsin[r]; break;
    case 1: *c = -k_qsin[r]; *s = k_qsin[256 - r]; break;
    case 2: *c = -k_qsin[256 - r]; *s = -k_qsin[r]; break;
    default: *c = k_qsin[r]; *s = -k_qsin[256 - r]; break;
    }
}

/* In-place complex FFT of M <= 512 interleaved points; unnormalized.
 * Forward uses e^{-2 pi i k n / M}, inverse e^{+...}. */
static void cfft(float *z, unsigned M, int inverse) {
    unsigned i, j = 0, len;
    for (i = 1; i < M; i++) {
        unsigned bit = M >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = z[2 * i], ti = z[2 * i + 1];
            z[2 * i] = z[2 * j];
            z[2 * i + 1] = z[2 * j + 1];
            z[2 * j] = tr;
            z[2 * j + 1] = ti;
        }
    }
    for (len = 2; len <= M; len <<= 1) {
        unsigned half = len >> 1, stride = 1024u / len, k, s;
        for (k = 0; k < half; k++) {
            float wr, wi;
            tw1024(k * stride, &wr, &wi);
            if (!inverse) wi = -wi;
            for (s = k; s < M; s += len) {
                float *a = z + 2 * s, *b = z + 2 * (s + half);
                float tr = wr * b[0] - wi * b[1];
                float ti = wr * b[1] + wi * b[0];
                b[0] = a[0] - tr;
                b[1] = a[1] - ti;
                a[0] += tr;
                a[1] += ti;
            }
        }
    }
}

int snt_tiny_rfft(float *x, int n) {
    unsigned M, k, step;
    float z0r, z0i;
    if (x == NULL || (n != 512 && n != 1024)) return SNT_TINY_E_ARG;
    M = (unsigned)n / 2u;
    step = 1024u / (unsigned)n;
    cfft(x, M, 0);
    z0r = x[0];
    z0i = x[1];
    x[0] = z0r + z0i; /* X[0]   */
    x[1] = z0r - z0i; /* X[n/2] */
    for (k = 1; k <= M / 2; k++) {
        unsigned mk = M - k;
        float ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * mk], bi = x[2 * mk + 1];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi);  /* E = (Zk + conj Zmk)/2 */
        float dr = 0.5f * (ar - br), di = 0.5f * (ai + bi);  /* D = (Zk - conj Zmk)/2 */
        float or_ = di, oi = -dr;                            /* O = D / i             */
        float wr, wi, tr, ti;
        tw1024(k * step, &wr, &wi);
        wi = -wi;                                            /* W = e^{-2 pi i k/n}   */
        tr = wr * or_ - wi * oi;
        ti = wr * oi + wi * or_;
        x[2 * k] = er + tr;       /* X[k]   = E + W O        */
        x[2 * k + 1] = ei + ti;
        x[2 * mk] = er - tr;      /* X[M-k] = conj(E - W O)  */
        x[2 * mk + 1] = -(ei - ti);
    }
    return SNT_TINY_OK;
}

int snt_tiny_irfft(float *x, int n) {
    unsigned M, k, step;
    float x0, xn, inv;
    if (x == NULL || (n != 512 && n != 1024)) return SNT_TINY_E_ARG;
    M = (unsigned)n / 2u;
    step = 1024u / (unsigned)n;
    x0 = x[0];
    xn = x[1];
    x[0] = 0.5f * (x0 + xn); /* Z0 = E0 + i O0 */
    x[1] = 0.5f * (x0 - xn);
    for (k = 1; k <= M / 2; k++) {
        unsigned mk = M - k;
        float ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * mk], bi = x[2 * mk + 1];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi); /* E = (Xk + conj Xmk)/2 */
        float dr = 0.5f * (ar - br), di = 0.5f * (ai + bi); /* D = (Xk - conj Xmk)/2 */
        float wr, wi, or_, oi;
        tw1024(k * step, &wr, &wi);                         /* conj(W) = e^{+2 pi i k/n} */
        or_ = wr * dr - wi * di;                            /* O = conj(W) D */
        oi = wr * di + wi * dr;
        x[2 * k] = er - oi;        /* Zk   = E + i O             */
        x[2 * k + 1] = ei + or_;
        x[2 * mk] = er + oi;       /* Zmk  = conj(E) + i conj(O) */
        x[2 * mk + 1] = -ei + or_;
    }
    cfft(x, M, 1);
    inv = 1.0f / (float)M;
    for (k = 0; k < (unsigned)n; k++) x[k] *= inv;
    return SNT_TINY_OK;
}

/* ---- counter-based noise (nano_dsp._Synth._white) ------------------------- */

static uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void snt_tiny_white(uint64_t seed, uint64_t frame, uint64_t slot, float *re, float *im) {
    const float two_m53 = 1.0f / 9007199254740992.0f; /* 2^-53, exact */
    uint64_t key = (seed * 0x9E3779B97F4A7C15ull) ^ (frame << 20) ^ slot;
    uint64_t a = splitmix64(key) >> 11;                        /* u1 = a * 2^-53 */
    uint64_t b = splitmix64(key ^ 0xD1B54A32D192ED03ull) >> 11; /* u2 = b * 2^-53 */
    float r, ang;
    /* r = sqrt(-2 log(1 - u1)), keeping float32 relative accuracy at both ends:
     * log1p(-u1) for u1 < 1/2; for u1 >= 1/2 the integer 2^53 - a is 1 - u1
     * exactly, rounded once to float. */
    if (a < (1ull << 52)) {
        r = sqrtf(-2.0f * log1pf(-(float)a * two_m53));
    } else {
        r = sqrtf(-2.0f * logf((float)((1ull << 53) - a) * two_m53));
    }
    ang = 6.28318530717958647692f * ((float)(b >> 29) * (1.0f / 16777216.0f)); /* top 24 bits */
    if (re) *re = r * cosf(ang);
    if (im) *im = r * sinf(ang);
}

/* ---- network --------------------------------------------------------------- */

static float gelu(float x) { /* exact erf form (torch default) */
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

/* One block for one output row (nano_tiny._block): depthwise conv over the
 * kern taps (NULL = zero padding), LayerNorm, Linear -> GELU -> Linear, then
 * out = res + gamma * y. out may alias res or o; it must not alias a tap
 * other than res. */
static void block_row(const snt_tiny_model *m, const snt_tiny_block *b, const float *const *taps,
                      const float *res, float *out, float *y, float *h, float *o) {
    const int d = m->d, k = m->kern, dm = m->d * m->mult;
    int c, j, r;
    float mu = 0.0f, var = 0.0f, inv;
    for (c = 0; c < d; c++) {
        float acc = 0.0f;
        for (j = 0; j < k; j++)
            if (taps[j] != NULL) acc += taps[j][c] * wt(m, b->dw_w + (uint32_t)(c * k + j));
        y[c] = acc + wt(m, b->dw_b + (uint32_t)c);
        mu += y[c];
    }
    mu /= (float)d;
    for (c = 0; c < d; c++) {
        float t = y[c] - mu;
        var += t * t;
    }
    var /= (float)d;
    inv = 1.0f / sqrtf(var + 1e-5f);
    for (c = 0; c < d; c++)
        y[c] = (y[c] - mu) * inv * wt(m, b->n_w + (uint32_t)c) + wt(m, b->n_b + (uint32_t)c);
    for (r = 0; r < dm; r++) {
        uint32_t row = b->p1_w + (uint32_t)(r * d);
        float acc = wt(m, b->p1_b + (uint32_t)r);
        for (c = 0; c < d; c++) acc += wt(m, row + (uint32_t)c) * y[c];
        h[r] = gelu(acc);
    }
    for (c = 0; c < d; c++) {
        uint32_t row = b->p2_w + (uint32_t)(c * dm);
        float acc = wt(m, b->p2_b + (uint32_t)c);
        for (r = 0; r < dm; r++) acc += wt(m, row + (uint32_t)r) * h[r];
        o[c] = acc;
    }
    for (c = 0; c < d; c++) out[c] = res[c] + wt(m, b->gamma + (uint32_t)c) * o[c];
}

static int all_finite(const float *v, size_t n) {
    size_t i;
    for (i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* round half to even (numpy.round), for |v| < 2^23 */
static float round_half_even(float v) {
    float r = floorf(v), diff = v - r;
    if (diff > 0.5f) return r + 1.0f;
    if (diff == 0.5f && fmodf(r, 2.0f) != 0.0f) return r + 1.0f;
    return r;
}

/* Token stage: ids -> token states x [n, d] (in place) and durations.
 * Returns the frame count T (>= 1) or a negative error. */
static long token_stage(const snt_tiny_model *m, const snt_tiny_params *p, const int32_t *ids, int n,
                        float *x, int32_t *dur, float *ring, float *y, float *h, float *o) {
    const int d = m->d, k = m->kern, half = m->kern / 2;
    const float *taps[MAX_KERN];
    long total = 0;
    int t, c, i, j, blk;

    for (t = 0; t < n; t++) {
        float *xt = x + (size_t)t * (size_t)d;
        uint32_t er = m->emb + (uint32_t)ids[t] * (uint32_t)m->e;
        for (c = 0; c < d; c++) {
            uint32_t row = m->proj_w + (uint32_t)(c * m->e);
            float acc = wt(m, m->proj_b + (uint32_t)c);
            for (i = 0; i < m->e; i++) acc += wt(m, row + (uint32_t)i) * wt(m, er + (uint32_t)i);
            xt[c] = acc;
        }
    }
    for (blk = 0; blk < m->n_tok; blk++) {
        for (t = 0; t < n; t++) {
            float *xt = x + (size_t)t * (size_t)d;
            for (j = 0; j < k; j++) {
                int r = t - half + j;
                if (r < 0 || r >= n) taps[j] = NULL;
                else if (r < t) taps[j] = ring + (size_t)(r % half) * (size_t)d; /* original row */
                else taps[j] = x + (size_t)r * (size_t)d;                       /* not yet updated */
            }
            block_row(m, &m->tok[blk], taps, xt, o, y, h, o);
            /* row t-half is no longer needed: its slot takes row t's original */
            if (half > 0) memcpy(ring + (size_t)(t % half) * (size_t)d, xt, (size_t)d * sizeof(float));
            memcpy(xt, o, (size_t)d * sizeof(float));
        }
    }
    if (!all_finite(x, (size_t)n * (size_t)d)) return SNT_TINY_E_NONFINITE;

    for (t = 0; t < n; t++) {
        const float *xt = x + (size_t)t * (size_t)d;
        float logd = wt(m, m->dur_b), v, r;
        for (c = 0; c < d; c++) logd += xt[c] * wt(m, m->dur_w + (uint32_t)c);
        if (p->logd_out) p->logd_out[t] = logd;
        v = expm1f(logd) * p->length_scale;
        if (!isfinite(v)) return SNT_TINY_E_NONFINITE;
        if (v > (float)p->max_frames) return SNT_TINY_E_TOO_LONG;
        r = round_half_even(v);
        dur[t] = r < 1.0f ? 1 : (int32_t)r;
        total += dur[t];
        if (total > p->max_frames) return SNT_TINY_E_TOO_LONG;
        if (p->dur_out) p->dur_out[t] = dur[t];
    }
    return total;
}

/* ---- synth ------------------------------------------------------------------ */

typedef struct {
    const snt_tiny_model *m;
    uint64_t seed;
    int T, P, R, nfft, nnb;
    float *fft, *tab, *f0, *amp, *th, *acc, *win, *hpos, *npos;
    float mel_scale;     /* band position of a frequency: log1p(f/700) * this */
    uint64_t phase;      /* harmonic phase, turns in Q64                       */
    float *chunk;
    int chunk_cap, chunk_n;
    snt_tiny_pcm_cb cb;
    void *user;
    int samples, callbacks;
} synth;

static double mel(double f) { return 2595.0 * log10(1.0 + (f > 0.0 ? f : 0.0) / 700.0); }

/* nano_dsp._interp_bands positions of bin frequencies: clip(mel(f) / mel(fmax)
 * * (bands - 1), 0, bands - 1), derived in double. */
static void band_positions(float *pos, int bins, int n_fft, int bands) {
    const double mmax = mel(SNT_TINY_SAMPLE_RATE / 2.0);
    int i;
    for (i = 0; i < bins; i++) {
        double v = mel((double)i * SNT_TINY_SAMPLE_RATE / (double)n_fft) / mmax * (double)(bands - 1);
        if (v < 0.0) v = 0.0;
        if (v > (double)(bands - 1)) v = (double)(bands - 1);
        pos[i] = (float)v;
    }
}

/* linear interpolation of a band envelope at a precomputed position */
static float band_at(const float *bands, int nb, float pos) {
    int lo = (int)pos;
    float a;
    if (lo > nb - 2) lo = nb - 2;
    a = pos - (float)lo;
    return bands[lo] * (1.0f - a) + bands[lo + 1] * a;
}

static void synth_init(synth *s, const snt_tiny_model *m, const snt_tiny_params *p, int T,
                       unsigned char *base, const layout *L, snt_tiny_pcm_cb cb, void *user) {
    int i;
    memset(s, 0, sizeof *s);
    s->m = m;
    s->seed = p->noise_seed;
    s->T = T;
    s->nfft = m->noise_fft;
    s->nnb = m->noise_fft / 2 + 1;
    s->P = m->noise_fft / 512; /* centre padding (nfft/2) in hops */
    s->R = s->P + 1;           /* wavetables kept: frames b .. b + P */
    s->fft = (float *)(void *)(base + L->fft);
    s->tab = (float *)(void *)(base + L->tab);
    s->f0 = (float *)(void *)(base + L->f0);
    s->amp = (float *)(void *)(base + L->amp);
    s->th = (float *)(void *)(base + L->th);
    s->acc = (float *)(void *)(base + L->acc);
    s->win = (float *)(void *)(base + L->win);
    s->hpos = (float *)(void *)(base + L->hpos);
    s->npos = (float *)(void *)(base + L->npos);
    s->chunk = (float *)(void *)(base + L->chunk);
    s->chunk_cap = p->chunk_samples;
    s->cb = cb;
    s->user = user;
    s->mel_scale = (float)((double)(m->harm_bands - 1) / log(1.0 + (SNT_TINY_SAMPLE_RATE / 2.0) / 700.0));
    for (i = 0; i < s->nfft; i++) { /* periodic Hann: 0.5 - 0.5 cos(2 pi i / nfft) */
        float c, sn;
        tw1024((unsigned)i * (1024u / (unsigned)s->nfft), &c, &sn);
        s->win[i] = 0.5f - 0.5f * c;
        s->acc[i] = 0.0f;
    }
    if (m->minphase) band_positions(s->hpos, MP_BINS, MP_FFT, m->harm_bands);
    band_positions(s->npos, s->nnb, s->nfft, m->noise_bands);
}

static int emit(synth *s, float v) {
    s->chunk[s->chunk_n++] = v;
    if (s->chunk_n == s->chunk_cap) {
        int n = s->chunk_n;
        s->chunk_n = 0;
        s->samples += n;
        s->callbacks++;
        if (s->cb(s->chunk, n, s->user) != 0) return SNT_TINY_E_ABORTED;
    }
    return SNT_TINY_OK;
}

static int flush(synth *s) {
    if (s->chunk_n > 0) {
        int n = s->chunk_n;
        s->chunk_n = 0;
        s->samples += n;
        s->callbacks++;
        if (s->cb(s->chunk, n, s->user) != 0) return SNT_TINY_E_ABORTED;
    }
    return SNT_TINY_OK;
}

/* x in [0, 1] -> Q64 turns (x == 1 wraps to 0) */
static uint64_t turns_q64(double x) {
    double hi, lo;
    uint32_t h32, l32;
    if (!(x >= 0.0) || x >= 1.0) return 0u;
    hi = floor(x * 4294967296.0);
    lo = (x * 4294967296.0 - hi) * 4294967296.0;
    h32 = (uint32_t)hi;                                  /* hi < 2^32 */
    l32 = lo >= 4294967295.0 ? 0xFFFFFFFFu : (uint32_t)lo; /* lo < 2^32 */
    return ((uint64_t)h32 << 32) | (uint64_t)l32;
}

/* Catmull-Rom read of one wavetable row (nano_dsp._harm_from_tables) */
static float cubic(const float *row, unsigned i, float f) {
    float p0 = row[i], p1 = row[i + 1], p2 = row[i + 2], p3 = row[i + 3];
    return p1 + 0.5f * f * (p2 - p0 + f * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 +
                                           f * (3.0f * (p1 - p2) + p3 - p0)));
}

/* Output block b (samples b*256 .. b*256+255): harmonic part from the
 * wavetables of frames b and b+1, plus the 256 final overlap-added noise
 * samples at the front of the accumulator. */
static int emit_block(synth *s, int b) {
    const int M = s->nfft / SNT_TINY_HOP;
    const float *tl = s->tab + (size_t)(b % s->R) * TABW;
    const float *th = s->tab + (size_t)((b + 1) % s->R) * TABW;
    double f_lo = (double)s->f0[b % s->R], f_hi = (double)s->f0[(b + 1) % s->R];
    double base = f_lo / SNT_TINY_SAMPLE_RATE;
    double slope = (f_hi - f_lo) / ((double)SNT_TINY_HOP * SNT_TINY_SAMPLE_RATE);
    uint64_t inc, dinc;
    int j, q, rc;
    /* f0 interpolates linearly over the hop, so the increment of sample j is
     * base + j * slope (turns). Reduced mod 1: exact in modular Q64. */
    inc = turns_q64(base - floor(base));
    dinc = turns_q64(slope - floor(slope));
    for (j = 0; j < SNT_TINY_HOP; j++) {
        uint32_t hi32, idx;
        float fr, a = (float)j * (1.0f / (float)SNT_TINY_HOP), clo, harm, norm = 0.0f, noise;
        s->phase += inc; /* the cumulative sum includes the current sample */
        inc += dinc;
        hi32 = (uint32_t)(s->phase >> 32);
        idx = hi32 >> 22;                                        /* table index 0..1023 */
        fr = (float)(hi32 & 0x3FFFFFu) * (1.0f / 4194304.0f);  /* fraction, 22 bits  */
        clo = cubic(tl, idx, fr);
        harm = clo + (cubic(th, idx, fr) - clo) * a;
        /* sum of squared windows over the frames that exist at this sample */
        for (q = 0; q < M; q++) {
            int f = b + s->P - q;
            if (f >= 0 && f < s->T) {
                float w = s->win[j + SNT_TINY_HOP * q];
                norm += w * w;
            }
        }
        noise = s->acc[j];
        if (norm > 1e-11f) noise /= norm;
        rc = emit(s, harm + noise);
        if (rc != SNT_TINY_OK) return rc;
    }
    return SNT_TINY_OK;
}

/* drop the 256 accumulator samples that are final */
static void ola_pop(synth *s) {
    memmove(s->acc, s->acc + SNT_TINY_HOP, (size_t)(s->nfft - SNT_TINY_HOP) * sizeof(float));
    memset(s->acc + (s->nfft - SNT_TINY_HOP), 0, SNT_TINY_HOP * sizeof(float));
}

/* minimum phase of the harmonic envelope at the 513 bins of a 1024-point
 * FFT (nano_dsp._minimum_phase of bands @ him), left in s->fft packed. */
static void minimum_phase(synth *s, const float *bands) {
    const snt_tiny_model *m = s->m;
    float *x = s->fft;
    int i;
    for (i = 0; i < MP_BINS; i++) {
        float v = band_at(bands, m->harm_bands, s->hpos[i]);
        if (!m->mp_noclamp && v > 4.0f) v = 4.0f; /* clamp of the log envelope */
        if (i == 0) x[0] = v;
        else if (i == MP_BINS - 1) x[1] = v;
        else {
            x[2 * i] = v;
            x[2 * i + 1] = 0.0f;
        }
    }
    snt_tiny_irfft(x, MP_FFT); /* real cepstrum */
    for (i = 1; i < MP_FFT / 2; i++) x[i] *= 2.0f;
    for (i = MP_FFT / 2 + 1; i < MP_FFT; i++) x[i] = 0.0f;
    snt_tiny_rfft(x, MP_FFT); /* phase = imaginary part */
}

static float mp_phase(const float *x, int bin) {
    return (bin <= 0 || bin >= MP_BINS - 1) ? 0.0f : x[2 * bin + 1];
}

/* One control frame t: wavetable, noise frame, and every output block that
 * became final. */
static int synth_frame(synth *s, int t, const float *ctl) {
    const snt_tiny_model *m = s->m;
    const int hb = m->harm_bands, nb = m->noise_bands, slot = t % s->R;
    const float *bands = ctl + 2, *nbands = ctl + 2 + hb;
    float f0 = 200.0f * expf(0.5f * ctl[0]);
    float voiced = 1.0f / (1.0f + expf(-ctl[1]));
    float *row = s->tab + (size_t)slot * TABW, *x = s->fft;
    int k, i, rc;

    if (!isfinite(f0)) return SNT_TINY_E_NONFINITE;
    s->f0[slot] = f0;

    /* harmonic amplitudes (frame_params) */
    for (k = 0; k < SNT_TINY_N_HARM; k++) {
        float kf = f0 * (float)(k + 1), pos, fade;
        pos = log1pf(kf * (1.0f / 700.0f)) * s->mel_scale;
        if (pos > (float)(hb - 1)) pos = (float)(hb - 1);
        {
            int lo = (int)pos;
            float a, la;
            if (lo > hb - 2) lo = hb - 2;
            a = pos - (float)lo;
            la = bands[lo] + (bands[lo + 1] - bands[lo]) * a;
            fade = (0.95f * SNT_TINY_SAMPLE_RATE / 2.0f - kf) * (1.0f / (0.05f * SNT_TINY_SAMPLE_RATE / 2.0f));
            if (fade < 0.0f) fade = 0.0f;
            if (fade > 1.0f) fade = 1.0f;
            s->amp[k] = expf(la < 4.0f ? la : 4.0f) * fade * voiced;
        }
    }
    /* harmonic phases */
    if (m->minphase) {
        minimum_phase(s, bands);
        for (k = 0; k < SNT_TINY_N_HARM; k++) {
            float p2 = f0 * (float)(k + 1) * ((float)MP_FFT / (float)SNT_TINY_SAMPLE_RATE), a2, g;
            int l2;
            if (p2 > (float)(MP_BINS - 1)) p2 = (float)(MP_BINS - 1);
            l2 = (int)p2;
            if (l2 > MP_BINS - 2) l2 = MP_BINS - 2;
            a2 = p2 - (float)l2;
            g = mp_phase(x, l2);
            s->th[k] = g + (mp_phase(x, l2 + 1) - g) * a2 + theta(m, k);
        }
    } else {
        for (k = 0; k < SNT_TINY_N_HARM; k++) s->th[k] = theta(m, k);
    }
    /* wavetable: one period of sum_k amp_k sin(k phi + th_k) (tables()) */
    memset(x, 0, MP_FFT * sizeof(float));
    for (k = 0; k < SNT_TINY_N_HARM; k++) {
        float g = 0.5f * (float)TABLE * s->amp[k];
        x[2 * (k + 1)] = g * sinf(s->th[k]);      /* (TABLE/2) amp e^{i(th - pi/2)} */
        x[2 * (k + 1) + 1] = -g * cosf(s->th[k]);
    }
    snt_tiny_irfft(x, TABLE);
    row[0] = x[TABLE - 1];
    memcpy(row + 1, x, TABLE * sizeof(float));
    row[TABLE + 1] = x[0];
    row[TABLE + 2] = x[1];
    if (!all_finite(row, TABW)) return SNT_TINY_E_NONFINITE;

    /* noise frame: env * white, inverse FFT, Hann window, overlap-add */
    for (i = 0; i < s->nnb; i++) {
        float v = band_at(nbands, nb, s->npos[i]), env, wr, wi;
        env = expf(v < 4.0f ? v : 4.0f);
        snt_tiny_white(s->seed, (uint64_t)t, (uint64_t)i, &wr, &wi);
        if (i == 0) x[0] = env * wr;                    /* irfft drops Im at DC   */
        else if (i == s->nnb - 1) x[1] = env * wr;      /* ... and at Nyquist     */
        else {
            x[2 * i] = env * wr;
            x[2 * i + 1] = env * wi;
        }
    }
    snt_tiny_irfft(x, s->nfft);
    for (i = 0; i < s->nfft; i++) s->acc[i] += x[i] * s->win[i];
    if (!all_finite(s->acc, s->nfft)) return SNT_TINY_E_NONFINITE;

    /* frame t completes padded block t, i.e. output block t - P */
    if (t - s->P >= 0) {
        rc = emit_block(s, t - s->P);
        if (rc != SNT_TINY_OK) return rc;
    }
    ola_pop(s);
    if (t == s->T - 1) { /* end: the remaining blocks are final */
        int b;
        for (b = (t - s->P + 1 > 0 ? t - s->P + 1 : 0); b <= s->T - 2; b++) {
            rc = emit_block(s, b);
            if (rc != SNT_TINY_OK) return rc;
            ola_pop(s);
        }
        return flush(s);
    }
    return SNT_TINY_OK;
}

/* ---- frame stage -------------------------------------------------------------- */

typedef struct {
    const snt_tiny_model *m;
    const snt_tiny_params *p;
    const float *x;        /* token states */
    const int32_t *dur;
    int n, T;
    float *lv, *y, *h, *o, *ctl;
    int cnt[SNT_TINY_MAX_BLOCKS + 1]; /* rows produced per level */
    synth *s;
} frames;

static float *lv_row(const frames *F, int level, int row) {
    const snt_tiny_model *m = F->m;
    return F->lv + ((size_t)level * (size_t)m->kern + (size_t)(row % m->kern)) * (size_t)m->d;
}

static int head(frames *F, int t) {
    const snt_tiny_model *m = F->m;
    const float *in = lv_row(F, m->n_frm, t);
    int i, c;
    for (i = 0; i < SNT_TINY_N_OUT; i++) {
        uint32_t row = m->head_w + (uint32_t)(i * m->d);
        float acc = wt(m, m->head_b + (uint32_t)i);
        for (c = 0; c < m->d; c++) acc += wt(m, row + (uint32_t)c) * in[c];
        F->ctl[i] = acc;
    }
    if (!all_finite(F->ctl, SNT_TINY_N_OUT)) return SNT_TINY_E_NONFINITE;
    if (F->p->ctl_cb != NULL && F->p->ctl_cb(t, F->ctl, F->p->ctl_user) != 0) return SNT_TINY_E_ABORTED;
    return synth_frame(F->s, t, F->ctl);
}

/* Advance the frame network as far as the rows produced allow, one row at a
 * time and always at the highest level that can move (see file comment). */
static int pump(frames *F) {
    const snt_tiny_model *m = F->m;
    const int half = m->kern / 2;
    const float *taps[MAX_KERN];
    for (;;) {
        int l, moved = 0;
        for (l = m->n_frm - 1; l >= 0; l--) {
            int t = F->cnt[l + 1], j;
            if (t >= F->T) continue;
            if (!(F->cnt[l] == F->T || t + half < F->cnt[l])) continue;
            for (j = 0; j < m->kern; j++) {
                int r = t - half + j;
                taps[j] = (r < 0 || r >= F->T) ? NULL : lv_row(F, l, r);
            }
            block_row(m, &m->frm[l], taps, lv_row(F, l, t), lv_row(F, l + 1, t), F->y, F->h, F->o);
            F->cnt[l + 1]++;
            if (l + 1 == m->n_frm) {
                int rc = head(F, t);
                if (rc != SNT_TINY_OK) return rc;
            }
            moved = 1;
            break;
        }
        if (!moved) return SNT_TINY_OK;
    }
}

static int frame_stage(frames *F) {
    const snt_tiny_model *m = F->m;
    const int d = m->d;
    int i, pp, c, rc, t = 0;
    for (i = 0; i < F->n; i++) {
        const int D = F->dur[i];
        const float *xt = F->x + (size_t)i * (size_t)d;
        const float lg = logf((float)D) / 3.0f;
        for (pp = 0; pp < D; pp++, t++) {
            float a = ((float)pp + 0.5f) / (float)D, *row = lv_row(F, 0, t);
            for (c = 0; c < d; c++) {
                uint32_t w = m->pos_w + (uint32_t)(3 * c);
                row[c] = xt[c] + a * wt(m, w) + (1.0f - a) * wt(m, w + 1u) + lg * wt(m, w + 2u) +
                         wt(m, m->pos_b + (uint32_t)c);
            }
            F->cnt[0] = t + 1;
            if (m->n_frm == 0) {
                rc = head(F, t);
            } else {
                rc = pump(F);
            }
            if (rc != SNT_TINY_OK) return rc;
        }
    }
    return SNT_TINY_OK;
}

/* ---- entry points ------------------------------------------------------------ */

static int prepare(const snt_tiny_model *m, const snt_tiny_params **pp, snt_tiny_params *defaults,
                   void *arena, size_t arena_bytes, int n_ids, snt_tiny_pcm_cb cb, layout *L) {
    int rc;
    if (m == NULL || m->blob == NULL || arena == NULL || cb == NULL) return SNT_TINY_E_ARG;
    if (*pp == NULL) {
        snt_tiny_default_params(defaults);
        *pp = defaults;
    }
    rc = check_params(*pp);
    if (rc != SNT_TINY_OK) return rc;
    if (((uintptr_t)arena & 7u) != 0u) return SNT_TINY_E_ARENA;
    rc = plan(m, n_ids, (*pp)->chunk_samples, L);
    if (rc != SNT_TINY_OK) return rc;
    if (L->total > arena_bytes) return SNT_TINY_E_ARENA;
    return SNT_TINY_OK;
}

int snt_tiny_synthesize(const snt_tiny_model *m, const snt_tiny_params *p, void *arena,
                        size_t arena_bytes, const int32_t *ids, int n_ids, snt_tiny_pcm_cb cb,
                        void *user, snt_tiny_stats *stats_out) {
    snt_tiny_params defaults;
    unsigned char *base = (unsigned char *)arena;
    layout L;
    synth s;
    frames F;
    long T;
    int i, rc;

    if (stats_out) memset(stats_out, 0, sizeof *stats_out);
    if (ids == NULL) return SNT_TINY_E_ARG;
    if (n_ids < 1) return SNT_TINY_E_IDS;
    rc = prepare(m, &p, &defaults, arena, arena_bytes, n_ids, cb, &L);
    if (rc != SNT_TINY_OK) return rc;
    for (i = 0; i < n_ids; i++)
        if (ids[i] < 0 || ids[i] >= m->vocab) return SNT_TINY_E_IDS;

    T = token_stage(m, p, ids, n_ids, (float *)(void *)(base + L.tok_x),
                    (int32_t *)(void *)(base + L.dur), (float *)(void *)(base + L.tok_ring),
                    (float *)(void *)(base + L.y), (float *)(void *)(base + L.h),
                    (float *)(void *)(base + L.o));
    if (T < 0) return (int)T;
    if (T < 2) return SNT_TINY_E_FRAMES;

    synth_init(&s, m, p, (int)T, base, &L, cb, user);
    memset(&F, 0, sizeof F);
    F.m = m;
    F.p = p;
    F.x = (const float *)(void *)(base + L.tok_x);
    F.dur = (const int32_t *)(void *)(base + L.dur);
    F.n = n_ids;
    F.T = (int)T;
    F.lv = (float *)(void *)(base + L.lv);
    F.y = (float *)(void *)(base + L.y);
    F.h = (float *)(void *)(base + L.h);
    F.o = (float *)(void *)(base + L.o);
    F.ctl = (float *)(void *)(base + L.ctl);
    F.s = &s;
    rc = frame_stage(&F);
    if (stats_out) {
        stats_out->n_ids = n_ids;
        stats_out->frames = (int)T;
        stats_out->samples = s.samples;
        stats_out->callbacks = s.callbacks;
        stats_out->arena_peak = L.total;
    }
    if (rc != SNT_TINY_OK) return rc;
    if (F.cnt[m->n_frm] != T || s.samples != ((int)T - 1) * SNT_TINY_HOP) return SNT_TINY_E_FRAMES; /* internal invariant */
    return SNT_TINY_OK;
}

int snt_tiny_render_controls(const snt_tiny_model *m, const snt_tiny_params *p, void *arena,
                             size_t arena_bytes, const float *ctl, int frames_n, snt_tiny_pcm_cb cb,
                             void *user, snt_tiny_stats *stats_out) {
    snt_tiny_params defaults;
    layout L;
    synth s;
    int t, rc = SNT_TINY_OK;

    if (stats_out) memset(stats_out, 0, sizeof *stats_out);
    if (ctl == NULL) return SNT_TINY_E_ARG;
    rc = prepare(m, &p, &defaults, arena, arena_bytes, 1, cb, &L);
    if (rc != SNT_TINY_OK) return rc;
    if (frames_n < 2) return SNT_TINY_E_FRAMES;
    if (frames_n > p->max_frames) return SNT_TINY_E_TOO_LONG;
    synth_init(&s, m, p, frames_n, (unsigned char *)arena, &L, cb, user);
    for (t = 0; t < frames_n && rc == SNT_TINY_OK; t++) {
        const float *row = ctl + (size_t)t * SNT_TINY_N_OUT;
        if (!all_finite(row, SNT_TINY_N_OUT)) rc = SNT_TINY_E_NONFINITE;
        else if (p->ctl_cb != NULL && p->ctl_cb(t, row, p->ctl_user) != 0) rc = SNT_TINY_E_ABORTED;
        else rc = synth_frame(&s, t, row);
    }
    if (stats_out) {
        stats_out->frames = frames_n;
        stats_out->samples = s.samples;
        stats_out->callbacks = s.callbacks;
        stats_out->arena_peak = L.total;
    }
    return rc;
}
