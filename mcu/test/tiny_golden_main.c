/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Ampixa
 */
/* tiny_golden_main.c -- golden gate for the tiny voice runtime (snt_tiny.c).
 *
 *   tiny_golden_test <tiny_f16.bin> <fixture_bin_dir> [bench_reps]
 *
 * <fixture_bin_dir> comes from tools/tiny_fixtures_to_bin.py (make test-tiny
 * runs it). Per fixture row:
 *   - durations must equal the reference exactly;
 *   - log durations and controls: max abs error vs the float32 reference run,
 *     gated at CTL_GATE (see below);
 *   - audio vs the numpy runtime's render (seed 7): max abs error,
 *     correlation (gate AUDIO_CORR_GATE) and RMS ratio (gate RMS_GATE);
 *   - the synth alone, fed the reference controls, vs the same audio;
 *   - streaming: every PCM chunk size gives bit-identical PCM;
 *   - the arena size from snt_tiny_arena_bytes() is exact.
 * Then: FFT and noise-generator unit checks, negative tests (bad blobs,
 * bad ids, small/misaligned arena, bad params, callback aborts), and a
 * single-thread CPU-time real-time factor.
 */
#include "snt_tiny.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Gates. The reference controls come from a float32 PyTorch run of the same
 * float16-rounded weights; this runtime is float32 with exactly decoded
 * weights, so the controls should agree to float32 accumulation noise
 * (~1e-5). 2e-3 is 1/500 of a log-amplitude unit: far below anything
 * audible, far above float32 noise, and it trips on any real layout or
 * operator bug (those produce errors of order 0.1 - 10). */
#define CTL_GATE 2e-3
#define LOGD_GATE 2e-3
/* The audio reference is the numpy (float64) runtime. The waveform is
 * deterministic (counter-based noise), so a correct port correlates to
 * float rounding; an off-by-one frame, a wrong window or a phase slip drops
 * correlation well below 0.99. */
#define AUDIO_CORR_GATE 0.999
#define RMS_GATE 0.005 /* |rms_c / rms_ref - 1| */
#define WHITE_GATE 1e-5
#define FFT_GATE 1e-5 /* relative to the spectrum's max magnitude */

static int g_fail = 0;

#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);        \
            printf(__VA_ARGS__);                               \
            printf("\n");                                      \
            g_fail++;                                          \
        }                                                      \
    } while (0)

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    long n;
    void *buf;
    if (!f) {
        printf("FAIL: cannot open %s\n", path);
        exit(2);
    }
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        printf("FAIL: cannot size %s\n", path);
        exit(2);
    }
    buf = malloc(n > 0 ? (size_t)n : 1u);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        printf("FAIL: cannot read %s\n", path);
        exit(2);
    }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

static void *read_rowfile(const char *dir, const char *name, const char *ext, size_t expect_bytes) {
    char path[1024];
    size_t n;
    void *buf;
    snprintf(path, sizeof path, "%s/%s.%s", dir, name, ext);
    buf = read_file(path, &n);
    if (n != expect_bytes) {
        printf("FAIL: %s is %lu bytes, expected %lu\n", path, (unsigned long)n, (unsigned long)expect_bytes);
        exit(2);
    }
    return buf;
}

/* ---- callbacks ------------------------------------------------------------- */

typedef struct {
    float *pcm;
    int n, cap, chunk, bad_chunk, calls, abort_after;
} sink;

static int pcm_cb(const float *pcm, int n, void *user) {
    sink *s = (sink *)user;
    if (s->chunk > 0 && n != s->chunk && s->n + n != s->cap) s->bad_chunk++; /* only the last may be short */
    if (n <= 0 || s->n + n > s->cap) {
        s->bad_chunk++;
        return 1;
    }
    memcpy(s->pcm + s->n, pcm, (size_t)n * sizeof(float));
    s->n += n;
    s->calls++;
    return (s->abort_after > 0 && s->calls >= s->abort_after) ? 1 : 0;
}

typedef struct {
    float *ctl;
    int frames, cap, order_bad, abort_at;
} ctl_sink;

static int ctl_cb(int frame, const float *ctl, void *user) {
    ctl_sink *c = (ctl_sink *)user;
    if (frame != c->frames || frame >= c->cap) {
        c->order_bad++;
        return 1;
    }
    memcpy(c->ctl + (size_t)frame * SNT_TINY_N_OUT, ctl, SNT_TINY_N_OUT * sizeof(float));
    c->frames++;
    return (c->abort_at >= 0 && frame == c->abort_at) ? 1 : 0;
}

static int null_cb(const float *pcm, int n, void *user) {
    (void)pcm;
    (void)n;
    (void)user;
    return 0;
}

/* ---- metrics ---------------------------------------------------------------- */

static void compare(const float *a, const float *ref, int n, double *maxerr, double *corr, double *rms_ratio) {
    double sa = 0, sr = 0, saa = 0, srr = 0, sar = 0, m = 0;
    int i;
    for (i = 0; i < n; i++) {
        double x = a[i], y = ref[i], e = fabs(x - y);
        if (e > m || e != e) m = e;
        sa += x;
        sr += y;
        saa += x * x;
        srr += y * y;
        sar += x * y;
    }
    *maxerr = m;
    {
        double cov = sar - sa * sr / n, va = saa - sa * sa / n, vr = srr - sr * sr / n;
        *corr = (va > 0 && vr > 0) ? cov / sqrt(va * vr) : 0.0;
    }
    *rms_ratio = srr > 0 ? sqrt(saa / srr) : 0.0;
}

/* ---- unit checks -------------------------------------------------------------- */

static unsigned long g_rng = 12345u;
static float frand(void) {
    g_rng = g_rng * 1103515245u + 12345u;
    return (float)((g_rng >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
}

static void test_fft(void) {
    int sizes[2] = {512, 1024}, si;
    for (si = 0; si < 2; si++) {
        int n = sizes[si], k, i;
        float *x = (float *)malloc((size_t)n * sizeof(float)), *y = (float *)malloc((size_t)n * sizeof(float));
        double maxmag = 0, maxerr = 0, rt = 0;
        if (!x || !y) exit(2);
        for (i = 0; i < n; i++) x[i] = y[i] = frand();
        CHECK(snt_tiny_rfft(y, n) == 0, "rfft rc");
        for (k = 0; k <= n / 2; k++) { /* naive DFT in double */
            double re = 0, im = 0, gr, gi;
            for (i = 0; i < n; i++) {
                double a = -2.0 * 3.14159265358979323846 * (double)k * (double)i / (double)n;
                re += x[i] * cos(a);
                im += x[i] * sin(a);
            }
            if (k == 0) { gr = y[0]; gi = 0; }
            else if (k == n / 2) { gr = y[1]; gi = 0; }
            else { gr = y[2 * k]; gi = y[2 * k + 1]; }
            if (sqrt(re * re + im * im) > maxmag) maxmag = sqrt(re * re + im * im);
            if (fabs(gr - re) > maxerr) maxerr = fabs(gr - re);
            if (k != 0 && k != n / 2 && fabs(gi - im) > maxerr) maxerr = fabs(gi - im);
        }
        CHECK(snt_tiny_irfft(y, n) == 0, "irfft rc");
        for (i = 0; i < n; i++)
            if (fabs((double)y[i] - x[i]) > rt) rt = fabs((double)y[i] - x[i]);
        printf("fft n=%d: rfft max err %.3g (rel %.3g), irfft(rfft(x)) max err %.3g\n", n, maxerr,
               maxerr / maxmag, rt);
        CHECK(maxerr / maxmag < FFT_GATE, "rfft n=%d rel err %.3g", n, maxerr / maxmag);
        CHECK(rt < 1e-5, "fft roundtrip n=%d err %.3g", n, rt);
        free(x);
        free(y);
    }
    {
        float z[16];
        CHECK(snt_tiny_rfft(z, 256) == SNT_TINY_E_ARG, "rfft rejects n=256");
        CHECK(snt_tiny_irfft(NULL, 512) == SNT_TINY_E_ARG, "irfft rejects NULL");
    }
}

static void test_white(const char *dir) {
    char path[1024];
    size_t n;
    FILE *f;
    long frames[16];
    int nf = 0, slots = 0, fi, j;
    float *ref;
    double maxerr = 0;
    snprintf(path, sizeof path, "%s/white_frames.txt", dir);
    f = fopen(path, "r");
    if (!f) {
        printf("FAIL: cannot open %s\n", path);
        exit(2);
    }
    while (nf < 16 && fscanf(f, "%ld", &frames[nf]) == 1) nf++;
    fclose(f);
    if (nf < 2) exit(2);
    slots = (int)frames[nf - 1]; /* last number is the slot count */
    nf--;
    snprintf(path, sizeof path, "%s/white.bin", dir);
    ref = (float *)read_file(path, &n);
    if (n != (size_t)nf * (size_t)slots * 2u * sizeof(float)) {
        printf("FAIL: white.bin size\n");
        exit(2);
    }
    for (fi = 0; fi < nf; fi++)
        for (j = 0; j < slots; j++) {
            float re, im;
            const float *r = ref + ((size_t)fi * (size_t)slots + (size_t)j) * 2u;
            snt_tiny_white(7u, (uint64_t)frames[fi], (uint64_t)j, &re, &im);
            if (fabs((double)re - r[0]) > maxerr) maxerr = fabs((double)re - r[0]);
            if (fabs((double)im - r[1]) > maxerr) maxerr = fabs((double)im - r[1]);
        }
    printf("white noise: %d frames x %d slots, max abs err vs float64 reference %.3g\n", nf, slots, maxerr);
    CHECK(maxerr < WHITE_GATE, "white noise err %.3g", maxerr);
    free(ref);
}

/* ---- negative tests ---------------------------------------------------------- */

static void put_u16(uint8_t *p, unsigned v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static void test_negative(const uint8_t *blob, size_t blob_n, void *arena, size_t arena_n) {
    snt_tiny_model m, bad;
    snt_tiny_params p;
    uint8_t *b = (uint8_t *)malloc(blob_n);
    int32_t ids[4] = {1, 20, 59, 2};
    sink s;
    float *pcm = (float *)malloc(200000 * sizeof(float));
    size_t need;
    int rc;
    if (!b || !pcm) exit(2);

    CHECK(snt_tiny_load(&m, blob, blob_n) == 0, "load");
    CHECK(snt_tiny_load(NULL, blob, blob_n) == SNT_TINY_E_ARG, "NULL model");
    CHECK(snt_tiny_load(&bad, NULL, blob_n) == SNT_TINY_E_ARG, "NULL blob");
    memcpy(b, blob, blob_n);
    b[0] = 'X';
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_MAGIC, "bad magic");
    CHECK(snt_tiny_load(&bad, blob, 3) == SNT_TINY_E_MAGIC, "3-byte blob");
    CHECK(snt_tiny_load(&bad, blob, 100) == SNT_TINY_E_SIZE, "header-only blob");
    CHECK(snt_tiny_load(&bad, blob, blob_n - 2) == SNT_TINY_E_SIZE, "truncated by one weight");
    CHECK(snt_tiny_load(&bad, blob, blob_n - 1) == SNT_TINY_E_SIZE, "truncated by one byte");
    memcpy(b, blob, blob_n);
    put_u16(b + 4, 2);
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_VERSION, "version 2");
    memcpy(b, blob, blob_n);
    put_u16(b + 22, 65);
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_HEADER, "n_out 65");
    memcpy(b, blob, blob_n);
    put_u16(b + 18, 4);
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_HEADER, "even kernel");
    memcpy(b, blob, blob_n);
    put_u16(b + 12, 41); /* d = 41: layout no longer matches n_weights */
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_HEADER, "d mismatch");
    memcpy(b, blob, blob_n);
    put_u16(b + 30, 3u | 4u);
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_UNSUPPORTED, "unknown flag");
    memcpy(b, blob, blob_n);
    put_u16(b + 28, 768);
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_UNSUPPORTED, "noise_fft 768");
    memcpy(b, blob, blob_n);
    put_u16(b + 64 + 320 + 2 * 1000, 0x7e00u); /* NaN weight */
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_WEIGHTS, "NaN weight");
    memcpy(b, blob, blob_n);
    b[64 + 3] = 0x7f;
    b[64 + 2] = 0x80;
    b[64 + 1] = 0;
    b[64 + 0] = 0; /* theta[0] = +inf */
    CHECK(snt_tiny_load(&bad, b, blob_n) == SNT_TINY_E_WEIGHTS, "inf theta");

    snt_tiny_default_params(&p);
    CHECK(snt_tiny_arena_bytes(&m, 4, 256, &need) == 0, "arena_bytes");
    memset(&s, 0, sizeof s);
    s.pcm = pcm;
    s.cap = 200000;
    rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 0, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_IDS, "empty ids rc %d", rc);
    ids[1] = m.vocab;
    rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_IDS, "id == vocab rc %d", rc);
    ids[1] = -1;
    rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_IDS, "id -1 rc %d", rc);
    ids[1] = 20;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, NULL, 4, pcm_cb, &s, NULL) == SNT_TINY_E_ARG, "NULL ids");
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, NULL, &s, NULL) == SNT_TINY_E_ARG, "NULL cb");
    CHECK(snt_tiny_synthesize(&m, &p, NULL, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_ARG, "NULL arena");
    rc = snt_tiny_synthesize(&m, &p, arena, need - 1, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_ARENA, "arena one byte short rc %d", rc);
    rc = snt_tiny_synthesize(&m, &p, (char *)arena + 4, arena_n - 4, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_ARENA, "misaligned arena rc %d", rc);
    {
        snt_tiny_model empty;
        memset(&empty, 0, sizeof empty);
        rc = snt_tiny_synthesize(&empty, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL);
        CHECK(rc == SNT_TINY_E_ARG, "unloaded model rc %d", rc);
    }
    p.length_scale = 0.0f;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_PARAM, "ls 0");
    p.length_scale = (float)NAN;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_PARAM, "ls NaN");
    p.length_scale = -1.0f;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_PARAM, "ls -1");
    snt_tiny_default_params(&p);
    p.chunk_samples = 0;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_PARAM, "chunk 0");
    snt_tiny_default_params(&p);
    p.max_frames = 1;
    CHECK(snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL) == SNT_TINY_E_PARAM, "max_frames 1");
    p.max_frames = 10; /* this sentence has more frames */
    rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_TOO_LONG, "max_frames 10 rc %d", rc);
    snt_tiny_default_params(&p);
    s.abort_after = 2;
    s.n = s.calls = 0;
    rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, pcm_cb, &s, NULL);
    CHECK(rc == SNT_TINY_E_ABORTED && s.calls == 2, "pcm abort rc %d calls %d", rc, s.calls);
    s.abort_after = 0;
    {
        ctl_sink c;
        float *cbuf = (float *)malloc(4096 * SNT_TINY_N_OUT * sizeof(float));
        if (!cbuf) exit(2);
        memset(&c, 0, sizeof c);
        c.ctl = cbuf;
        c.cap = 4096;
        c.abort_at = 3;
        p.ctl_cb = ctl_cb;
        p.ctl_user = &c;
        rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, 4, null_cb, NULL, NULL);
        CHECK(rc == SNT_TINY_E_ABORTED && c.frames == 4, "ctl abort rc %d frames %d", rc, c.frames);
        free(cbuf);
        p.ctl_cb = NULL;
        p.ctl_user = NULL;
    }
    {
        float ctl[2 * SNT_TINY_N_OUT];
        memset(ctl, 0, sizeof ctl);
        rc = snt_tiny_render_controls(&m, &p, arena, arena_n, ctl, 1, null_cb, NULL, NULL);
        CHECK(rc == SNT_TINY_E_FRAMES, "render 1 frame rc %d", rc);
        ctl[5] = (float)NAN;
        rc = snt_tiny_render_controls(&m, &p, arena, arena_n, ctl, 2, null_cb, NULL, NULL);
        CHECK(rc == SNT_TINY_E_NONFINITE, "render NaN control rc %d", rc);
        ctl[5] = 0.0f;
        ctl[0] = 1000.0f; /* f0 = 200 e^500 overflows */
        rc = snt_tiny_render_controls(&m, &p, arena, arena_n, ctl, 2, null_cb, NULL, NULL);
        CHECK(rc == SNT_TINY_E_NONFINITE, "render f0 overflow rc %d", rc);
    }
    CHECK(strcmp(snt_tiny_strerror(SNT_TINY_E_ARENA), "unknown error") != 0, "strerror");
    CHECK(strcmp(snt_tiny_strerror(-999), "unknown error") == 0, "strerror unknown");
    printf("negative tests done\n");
    free(b);
    free(pcm);
}

/* ---- main ------------------------------------------------------------------------- */

int main(int argc, char **argv) {
    const char *dir;
    uint8_t *blob;
    size_t blob_n, arena_n, list_n;
    snt_tiny_model m;
    char *list, *line;
    void *arena;
    int rc, rows = 0, reps = 3;
    double total_audio_s = 0, total_cpu_s = 0, worst_ctl = 0, worst_corr = 1, worst_synth_corr = 1;
    size_t max_peak = 0;
    char path[1024];

    if (argc < 3) {
        fprintf(stderr, "usage: %s <tiny_f16.bin> <fixture_bin_dir> [bench_reps]\n", argv[0]);
        return 2;
    }
    if (argc > 3) reps = atoi(argv[3]);
    if (reps < 1) reps = 1;
    dir = argv[2];
    blob = (uint8_t *)read_file(argv[1], &blob_n);
    rc = snt_tiny_load(&m, blob, blob_n);
    if (rc != 0) {
        printf("FAIL: load: %s\n", snt_tiny_strerror(rc));
        return 1;
    }
    printf("blob: %lu bytes, %u weights, vocab %d e %d d %d tok %d frm %d kern %d mult %d, bands %d+%d, "
           "noise_fft %d, minphase %d noclamp %d\n",
           (unsigned long)blob_n, (unsigned)m.n_weights, m.vocab, m.e, m.d, m.n_tok, m.n_frm, m.kern, m.mult,
           m.harm_bands, m.noise_bands, m.noise_fft, m.minphase, m.mp_noclamp);

    test_fft();
    test_white(dir);

    /* one arena for everything, sized for 512 phonemes and the largest chunk */
    rc = snt_tiny_arena_bytes(&m, 512, SNT_TINY_MAX_CHUNK, &arena_n);
    if (rc != 0) {
        printf("FAIL: arena_bytes: %s\n", snt_tiny_strerror(rc));
        return 1;
    }
    arena = malloc(arena_n);
    if (!arena) return 2;
    {
        size_t a1, a128, a256;
        snt_tiny_arena_bytes(&m, 1, 256, &a1);
        snt_tiny_arena_bytes(&m, 128, 256, &a128);
        snt_tiny_arena_bytes(&m, 256, 256, &a256);
        printf("arena bytes (chunk 256): 1 id %lu, 128 ids %lu, 256 ids %lu\n", (unsigned long)a1,
               (unsigned long)a128, (unsigned long)a256);
    }

    snprintf(path, sizeof path, "%s/rows.txt", dir);
    list = (char *)read_file(path, &list_n);
    list = (char *)realloc(list, list_n + 1);
    if (!list) return 2;
    list[list_n] = '\0';

    for (line = strtok(list, "\n"); line != NULL; line = strtok(NULL, "\n")) {
        char name[256];
        int n_ids, frames, samples, i, ci;
        int32_t *ids, *dur_ref, *dur;
        float *logd_ref, *ctl_ref, *audio_ref, *logd, *ctl, *pcm, *pcm2;
        double ctl_err = 0, logd_err = 0, maxerr, corr, rms, s_maxerr, s_corr, s_rms;
        snt_tiny_params p;
        snt_tiny_stats st;
        sink s;
        ctl_sink c;
        size_t need;
        int chunks[] = {1, 7, 256, 1000, 4096, SNT_TINY_MAX_CHUNK};

        if (sscanf(line, "%255s %d %d %d", name, &n_ids, &frames, &samples) != 4) {
            printf("FAIL: bad rows.txt line '%s'\n", line);
            return 2;
        }
        ids = (int32_t *)read_rowfile(dir, name, "ids", (size_t)n_ids * 4u);
        dur_ref = (int32_t *)read_rowfile(dir, name, "dur", (size_t)n_ids * 4u);
        logd_ref = (float *)read_rowfile(dir, name, "logd", (size_t)n_ids * 4u);
        ctl_ref = (float *)read_rowfile(dir, name, "ctl", (size_t)frames * SNT_TINY_N_OUT * 4u);
        audio_ref = (float *)read_rowfile(dir, name, "audio", (size_t)samples * 4u);
        dur = (int32_t *)calloc((size_t)n_ids, 4);
        logd = (float *)calloc((size_t)n_ids, 4);
        ctl = (float *)calloc((size_t)frames * SNT_TINY_N_OUT, 4);
        pcm = (float *)calloc((size_t)samples, 4);
        pcm2 = (float *)calloc((size_t)samples, 4);
        if (!dur || !logd || !ctl || !pcm || !pcm2) return 2;

        snt_tiny_default_params(&p);
        p.dur_out = dur;
        p.logd_out = logd;
        memset(&c, 0, sizeof c);
        c.ctl = ctl;
        c.cap = frames;
        c.abort_at = -1;
        p.ctl_cb = ctl_cb;
        p.ctl_user = &c;
        memset(&s, 0, sizeof s);
        s.pcm = pcm;
        s.cap = samples;
        s.chunk = p.chunk_samples;
        rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, n_ids, pcm_cb, &s, &st);
        CHECK(rc == 0, "%s: synthesize: %s", name, snt_tiny_strerror(rc));
        CHECK(st.frames == frames && st.samples == samples && s.n == samples && c.frames == frames,
              "%s: frames %d/%d samples %d/%d", name, st.frames, frames, st.samples, samples);
        CHECK(s.bad_chunk == 0 && c.order_bad == 0, "%s: chunking/order", name);
        for (i = 0; i < n_ids; i++) {
            if (fabs((double)logd[i] - logd_ref[i]) > logd_err) logd_err = fabs((double)logd[i] - logd_ref[i]);
            CHECK(dur[i] == dur_ref[i], "%s: dur[%d] %d != %d (logd %.6f ref %.6f)", name, i, dur[i], dur_ref[i],
                  logd[i], logd_ref[i]);
        }
        for (i = 0; i < frames * SNT_TINY_N_OUT; i++)
            if (fabs((double)ctl[i] - ctl_ref[i]) > ctl_err) ctl_err = fabs((double)ctl[i] - ctl_ref[i]);
        { /* optional diagnostic: <name>.ctl64 = the numpy (float64) runtime's controls, if someone wrote it */
            char p64[1024];
            FILE *f64;
            snprintf(p64, sizeof p64, "%s/%s.ctl64", dir, name);
            f64 = fopen(p64, "rb");
            if (f64 != NULL) {
                float *c64 = (float *)malloc((size_t)frames * SNT_TINY_N_OUT * 4u);
                double e64 = 0;
                if (c64 && fread(c64, 4, (size_t)frames * SNT_TINY_N_OUT, f64) == (size_t)frames * SNT_TINY_N_OUT) {
                    for (i = 0; i < frames * SNT_TINY_N_OUT; i++)
                        if (fabs((double)ctl[i] - c64[i]) > e64) e64 = fabs((double)ctl[i] - c64[i]);
                    printf("%-5s ctl err vs numpy float64 controls: %.2e\n", name, e64);
                }
                free(c64);
                fclose(f64);
            }
        }
        compare(pcm, audio_ref, samples, &maxerr, &corr, &rms);
        CHECK(logd_err < LOGD_GATE, "%s: logd err %.3g", name, logd_err);
        CHECK(ctl_err < CTL_GATE, "%s: ctl err %.3g", name, ctl_err);
        CHECK(corr >= AUDIO_CORR_GATE, "%s: audio corr %.6f", name, corr);
        CHECK(fabs(rms - 1.0) < RMS_GATE, "%s: rms ratio %.5f", name, rms);

        /* arena: the reported size is exact */
        snt_tiny_arena_bytes(&m, n_ids, p.chunk_samples, &need);
        CHECK(st.arena_peak == need, "%s: arena_peak %lu != arena_bytes %lu", name, (unsigned long)st.arena_peak,
              (unsigned long)need);
        if (need > max_peak) max_peak = need;
        p.ctl_cb = NULL;
        p.dur_out = NULL;
        p.logd_out = NULL;
        memset(&s, 0, sizeof s);
        s.pcm = pcm2;
        s.cap = samples;
        rc = snt_tiny_synthesize(&m, &p, arena, need, ids, n_ids, pcm_cb, &s, NULL);
        CHECK(rc == 0 && memcmp(pcm, pcm2, (size_t)samples * 4u) == 0, "%s: exact-size arena rc %d", name, rc);
        rc = snt_tiny_synthesize(&m, &p, arena, need - 1, ids, n_ids, pcm_cb, &s, NULL);
        CHECK(rc == SNT_TINY_E_ARENA, "%s: arena-1 rc %d", name, rc);

        /* streaming: identical PCM for every chunk size */
        for (ci = 0; ci < (int)(sizeof chunks / sizeof chunks[0]); ci++) {
            p.chunk_samples = chunks[ci];
            memset(&s, 0, sizeof s);
            s.pcm = pcm2;
            s.cap = samples;
            s.chunk = chunks[ci];
            rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, n_ids, pcm_cb, &s, &st);
            CHECK(rc == 0 && s.n == samples && s.bad_chunk == 0, "%s: chunk %d rc %d n %d", name, chunks[ci], rc,
                  s.n);
            CHECK(memcmp(pcm, pcm2, (size_t)samples * 4u) == 0, "%s: chunk %d PCM differs", name, chunks[ci]);
            CHECK(st.callbacks == (samples + chunks[ci] - 1) / chunks[ci], "%s: chunk %d callbacks %d", name,
                  chunks[ci], st.callbacks);
        }
        snt_tiny_default_params(&p);

        /* the synth alone, from the reference controls */
        memset(&s, 0, sizeof s);
        s.pcm = pcm2;
        s.cap = samples;
        rc = snt_tiny_render_controls(&m, &p, arena, arena_n, ctl_ref, frames, pcm_cb, &s, &st);
        CHECK(rc == 0 && s.n == samples, "%s: render_controls rc %d", name, rc);
        compare(pcm2, audio_ref, samples, &s_maxerr, &s_corr, &s_rms);

        /* timing: CPU time of the whole pipeline */
        {
            clock_t t0 = clock();
            int r;
            for (r = 0; r < reps; r++) {
                rc = snt_tiny_synthesize(&m, &p, arena, arena_n, ids, n_ids, null_cb, NULL, NULL);
                if (rc != 0) break;
            }
            total_cpu_s += (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
            total_audio_s += (double)samples / SNT_TINY_SAMPLE_RATE;
        }

        printf("%-5s ids %3d frames %3d | dur exact, logd err %.2e, ctl err %.2e | audio max err %.2e 1-corr %.2e "
               "rms %.6f | synth-only (ref ctl) max err %.2e 1-corr %.2e | arena %lu B\n",
               name, n_ids, frames, logd_err, ctl_err, maxerr, 1.0 - corr, rms, s_maxerr, 1.0 - s_corr, (unsigned long)need);
        if (ctl_err > worst_ctl) worst_ctl = ctl_err;
        if (corr < worst_corr) worst_corr = corr;
        if (s_corr < worst_synth_corr) worst_synth_corr = s_corr;
        rows++;
        free(ids);
        free(dur_ref);
        free(logd_ref);
        free(ctl_ref);
        free(audio_ref);
        free(dur);
        free(logd);
        free(ctl);
        free(pcm);
        free(pcm2);
    }
    CHECK(rows > 0, "no fixture rows");

    test_negative(blob, blob_n, arena, arena_n);

    printf("rows %d | worst ctl err %.3g | worst audio 1-corr %.3g | worst synth-only 1-corr %.3g | max arena %lu B\n",
           rows, worst_ctl, 1.0 - worst_corr, 1.0 - worst_synth_corr, (unsigned long)max_peak);
    printf("RTF (single thread, CPU time, mean of %d reps): %.4f  (%.3f s CPU for %.3f s audio)\n", reps,
           total_cpu_s / total_audio_s, total_cpu_s, total_audio_s);
    free(list);
    free(arena);
    free(blob);
    if (g_fail) {
        printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
