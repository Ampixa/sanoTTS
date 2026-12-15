/* host_check_tiny_main.cpp -- the SanoTTSTiny C++ class end to end, off the
 * Arduino toolchain, with the GENERATED voice header (src/voices/en_hfc_26k.h)
 * and the example's baked phrase ids (examples/TinyVoice/tiny_phrases.h).
 *
 *   host_check_tiny [fixture_bin_dir]
 *
 * Always: begin() on the compiled-in blob, every baked sentence synthesizes
 * to (frames - 1) * 256 finite, non-silent samples, a too-small arena and a
 * bad length scale are refused. With a fixture dir (made by
 * tools/tiny_fixtures_to_bin.py): "Hello world." (sentence 0) must match the
 * numpy reference audio of fixture row t0s0 (corr >= 0.999), which proves the
 * generated header carries the right bytes and the ids match the voice.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "SanoTTSTiny.h"
#include "voices/en_hfc_26k.h"
#include "../examples/TinyVoice/tiny_phrases.h"

namespace {
int g_fail = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        g_fail++;
    }
}

int collect(const float *pcm, int n, void *user) {
    std::vector<float> *v = static_cast<std::vector<float> *>(user);
    v->insert(v->end(), pcm, pcm + n);
    return 0;
}

alignas(16) unsigned char g_arena[48 * 1024];
alignas(16) unsigned char g_small[1024];
}  // namespace

int main(int argc, char **argv) {
    SanoTTSTiny tts;
    int rc = tts.begin(sanotts_voice_en_hfc_26k, sizeof sanotts_voice_en_hfc_26k, g_arena, sizeof g_arena);
    if (rc != 0) {
        std::printf("FAIL: begin: %s\n", SanoTTSTiny::errorString(rc));
        return 1;
    }
    std::printf("begin ok: blob %u B, arena %u B, maxPhonemes %d\n", (unsigned)sizeof sanotts_voice_en_hfc_26k,
                (unsigned)sizeof g_arena, tts.maxPhonemes());
    {
        size_t need = 0;
        check(SanoTTSTiny::arenaBytes(sanotts_voice_en_hfc_26k, sizeof sanotts_voice_en_hfc_26k,
                                      tts.maxPhonemes(), 256, &need) == 0 && need <= sizeof g_arena,
              "maxPhonemes fits");
        check(SanoTTSTiny::arenaBytes(sanotts_voice_en_hfc_26k, sizeof sanotts_voice_en_hfc_26k,
                                      tts.maxPhonemes() + 1, 256, &need) == 0 && need > sizeof g_arena,
              "maxPhonemes + 1 does not fit");
    }
    std::vector<float> hello;
    for (int s = 0; s < TINY_SENTENCE_COUNT; s++) {
        std::vector<float> pcm;
        snt_tiny_stats st;
        rc = tts.synthesize(TINY_SENTENCES[s].ids, TINY_SENTENCES[s].n_ids, collect, &pcm, &st);
        double ss = 0;
        bool finite = true;
        for (float v : pcm) {
            ss += (double)v * v;
            finite = finite && std::isfinite(v);
        }
        double rms = pcm.empty() ? 0.0 : std::sqrt(ss / pcm.size());
        std::printf("\"%s\": rc %d, %d ids, %d frames, %d samples, rms %.4f\n", TINY_SENTENCES[s].text, rc,
                    TINY_SENTENCES[s].n_ids, st.frames, st.samples, rms);
        check(rc == 0, "synthesize rc");
        check((int)pcm.size() == (st.frames - 1) * 256 && st.samples == (int)pcm.size(), "sample count");
        check(finite && rms > 0.01 && rms < 1.0, "finite, non-silent PCM");
        if (s == 0) hello = pcm;
    }
    check(tts.setLengthScale(0.0f) == SNT_TINY_E_PARAM, "length scale 0 refused");
    check(tts.setChunkSamples(0) == SNT_TINY_E_PARAM, "chunk 0 refused");
    {
        SanoTTSTiny small;
        check(small.begin(sanotts_voice_en_hfc_26k, sizeof sanotts_voice_en_hfc_26k, g_small, sizeof g_small) ==
                  SNT_TINY_E_ARENA, "1 KB arena refused");
        check(small.synthesize(TINY_SENTENCES[0].ids, TINY_SENTENCES[0].n_ids, collect, &hello) == SNT_TINY_E_ARG,
              "synthesize before begin refused");
    }
    if (argc > 1) {
        char path[1024];
        std::snprintf(path, sizeof path, "%s/t0s0.audio", argv[1]);
        FILE *f = std::fopen(path, "rb");
        if (!f) {
            std::printf("FAIL: cannot open %s\n", path);
            return 1;
        }
        std::vector<float> ref(hello.size() + 1);
        size_t got = std::fread(ref.data(), sizeof(float), ref.size(), f);
        std::fclose(f);
        check(got == hello.size(), "reference length == 'Hello world.' length");
        if (got == hello.size()) {
            double sa = 0, sr = 0, saa = 0, srr = 0, sar = 0;
            const double n = (double)got;
            for (size_t i = 0; i < got; i++) {
                sa += hello[i];
                sr += ref[i];
                saa += (double)hello[i] * hello[i];
                srr += (double)ref[i] * ref[i];
                sar += (double)hello[i] * ref[i];
            }
            double corr = (sar - sa * sr / n) / std::sqrt((saa - sa * sa / n) * (srr - sr * sr / n));
            std::printf("'Hello world.' vs numpy reference t0s0: 1-corr %.3g\n", 1.0 - corr);
            check(corr >= 0.999, "corr vs reference");
        }
    }
    if (g_fail) {
        std::printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
