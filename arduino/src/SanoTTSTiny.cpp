/* SanoTTSTiny.cpp -- see SanoTTSTiny.h for the contract. */
#include "SanoTTSTiny.h"

#include <cmath>
#include <string.h>

SanoTTSTiny::SanoTTSTiny() : arena_(nullptr), arena_bytes_(0), max_ids_(0), ready_(false) {
    memset(&model_, 0, sizeof model_);
    snt_tiny_default_params(&params_);
}

/* Largest n with arena_bytes(n, chunk) <= arena_bytes_, or 0. The size is
 * monotonic in n, so a binary search over [1, 65535] is exact. */
int SanoTTSTiny::fitIds(int chunk_samples) const {
    size_t need = 0;
    int lo = 0, hi = 65535;
    if (snt_tiny_arena_bytes(&model_, 1, chunk_samples, &need) != SNT_TINY_OK || need > arena_bytes_) return 0;
    lo = 1;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if (snt_tiny_arena_bytes(&model_, mid, chunk_samples, &need) == SNT_TINY_OK && need <= arena_bytes_)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

int SanoTTSTiny::begin(const void *blob, size_t blob_bytes, void *arena, size_t arena_bytes) {
    ready_ = false;
    max_ids_ = 0;
    if (blob == nullptr || arena == nullptr) return SNT_TINY_E_ARG;
    int rc = snt_tiny_load(&model_, blob, blob_bytes);
    if (rc != SNT_TINY_OK) return rc;
    arena_ = arena;
    arena_bytes_ = arena_bytes;
    max_ids_ = fitIds(params_.chunk_samples);
    if (max_ids_ < 1) return SNT_TINY_E_ARENA;
    ready_ = true;
    return SNT_TINY_OK;
}

int SanoTTSTiny::setLengthScale(float length_scale) {
    if (!std::isfinite(length_scale) || !(length_scale > 0.0f)) return SNT_TINY_E_PARAM;
    params_.length_scale = length_scale;
    return SNT_TINY_OK;
}

int SanoTTSTiny::setChunkSamples(int chunk_samples) {
    if (chunk_samples < 1 || chunk_samples > SNT_TINY_MAX_CHUNK) return SNT_TINY_E_PARAM;
    if (ready_) {
        int fit = fitIds(chunk_samples);
        if (fit < 1) return SNT_TINY_E_ARENA;
        max_ids_ = fit;
    }
    params_.chunk_samples = chunk_samples;
    return SNT_TINY_OK;
}

int SanoTTSTiny::synthesize(const int32_t *ids, int n_ids, PcmCallback cb, void *user, snt_tiny_stats *stats) {
    if (!ready_) return SNT_TINY_E_ARG;
    return snt_tiny_synthesize(&model_, &params_, arena_, arena_bytes_, ids, n_ids, cb, user, stats);
}

int SanoTTSTiny::arenaBytes(const void *blob, size_t blob_bytes, int max_ids, int chunk_samples,
                            size_t *bytes_out) {
    snt_tiny_model m;
    int rc = snt_tiny_load(&m, blob, blob_bytes);
    if (rc != SNT_TINY_OK) return rc;
    return snt_tiny_arena_bytes(&m, max_ids, chunk_samples, bytes_out);
}
