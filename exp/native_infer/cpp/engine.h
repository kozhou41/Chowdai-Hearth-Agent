#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct HpEngine HpEngine;
typedef struct HpModel HpModel;
typedef struct HpPrepared HpPrepared;
typedef struct HpPending HpPending;

typedef struct {
    int64_t n_heads, state_layers, max_comp, unknown_card_id_start, delta_arch, vocab_size;
    int64_t history_layers, max_events; // zero layers means history_mode=none
} HpConfig; // 0 means no remap / no delta. vocab_size excludes padding.
typedef struct {
    const char *name;
    const int64_t *shape;
    size_t rank, offset, nbytes;
} HpTensor;
typedef struct {
    double h2d_ms, forward_ms, d2h_ms, replay_ms;
    uint64_t retries, nonfinite, captures, replays, cuda_reserved, cuda_allocated, retry_batches;
    uint64_t graph_bucket_rows;
    double capture_ms, retry_ms, pack_ms;
} HpStats;
enum {
    HP_BATCH_TRUSTED_VALIDATED = 1,
    HP_BATCH_PAIRED_TOKENS = 2, // original request had tokens, even if this split has none
};
typedef struct {
    const uint8_t *data;
    size_t nbytes, rows;
    int32_t precision; // 0 = fp32, 1 = fp16, 2 = bf16
    uint32_t flags; // hp_prepare only. Synchronous callers always validate.
    double margin;
    float *output;
    size_t output_len; // float count, including padding
} HpBatch;

// Handles and descriptors are borrowed unless returned via out. Release all
// models before their engine. On failure, free the optional message once.
int hp_engine_create(int32_t device, HpEngine **out, char **error);
int hp_model_load(HpEngine *, const HpConfig *, const HpTensor *, size_t count,
                  const uint8_t *weights, size_t nbytes, HpModel **out, char **error);
int hp_model_release(HpModel *, char **error);
int hp_engine_release(HpEngine *, char **error);
int hp_infer_policy_value(HpModel *, const HpBatch *, char **error);
int hp_infer_value(HpModel *, const HpBatch *, char **error);
int hp_infer_delta(HpModel *, const HpBatch *, char **error);
int hp_infer_clock(HpModel *, const HpBatch *, char **error);
// The caller retains the model and both buffers until release. A successful
// poll with ready=1 publishes the entire output, including FP32 retries.
int hp_prepare(HpModel *, const HpBatch *, int32_t op, int32_t eager,
               HpPrepared **out, char **error);
// Launch consumes the prepared handle even on failure. Release only unlaunched handles.
int hp_launch(HpPrepared *, int32_t overlap_streams, HpPending **out, char **error);
int hp_prepared_release(HpPrepared *, char **error);
int hp_poll(HpPending *, int32_t *ready, HpStats *stats, char **error);
int hp_wait(HpPending *, HpStats *stats, char **error);
int hp_pending_release(HpPending *, char **error);
int hp_reset_stats(HpEngine *, char **error);
int hp_get_stats(HpEngine *, HpStats *out, char **error);
void hp_free_string(char *error);
#ifdef __cplusplus
}
#endif
