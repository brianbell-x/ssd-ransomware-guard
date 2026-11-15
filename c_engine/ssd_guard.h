/*
 * ssd_guard.h — Bare-Metal Freestanding C11 Ternary NVMe Controller Guard API
 *
 * Strict Freestanding Discipline:
 *   - Permitted headers: <stdint.h>, <stddef.h>, <stdbool.h> ONLY.
 *   - Zero dynamic allocation (no malloc/calloc/realloc/free).
 *   - Zero floating-point types or operations (no float/double).
 *   - Fixed-size caller-allocated SRAM arena (< 192 KB including weights).
 */

#ifndef SSD_GUARD_H
#define SSD_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define SSD_GUARD_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define SSD_GUARD_API __attribute__((visibility("default")))
#else
#define SSD_GUARD_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Architectural geometry constants */
#define SSD_GUARD_SEQ_LEN        128u
#define SSD_GUARD_D_IN           1060u
#define SSD_GUARD_L1_OUT         256u
#define SSD_GUARD_TELEM_DIM      36u
#define SSD_GUARD_L2_IN          292u
#define SSD_GUARD_L2_OUT         128u
#define SSD_GUARD_ATTN_HEADS     4u
#define SSD_GUARD_HEAD_DIM       16u
#define SSD_GUARD_ATTN_DIM       64u
#define SSD_GUARD_RES_DIM        32u
#define SSD_GUARD_CONV_IN        48u
#define SSD_GUARD_CONV_OUT       16u
#define SSD_GUARD_CONV_K         16u
#define SSD_GUARD_L3_OUT         112u
#define SSD_GUARD_POOL_DIM       128u
#define SSD_GUARD_CARRY_DIM      16u
#define SSD_GUARD_L4_IN          144u
#define SSD_GUARD_L4_HID         64u
#define SSD_GUARD_L4_OUT         8u

#define SSD_GUARD_SRAM_BUDGET_BYTES (192u * 1024u)

/* Fixed-point [0..65535] probability thresholds */
#define SSD_GUARD_YELLOW_PROB_U16 42598u /* round(0.65 * 65535) */
#define SSD_GUARD_RED_PROB_U16    62915u /* round(0.96 * 65535) */

/*
 * Static caller-allocated controller inference arena (~95.6 KB).
 * Retains persistent recurrent carry state across 10-25ms micro-batch windows
 * and stores all intermediate activations for deterministic inspection.
 */
typedef struct ssd_guard_ctx {
    /* Persistent recurrent low-and-slow sleeper carry state r_w in [0, 127]^16 */
    int8_t carry[SSD_GUARD_CARRY_DIM];

    /* Layer 1 output H^(1) in [0, 127]^(128 x 256) */
    int8_t h1[SSD_GUARD_SEQ_LEN][SSD_GUARD_L1_OUT];

    /* Scaled telemetry pre-activations in {-64, +64}^(128 x 36) */
    int8_t telem_scaled[SSD_GUARD_SEQ_LEN][SSD_GUARD_TELEM_DIM];

    /* Layer 2 output H^(2) in [0, 127]^(128 x 128) */
    int8_t h2[SSD_GUARD_SEQ_LEN][SSD_GUARD_L2_OUT];

    /* Layer 3A causal attention projections & context in [0, 127]^(128 x 64) */
    int8_t q[SSD_GUARD_SEQ_LEN][SSD_GUARD_ATTN_DIM];
    int8_t k[SSD_GUARD_SEQ_LEN][SSD_GUARD_ATTN_DIM];
    int8_t v[SSD_GUARD_SEQ_LEN][SSD_GUARD_ATTN_DIM];
    int8_t ctx[SSD_GUARD_SEQ_LEN][SSD_GUARD_ATTN_DIM];

    /* Layer 3 concatenated output H^(3) = [A_out(64), R_out(32), C_out(16)] (128 x 112) */
    int8_t h3[SSD_GUARD_SEQ_LEN][SSD_GUARD_L3_OUT];

    /* Layer 4 pooled window summary u_w in [0, 127]^128 */
    int8_t u_w[SSD_GUARD_POOL_DIM];

    /* Layer 4 hidden activations h^(4) in [0, 127]^64 */
    int8_t h4[SSD_GUARD_L4_HID];

    /* Final 8 raw integer logits (0..6 classes, 7 = Destructive_Intent_Logit) */
    int32_t logits[SSD_GUARD_L4_OUT];

    /* Unpacked single-column ternary weight scratchpad (max 1056 trits = 1,056 B) */
    int8_t w_col[SSD_GUARD_D_IN];

    /* Convolution per-channel sequence accumulator scratchpad (128 * 4 = 512 B) */
    int32_t conv_acc[SSD_GUARD_SEQ_LEN];

    /* Calibrated fixed-point attack probability [0..65535] */
    uint16_t prob_attack_u16;
    uint8_t predicted_class;
    uint8_t reserved_pad;
} ssd_guard_ctx_t;

/* Result summary returned per 128-event micro-batch window */
typedef struct ssd_guard_result {
    int32_t logits[SSD_GUARD_L4_OUT];
    uint16_t prob_attack_u16;
    uint8_t predicted_class;
    uint8_t is_yellow_or_above;
    uint8_t is_red_threshold;
} ssd_guard_result_t;

SSD_GUARD_API void ssd_guard_init(ssd_guard_ctx_t *ctx);
SSD_GUARD_API void ssd_guard_reset_carry(ssd_guard_ctx_t *ctx);

/*
 * Execute branchless, constant-time integer inference on a 128 x 1060 bipolar
 * input window x_window (row-major int8_t[128 * 1060], values in {-1, +1}).
 * If update_carry is true, commits r_w into ctx->carry.
 */
SSD_GUARD_API void ssd_guard_infer_window(
    ssd_guard_ctx_t *ctx,
    const int8_t *x_window,
    bool update_carry,
    ssd_guard_result_t *out_result
);

/*
 * Bounded 256-entry direct-mapped DMA repeat-match detector over 4KB page body
 * offsets i in [64..4092] (4029 tokens, window <= 832, full 4-byte match).
 */
SSD_GUARD_API uint16_t ssd_guard_dma_repeat_body_hits(const uint8_t *page_4k);
SSD_GUARD_API uint16_t ssd_guard_dma_repeat_prefix2k_hits(const uint8_t *page_4k);

/* Query static compile-time memory sizes for SRAM budget verification */
SSD_GUARD_API size_t ssd_guard_sizeof_ctx(void);
SSD_GUARD_API size_t ssd_guard_sizeof_weights(void);
SSD_GUARD_API size_t ssd_guard_total_sram_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* SSD_GUARD_H */
