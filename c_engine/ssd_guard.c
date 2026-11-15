/*
 * ssd_guard.c — Zero-Malloc, Float-Free, Branchless Constant-Time C11 Engine
 *
 * Strictly freestanding implementation:
 *   - Headers: <stdint.h>, <stddef.h>, <stdbool.h> ONLY (via ssd_guard.h).
 *   - Zero dynamic memory allocation.
 *   - Zero floating-point operations.
 *   - Zero data-dependent branches or early-exit sparsity shortcuts.
 *   - Zero data-dependent LUT memory indexing (full 256-entry masked scan).
 */

#include "ssd_guard.h"
#include "weights_blob.h"

_Static_assert(
    (sizeof(ssd_guard_ctx_t) + sizeof(SSD_GUARD_WEIGHTS_BLOB)) < SSD_GUARD_SRAM_BUDGET_BYTES,
    "Static SRAM arena + ternary weight blob must strictly fit under 192 KB"
);

/* Mandatory branchless ternary weight decode: 0b00->0, 0b01->+1, 0b10->-1 */
static inline int8_t decode_trit(uint8_t code) {
    int8_t pos = (int8_t)(code & 1u);
    int8_t neg = (int8_t)((code >> 1u) & 1u);
    return (int8_t)(pos - neg);
}

/* Unpack n_packed bytes into 4 * n_packed signed trits in dst (fixed loop count) */
static inline void unpack_trit_row(const uint8_t *packed, size_t n_packed, int8_t *dst) {
    for (size_t k = 0u; k < n_packed; ++k) {
        uint8_t byte_val = packed[k];
        size_t base = k << 2u;
        dst[base + 0u] = decode_trit(byte_val & 3u);
        dst[base + 1u] = decode_trit((uint8_t)(byte_val >> 2u) & 3u);
        dst[base + 2u] = decode_trit((uint8_t)(byte_val >> 4u) & 3u);
        dst[base + 3u] = decode_trit((uint8_t)(byte_val >> 6u) & 3u);
    }
}

/* Mandatory branchless Clipped ReLU in [0, 127] with zero negative signed shifts */
static inline int8_t clipped_relu(int32_t acc, int32_t bias, uint8_t shift) {
    int32_t sum = acc + bias;
    uint32_t pos_mask = 0u - (uint32_t)(sum > 0);
    uint32_t pos = ((uint32_t)sum) & pos_mask;
    uint32_t shifted = pos >> shift;
    uint32_t over_mask = 0u - (uint32_t)(shifted > 127u);
    uint32_t clamped = (shifted & ~over_mask) | (127u & over_mask);
    return (int8_t)clamped;
}

/* Branchless signed 8-bit maximum */
static inline int8_t branchless_max_i8(int8_t a, int8_t b) {
    uint8_t gt_mask = (uint8_t)(0u - (uint32_t)(b > a));
    return (int8_t)(((uint8_t)a & (uint8_t)(~gt_mask)) | ((uint8_t)b & gt_mask));
}

/* Branchless 32-bit signed clamp into [lo, hi] */
static inline int32_t branchless_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    uint32_t lt_mask = 0u - (uint32_t)(x < lo);
    int32_t m1 = (int32_t)((((uint32_t)x) & ~lt_mask) | (((uint32_t)lo) & lt_mask));
    uint32_t gt_mask = 0u - (uint32_t)(m1 > hi);
    return (int32_t)((((uint32_t)m1) & ~gt_mask) | (((uint32_t)hi) & gt_mask));
}

/* Cache-oblivious constant-time piecewise-linear LUT interpolation */
static uint16_t lookup_prob_constant_time(int32_t logit_attack) {
    int32_t clamped = branchless_clamp_i32(
        logit_attack,
        SSD_GUARD_LUT_MIN_LOGIT,
        SSD_GUARD_LUT_MIN_LOGIT + 510
    );
    uint32_t shifted = (uint32_t)(clamped - SSD_GUARD_LUT_MIN_LOGIT); /* [0..510] */
    uint32_t idx = shifted >> SSD_GUARD_LUT_STEP_SHIFT;               /* [0..255] */
    uint32_t idx_next = idx + (uint32_t)(idx < 255u);                 /* min(idx+1, 255) */
    uint32_t rem = shifted & ((1u << SSD_GUARD_LUT_STEP_SHIFT) - 1u); /* {0, 1} */
    uint32_t step = 1u << SSD_GUARD_LUT_STEP_SHIFT;                   /* 2 */

    uint32_t v0 = 0u;
    uint32_t v1 = 0u;
    for (uint32_t k = 0u; k < 256u; ++k) {
        uint32_t val = (uint32_t)SSD_GUARD_PROB_LUT[k];
        uint32_t m0 = 0u - (uint32_t)(k == idx);
        uint32_t m1 = 0u - (uint32_t)(k == idx_next);
        v0 |= (val & m0);
        v1 |= (val & m1);
    }

    return (uint16_t)(((v0 * (step - rem)) + (v1 * rem)) >> SSD_GUARD_LUT_STEP_SHIFT);
}

/*
 * Dense sequence projection helper: Y[128][out_dim] = ClippedReLU((X * W + b) >> s)
 * Uses 4x sequence tiling and 32-element int16 sub-accumulators (|sum| <= 32*127 = 4064)
 * for portable auto-vectorization with mathematically identical integer sums and zero branches.
 */
static void project_seq_ternary(
    const int8_t * restrict x_seq,
    size_t in_dim,
    size_t out_dim,
    const uint8_t * restrict w_packed_out_major,
    const int32_t * restrict bias,
    const uint8_t * restrict shift,
    int8_t * restrict w_scratch,
    int8_t * restrict y_seq
) {
    size_t packed_per_col = in_dim >> 2u;
    for (size_t c = 0u; c < out_dim; ++c) {
        unpack_trit_row(w_packed_out_major + (c * packed_per_col), packed_per_col, w_scratch);
        int32_t b_c = bias[c];
        uint8_t s_c = shift[c];

        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; t += 4u) {
            const int8_t * restrict x0 = x_seq + ((t + 0u) * in_dim);
            const int8_t * restrict x1 = x_seq + ((t + 1u) * in_dim);
            const int8_t * restrict x2 = x_seq + ((t + 2u) * in_dim);
            const int8_t * restrict x3 = x_seq + ((t + 3u) * in_dim);
            int32_t acc0 = 0;
            int32_t acc1 = 0;
            int32_t acc2 = 0;
            int32_t acc3 = 0;

            for (size_t blk = 0u; blk < in_dim; blk += 32u) {
                int16_t s0 = 0;
                int16_t s1 = 0;
                int16_t s2 = 0;
                int16_t s3 = 0;
                for (size_t k = 0u; k < 32u; ++k) {
                    int16_t wv = (int16_t)w_scratch[blk + k];
                    s0 = (int16_t)(s0 + ((int16_t)x0[blk + k] * wv));
                    s1 = (int16_t)(s1 + ((int16_t)x1[blk + k] * wv));
                    s2 = (int16_t)(s2 + ((int16_t)x2[blk + k] * wv));
                    s3 = (int16_t)(s3 + ((int16_t)x3[blk + k] * wv));
                }
                acc0 += (int32_t)s0;
                acc1 += (int32_t)s1;
                acc2 += (int32_t)s2;
                acc3 += (int32_t)s3;
            }

            y_seq[((t + 0u) * out_dim) + c] = clipped_relu(acc0, b_c, s_c);
            y_seq[((t + 1u) * out_dim) + c] = clipped_relu(acc1, b_c, s_c);
            y_seq[((t + 2u) * out_dim) + c] = clipped_relu(acc2, b_c, s_c);
            y_seq[((t + 3u) * out_dim) + c] = clipped_relu(acc3, b_c, s_c);
        }
    }
}

SSD_GUARD_API void ssd_guard_init(ssd_guard_ctx_t *ctx) {
    uint8_t *raw = (uint8_t *)ctx;
    for (size_t i = 0u; i < sizeof(ssd_guard_ctx_t); ++i) {
        raw[i] = 0u;
    }
}

SSD_GUARD_API void ssd_guard_reset_carry(ssd_guard_ctx_t *ctx) {
    for (size_t i = 0u; i < SSD_GUARD_CARRY_DIM; ++i) {
        ctx->carry[i] = 0;
    }
}

SSD_GUARD_API size_t ssd_guard_sizeof_ctx(void) {
    return sizeof(ssd_guard_ctx_t);
}

SSD_GUARD_API size_t ssd_guard_sizeof_weights(void) {
    return sizeof(SSD_GUARD_WEIGHTS_BLOB);
}

SSD_GUARD_API size_t ssd_guard_total_sram_bytes(void) {
    return sizeof(ssd_guard_ctx_t) + sizeof(SSD_GUARD_WEIGHTS_BLOB);
}

SSD_GUARD_API void ssd_guard_infer_window(
    ssd_guard_ctx_t *ctx,
    const int8_t *x_window,
    bool update_carry,
    ssd_guard_result_t *out_result
) {
    /* =====================================================================
     * LAYER 1: Soft-TCAM Grammar Bank (128 x 1056) -> H^(1) (128 x 256)
     * ===================================================================== */
    project_seq_ternary(
        x_window,
        SSD_GUARD_D_IN,
        SSD_GUARD_L1_OUT,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W1],
        SSD_GUARD_B1,
        SSD_GUARD_S1,
        ctx->w_col,
        &ctx->h1[0][0]
    );

    /* Scale telemetry bits x_t[1024..1055] by 64 into {-64, +64} */
    for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
        const int8_t *telem_in = x_window + (t * SSD_GUARD_D_IN) + 1024u;
        for (size_t m = 0u; m < SSD_GUARD_TELEM_DIM; ++m) {
            ctx->telem_scaled[t][m] = (int8_t)((int32_t)telem_in[m] * 64);
        }
    }

    /* =====================================================================
     * LAYER 2: Differential State-Transition Logic Gates (128 x 288 -> 128 x 128)
     * ===================================================================== */
    {
        const uint8_t *w2_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W2];
        size_t packed_per_col = SSD_GUARD_L2_IN >> 2u; /* 72 bytes */
        for (size_t c = 0u; c < SSD_GUARD_L2_OUT; ++c) {
            unpack_trit_row(w2_base + (c * packed_per_col), packed_per_col, ctx->w_col);
            const int8_t * restrict w_h1 = &ctx->w_col[0];
            const int8_t * restrict w_tm = &ctx->w_col[SSD_GUARD_L1_OUT];
            int32_t b_c = SSD_GUARD_B2[c];
            uint8_t s_c = SSD_GUARD_S2[c];

            for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; t += 4u) {
                const int8_t * restrict h1_0 = ctx->h1[t + 0u];
                const int8_t * restrict h1_1 = ctx->h1[t + 1u];
                const int8_t * restrict h1_2 = ctx->h1[t + 2u];
                const int8_t * restrict h1_3 = ctx->h1[t + 3u];
                int32_t acc0 = 0;
                int32_t acc1 = 0;
                int32_t acc2 = 0;
                int32_t acc3 = 0;

                for (size_t blk = 0u; blk < SSD_GUARD_L1_OUT; blk += 32u) {
                    int16_t s0 = 0;
                    int16_t s1 = 0;
                    int16_t s2 = 0;
                    int16_t s3 = 0;
                    for (size_t k = 0u; k < 32u; ++k) {
                        int16_t wv = (int16_t)w_h1[blk + k];
                        s0 = (int16_t)(s0 + ((int16_t)h1_0[blk + k] * wv));
                        s1 = (int16_t)(s1 + ((int16_t)h1_1[blk + k] * wv));
                        s2 = (int16_t)(s2 + ((int16_t)h1_2[blk + k] * wv));
                        s3 = (int16_t)(s3 + ((int16_t)h1_3[blk + k] * wv));
                    }
                    acc0 += (int32_t)s0;
                    acc1 += (int32_t)s1;
                    acc2 += (int32_t)s2;
                    acc3 += (int32_t)s3;
                }

                {
                    const int8_t * restrict tm_0 = ctx->telem_scaled[t + 0u];
                    const int8_t * restrict tm_1 = ctx->telem_scaled[t + 1u];
                    const int8_t * restrict tm_2 = ctx->telem_scaled[t + 2u];
                    const int8_t * restrict tm_3 = ctx->telem_scaled[t + 3u];
                    int16_t s0 = 0;
                    int16_t s1 = 0;
                    int16_t s2 = 0;
                    int16_t s3 = 0;
                    for (size_t m = 0u; m < SSD_GUARD_TELEM_DIM; ++m) {
                        int16_t wv = (int16_t)w_tm[m];
                        s0 = (int16_t)(s0 + ((int16_t)tm_0[m] * wv));
                        s1 = (int16_t)(s1 + ((int16_t)tm_1[m] * wv));
                        s2 = (int16_t)(s2 + ((int16_t)tm_2[m] * wv));
                        s3 = (int16_t)(s3 + ((int16_t)tm_3[m] * wv));
                    }
                    acc0 += (int32_t)s0;
                    acc1 += (int32_t)s1;
                    acc2 += (int32_t)s2;
                    acc3 += (int32_t)s3;
                }

                ctx->h2[t + 0u][c] = clipped_relu(acc0, b_c, s_c);
                ctx->h2[t + 1u][c] = clipped_relu(acc1, b_c, s_c);
                ctx->h2[t + 2u][c] = clipped_relu(acc2, b_c, s_c);
                ctx->h2[t + 3u][c] = clipped_relu(acc3, b_c, s_c);
            }
        }
    }

    /* =====================================================================
     * LAYER 3A: 4-Head Causal Thresholded Integer Attention + Residual
     * ===================================================================== */
    project_seq_ternary(
        &ctx->h2[0][0],
        SSD_GUARD_L2_OUT,
        SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WQ],
        SSD_GUARD_BQ,
        SSD_GUARD_SQ,
        ctx->w_col,
        &ctx->q[0][0]
    );
    project_seq_ternary(
        &ctx->h2[0][0],
        SSD_GUARD_L2_OUT,
        SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WK],
        SSD_GUARD_BK,
        SSD_GUARD_SK,
        ctx->w_col,
        &ctx->k[0][0]
    );
    project_seq_ternary(
        &ctx->h2[0][0],
        SSD_GUARD_L2_OUT,
        SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WV],
        SSD_GUARD_BV,
        SSD_GUARD_SV,
        ctx->w_col,
        &ctx->v[0][0]
    );

    /* Causal attention accumulation across heads h = 0..3 and j < t */
    for (size_t h = 0u; h < SSD_GUARD_ATTN_HEADS; ++h) {
        size_t c0 = h * SSD_GUARD_HEAD_DIM;
        int32_t neg_theta = -SSD_GUARD_THETA_ATTN[h];
        uint8_t s_score = SSD_GUARD_S_ATTN_SCORE[h];
        uint8_t s_ctx = SSD_GUARD_S_ATTN_CTX[h];

        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            int32_t head_acc[SSD_GUARD_HEAD_DIM];
            for (size_t m = 0u; m < SSD_GUARD_HEAD_DIM; ++m) {
                head_acc[m] = 0;
            }
            const int8_t *q_t = &ctx->q[t][c0];

            for (size_t j = 0u; j < t; ++j) {
                const int8_t *k_j = &ctx->k[j][c0];
                const int8_t *v_j = &ctx->v[j][c0];
                int32_t dot = 0;
                for (size_t m = 0u; m < SSD_GUARD_HEAD_DIM; ++m) {
                    dot += (int32_t)q_t[m] * (int32_t)k_j[m];
                }
                int32_t score = (int32_t)clipped_relu(dot, neg_theta, s_score);
                for (size_t m = 0u; m < SSD_GUARD_HEAD_DIM; ++m) {
                    head_acc[m] += score * (int32_t)v_j[m];
                }
            }

            for (size_t m = 0u; m < SSD_GUARD_HEAD_DIM; ++m) {
                ctx->ctx[t][c0 + m] = clipped_relu(head_acc[m], 0, s_ctx);
            }
        }
    }

    /* Output projection W_O -> H3[:, 0..63] */
    {
        const uint8_t *wo_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WO];
        size_t packed_per_col = SSD_GUARD_ATTN_DIM >> 2u; /* 16 bytes */
        for (size_t c = 0u; c < SSD_GUARD_ATTN_DIM; ++c) {
            unpack_trit_row(wo_base + (c * packed_per_col), packed_per_col, ctx->w_col);
            int32_t b_c = SSD_GUARD_BO[c];
            uint8_t s_c = SSD_GUARD_SO[c];
            for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
                const int8_t *ctx_row = ctx->ctx[t];
                int32_t acc = 0;
                for (size_t r = 0u; r < SSD_GUARD_ATTN_DIM; ++r) {
                    acc += (int32_t)ctx_row[r] * (int32_t)ctx->w_col[r];
                }
                ctx->h3[t][c] = clipped_relu(acc, b_c, s_c);
            }
        }
    }

    /* Residual projection W_R -> H3[:, 64..95] */
    {
        const uint8_t *wr_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WR];
        size_t packed_per_col = SSD_GUARD_L2_OUT >> 2u; /* 32 bytes */
        for (size_t c = 0u; c < SSD_GUARD_RES_DIM; ++c) {
            unpack_trit_row(wr_base + (c * packed_per_col), packed_per_col, ctx->w_col);
            int32_t b_c = SSD_GUARD_BR[c];
            uint8_t s_c = SSD_GUARD_SR[c];
            for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
                const int8_t *h2_row = ctx->h2[t];
                int32_t acc = 0;
                for (size_t r = 0u; r < SSD_GUARD_L2_OUT; ++r) {
                    acc += (int32_t)h2_row[r] * (int32_t)ctx->w_col[r];
                }
                ctx->h3[t][64u + c] = clipped_relu(acc, b_c, s_c);
            }
        }
    }

    /* =====================================================================
     * LAYER 3B: Causal 1D Stride Convolution Bank -> H3[:, 96..111]
     * ===================================================================== */
    {
        const uint8_t *wconv_ptr = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W_CONV];
        size_t packed_per_tap = SSD_GUARD_CONV_IN >> 2u; /* 12 bytes */

        for (size_t out_c = 0u; out_c < SSD_GUARD_CONV_OUT; ++out_c) {
            for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
                ctx->conv_acc[t] = 0;
            }
            for (size_t lag = 0u; lag < SSD_GUARD_CONV_K; ++lag) {
                unpack_trit_row(wconv_ptr, packed_per_tap, ctx->w_col);
                wconv_ptr += packed_per_tap;

                for (size_t t = lag; t < SSD_GUARD_SEQ_LEN; ++t) {
                    const int8_t *h2_past = ctx->h2[t - lag];
                    int32_t dot = 0;
                    for (size_t ic = 0u; ic < SSD_GUARD_CONV_IN; ++ic) {
                        uint8_t src_ch = SSD_GUARD_CONV_IN_IDX[ic];
                        dot += (int32_t)h2_past[src_ch] * (int32_t)ctx->w_col[ic];
                    }
                    ctx->conv_acc[t] += dot;
                }
            }
            int32_t b_c = SSD_GUARD_B_CONV[out_c];
            uint8_t s_c = SSD_GUARD_S_CONV[out_c];
            for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
                ctx->h3[t][96u + out_c] = clipped_relu(ctx->conv_acc[t], b_c, s_c);
            }
        }
    }

    /* =====================================================================
     * LAYER 4: Sequence Pooling, Recurrent Carry & Calibrated Head
     * ===================================================================== */
    /* 1. Sum-pool u_w[0..47]=H3[:,0..47], u_w[48..79]=H3[:,64..95], u_w[80..95]=H3[:,96..111] */
    for (size_t c = 0u; c < 48u; ++c) {
        int32_t sum = 0;
        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            sum += (int32_t)ctx->h3[t][c];
        }
        ctx->u_w[c] = clipped_relu(sum, 0, SSD_GUARD_S_POOL[c]);
    }
    for (size_t c = 0u; c < 32u; ++c) {
        int32_t sum = 0;
        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            sum += (int32_t)ctx->h3[t][64u + c];
        }
        ctx->u_w[48u + c] = clipped_relu(sum, 0, SSD_GUARD_S_POOL[48u + c]);
    }
    for (size_t c = 0u; c < 16u; ++c) {
        int32_t sum = 0;
        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            sum += (int32_t)ctx->h3[t][96u + c];
        }
        ctx->u_w[80u + c] = clipped_relu(sum, 0, SSD_GUARD_S_POOL[80u + c]);
    }

    /* 2. Max-pool u_w[96..111]=H3[:,48..63], u_w[112..119]=H3[:,88..95], u_w[120..127]=H3[:,96..103] */
    for (size_t c = 0u; c < 16u; ++c) {
        int8_t mx = 0;
        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            mx = branchless_max_i8(mx, ctx->h3[t][48u + c]);
        }
        ctx->u_w[96u + c] = mx;
    }
    for (size_t c = 0u; c < 8u; ++c) {
        int8_t mx_r = 0;
        int8_t mx_c = 0;
        for (size_t t = 0u; t < SSD_GUARD_SEQ_LEN; ++t) {
            mx_r = branchless_max_i8(mx_r, ctx->h3[t][88u + c]);
            mx_c = branchless_max_i8(mx_c, ctx->h3[t][96u + c]);
        }
        ctx->u_w[112u + c] = mx_r;
        ctx->u_w[120u + c] = mx_c;
    }

    /* 3. Recurrent carry r_w in [0, 127]^16 */
    int8_t r_next[SSD_GUARD_CARRY_DIM];
    uint8_t commit_mask = (uint8_t)(0u - (uint32_t)(update_carry ? 1u : 0u));
    for (size_t i = 0u; i < SSD_GUARD_CARRY_DIM; ++i) {
        uint32_t r_prev = (uint32_t)(uint8_t)ctx->carry[i];
        int32_t decayed = (int32_t)((15u * r_prev) >> 4u);

        uint8_t src_idx = SSD_GUARD_CARRY_SRC_IDX[i];
        int32_t src_val = (int32_t)ctx->u_w[src_idx];
        int32_t trig_raw = (int32_t)(((uint32_t)(src_val * (int32_t)SSD_GUARD_CARRY_SRC_GAIN[i]))
                                     >> SSD_GUARD_CARRY_SRC_SHIFT[i]);
        int32_t trig = branchless_clamp_i32(trig_raw, 0, (int32_t)SSD_GUARD_CARRY_SRC_CAP[i]);

        r_next[i] = clipped_relu(decayed + trig, 0, 0u);
        ctx->carry[i] = (int8_t)(
            (((uint8_t)r_next[i]) & commit_mask) |
            (((uint8_t)ctx->carry[i]) & (uint8_t)(~commit_mask))
        );
    }

    /* 4. Final projections W4a (144 -> 64) and W4b (64 -> 8) */
    {
        const uint8_t *w4a_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W4A];
        size_t packed_per_col = SSD_GUARD_L4_IN >> 2u; /* 36 bytes */
        for (size_t c = 0u; c < SSD_GUARD_L4_HID; ++c) {
            unpack_trit_row(w4a_base + (c * packed_per_col), packed_per_col, ctx->w_col);
            int32_t acc = 0;
            for (size_t r = 0u; r < SSD_GUARD_POOL_DIM; ++r) {
                acc += (int32_t)ctx->u_w[r] * (int32_t)ctx->w_col[r];
            }
            for (size_t i = 0u; i < SSD_GUARD_CARRY_DIM; ++i) {
                acc += (int32_t)r_next[i] * (int32_t)ctx->w_col[SSD_GUARD_POOL_DIM + i];
            }
            ctx->h4[c] = clipped_relu(acc, SSD_GUARD_B4A[c], SSD_GUARD_S4A[c]);
        }
    }

    {
        const uint8_t *w4b_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W4B];
        size_t packed_per_col = SSD_GUARD_L4_HID >> 2u; /* 16 bytes */
        for (size_t c = 0u; c < SSD_GUARD_L4_OUT; ++c) {
            unpack_trit_row(w4b_base + (c * packed_per_col), packed_per_col, ctx->w_col);
            int32_t acc = SSD_GUARD_B4B[c];
            for (size_t r = 0u; r < SSD_GUARD_L4_HID; ++r) {
                acc += (int32_t)ctx->h4[r] * (int32_t)ctx->w_col[r];
            }
            ctx->logits[c] = acc;
        }
    }

    /* Branchless argmax over workload classes 0..6 */
    int32_t best_val = ctx->logits[0];
    uint32_t best_cls = 0u;
    for (uint32_t c = 1u; c < 7u; ++c) {
        uint32_t gt = 0u - (uint32_t)(ctx->logits[c] > best_val);
        best_val = (int32_t)((((uint32_t)best_val) & ~gt) | (((uint32_t)ctx->logits[c]) & gt));
        best_cls = (best_cls & ~gt) | (c & gt);
    }

    uint16_t prob_u16 = lookup_prob_constant_time(ctx->logits[7]);
    ctx->prob_attack_u16 = prob_u16;
    ctx->predicted_class = (uint8_t)best_cls;

    if (out_result != NULL) {
        for (size_t c = 0u; c < SSD_GUARD_L4_OUT; ++c) {
            out_result->logits[c] = ctx->logits[c];
        }
        out_result->prob_attack_u16 = prob_u16;
        out_result->predicted_class = (uint8_t)best_cls;
        out_result->is_yellow_or_above = (uint8_t)(prob_u16 >= SSD_GUARD_YELLOW_PROB_U16);
        out_result->is_red_threshold = (uint8_t)(prob_u16 >= SSD_GUARD_RED_PROB_U16);
    }
}
