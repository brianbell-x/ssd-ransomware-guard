/*
 * ssd_guard.c — Zero-Malloc, Float-Free, Branchless Constant-Time C11 Engine
 *
 * Strictly freestanding implementation:
 *   - Headers: <stdint.h>, <stddef.h>, <stdbool.h> ONLY (via ssd_guard.h).
 *   - Zero dynamic memory allocation and zero floating-point operations.
 *   - Zero data-dependent branches or early-exit sparsity shortcuts.
 *   - Zero data-dependent LUT memory indexing (full 256-entry masked scan).
 */

#include "ssd_guard.h"
#include "weights_blob.h"

_Static_assert(
    sizeof(ssd_guard_ctx_t) + sizeof(SSD_GUARD_WEIGHTS_BLOB)
        < SSD_GUARD_SRAM_BUDGET_BYTES,
    "Static SRAM arena + ternary weight blob must strictly fit under 192 KB"
);

#define TELEM_INPUT_OFFSET 1024u
#define TELEM_SCALE_FACTOR 64
#define TILE_BLOCK_LEN 32u

#define H3_RES_COL_OFFSET 64u
#define H3_CONV_COL_OFFSET 96u

#define POOL_SUM_ATTN_COLS 48u
#define POOL_SUM_RES_OFFSET 48u
#define POOL_SUM_CONV_OFFSET 80u
#define POOL_PEAK_ATTN_OFFSET 96u
#define POOL_PEAK_RES_OFFSET 112u
#define POOL_PEAK_CONV_OFFSET 120u
#define H3_PEAK_RES_SRC_COL 88u
#define POOL_PEAK_PAIR_COLS 8u

#define LUT_TABLE_LEN 256u
#define LUT_MAX_SPAN 510

#define DMA_HASH_TABLE_LEN 256u
#define DMA_BODY_START_BYTE 64u
#define DMA_BODY_LIMIT_EXCL 4093u
#define DMA_PREFIX2K_LIMIT_EXCL 2109u
#define DMA_REPEAT_MAX_DIST 832u
#define DMA_HASH_MULTIPLIER 2654435761u

#define WORKLOAD_CLASS_COUNT 7u
#define ATTACK_LOGIT_INDEX 7u

static inline int8_t decode_trit(uint8_t code) {
    int8_t pos = (int8_t)(code & 1u);
    int8_t neg = (int8_t)((code >> 1u) & 1u);
    return (int8_t)(pos - neg);
}

static inline void unpack_trit_row(
    const uint8_t *packed, size_t n_packed, int8_t *dst
) {
    for (size_t idx = 0u; idx < n_packed; ++idx) {
        uint8_t byte_val = packed[idx];
        size_t base = idx << 2u;
        dst[base + 0u] = decode_trit(byte_val & 3u);
        dst[base + 1u] = decode_trit((uint8_t)(byte_val >> 2u) & 3u);
        dst[base + 2u] = decode_trit((uint8_t)(byte_val >> 4u) & 3u);
        dst[base + 3u] = decode_trit((uint8_t)(byte_val >> 6u) & 3u);
    }
}

static inline int8_t clipped_relu(int32_t acc, int32_t bias, uint8_t shift) {
    int32_t sum = acc + bias;
    uint32_t pos_mask = 0u - (uint32_t)(sum > 0);
    uint32_t pos = ((uint32_t)sum) & pos_mask;
    uint32_t shifted = pos >> shift;
    uint32_t over_mask = 0u - (uint32_t)(shifted > 127u);
    uint32_t clamped = (shifted & ~over_mask) | (127u & over_mask);
    return (int8_t)clamped;
}

static inline int8_t branchless_max_i8(int8_t lhs, int8_t rhs) {
    uint8_t gt_mask = (uint8_t)(0u - (uint32_t)(rhs > lhs));
    return (int8_t)(((uint8_t)lhs & (uint8_t)(~gt_mask)) | ((uint8_t)rhs & gt_mask));
}

static inline int32_t branchless_clamp_i32(int32_t val, int32_t lo_val, int32_t hi_val) {
    uint32_t lt_mask = 0u - (uint32_t)(val < lo_val);
    uint32_t flo = (((uint32_t)val) & ~lt_mask) | (((uint32_t)lo_val) & lt_mask);
    int32_t mid_val = (int32_t)flo;
    uint32_t gt_mask = 0u - (uint32_t)(mid_val > hi_val);
    return (int32_t)((((uint32_t)mid_val) & ~gt_mask) | (((uint32_t)hi_val) & gt_mask));
}

static uint16_t lookup_prob_constant_time(int32_t logit_attack) {
    int32_t clamped = branchless_clamp_i32(
        logit_attack,
        SSD_GUARD_LUT_MIN_LOGIT,
        SSD_GUARD_LUT_MIN_LOGIT + LUT_MAX_SPAN
    );
    uint32_t shifted = (uint32_t)(clamped - SSD_GUARD_LUT_MIN_LOGIT);
    uint32_t idx = shifted >> SSD_GUARD_LUT_STEP_SHIFT;
    uint32_t idx_next = idx + (uint32_t)(idx < (LUT_TABLE_LEN - 1u));
    uint32_t rem = shifted & ((1u << SSD_GUARD_LUT_STEP_SHIFT) - 1u);
    uint32_t step = 1u << SSD_GUARD_LUT_STEP_SHIFT;

    uint32_t val_lo = 0u;
    uint32_t val_hi = 0u;
    for (uint32_t slot = 0u; slot < LUT_TABLE_LEN; ++slot) {
        uint32_t entry = (uint32_t)SSD_GUARD_PROB_LUT[slot];
        uint32_t mask_lo = 0u - (uint32_t)(slot == idx);
        uint32_t mask_hi = 0u - (uint32_t)(slot == idx_next);
        val_lo |= (entry & mask_lo);
        val_hi |= (entry & mask_hi);
    }

    uint32_t interp = (val_lo * (step - rem)) + (val_hi * rem);
    return (uint16_t)(interp >> SSD_GUARD_LUT_STEP_SHIFT);
}

static inline void accum_tile4_span(
    const int8_t * restrict row0,
    const int8_t * restrict row1,
    const int8_t * restrict row2,
    const int8_t * restrict row3,
    const int8_t * restrict weights,
    size_t count,
    int32_t * restrict acc0,
    int32_t * restrict acc1,
    int32_t * restrict acc2,
    int32_t * restrict acc3
) {
    int16_t sum0 = 0;
    int16_t sum1 = 0;
    int16_t sum2 = 0;
    int16_t sum3 = 0;
    for (size_t elem = 0u; elem < count; ++elem) {
        int16_t weight = (int16_t)weights[elem];
        sum0 = (int16_t)(sum0 + ((int16_t)row0[elem] * weight));
        sum1 = (int16_t)(sum1 + ((int16_t)row1[elem] * weight));
        sum2 = (int16_t)(sum2 + ((int16_t)row2[elem] * weight));
        sum3 = (int16_t)(sum3 + ((int16_t)row3[elem] * weight));
    }
    *acc0 += (int32_t)sum0;
    *acc1 += (int32_t)sum1;
    *acc2 += (int32_t)sum2;
    *acc3 += (int32_t)sum3;
}

static inline void project_channel_tile4(
    const int8_t * restrict x_seq,
    size_t in_dim,
    size_t out_dim,
    size_t out_col,
    size_t step,
    int32_t bias_col,
    uint8_t shift_col,
    const int8_t * restrict w_scratch,
    int8_t * restrict y_seq
) {
    const int8_t * restrict row0 = x_seq + ((step + 0u) * in_dim);
    const int8_t * restrict row1 = x_seq + ((step + 1u) * in_dim);
    const int8_t * restrict row2 = x_seq + ((step + 2u) * in_dim);
    const int8_t * restrict row3 = x_seq + ((step + 3u) * in_dim);

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    int32_t acc2 = 0;
    int32_t acc3 = 0;
    size_t full_limit = in_dim & ~(size_t)(TILE_BLOCK_LEN - 1u);

    for (size_t blk = 0u; blk < full_limit; blk += TILE_BLOCK_LEN) {
        accum_tile4_span(
            row0 + blk, row1 + blk, row2 + blk, row3 + blk,
            w_scratch + blk, TILE_BLOCK_LEN,
            &acc0, &acc1, &acc2, &acc3
        );
    }
    if (full_limit < in_dim) {
        accum_tile4_span(
            row0 + full_limit, row1 + full_limit, row2 + full_limit, row3 + full_limit,
            w_scratch + full_limit, in_dim - full_limit,
            &acc0, &acc1, &acc2, &acc3
        );
    }

    y_seq[((step + 0u) * out_dim) + out_col] = clipped_relu(acc0, bias_col, shift_col);
    y_seq[((step + 1u) * out_dim) + out_col] = clipped_relu(acc1, bias_col, shift_col);
    y_seq[((step + 2u) * out_dim) + out_col] = clipped_relu(acc2, bias_col, shift_col);
    y_seq[((step + 3u) * out_dim) + out_col] = clipped_relu(acc3, bias_col, shift_col);
}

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
    for (size_t col = 0u; col < out_dim; ++col) {
        const uint8_t *packed_col = w_packed_out_major + (col * packed_per_col);
        unpack_trit_row(packed_col, packed_per_col, w_scratch);
        int32_t bias_col = bias[col];
        uint8_t shift_col = shift[col];

        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; step += 4u) {
            project_channel_tile4(
                x_seq, in_dim, out_dim, col, step,
                bias_col, shift_col, w_scratch, y_seq
            );
        }
    }
}

static inline uint32_t load_le32_unaligned(const uint8_t *buf) {
    uint32_t byte0 = (uint32_t)buf[0];
    uint32_t byte1 = (uint32_t)buf[1];
    uint32_t byte2 = (uint32_t)buf[2];
    uint32_t byte3 = (uint32_t)buf[3];
    return byte0 | (byte1 << 8u) | (byte2 << 16u) | (byte3 << 24u);
}

static uint16_t dma_repeat_scan_limit(const uint8_t *page_4k, uint32_t limit_excl) {
    uint16_t pos_tbl[DMA_HASH_TABLE_LEN];
    uint16_t tag_tbl[DMA_HASH_TABLE_LEN];
    for (uint32_t slot = 0u; slot < DMA_HASH_TABLE_LEN; ++slot) {
        pos_tbl[slot] = 0u;
        tag_tbl[slot] = 0u;
    }

    uint32_t hits = 0u;
    for (uint32_t pos = DMA_BODY_START_BYTE; pos < limit_excl; ++pos) {
        uint32_t word = load_le32_unaligned(page_4k + pos);
        uint32_t slot = (uint32_t)(word * DMA_HASH_MULTIPLIER) >> 24u;

        uint32_t cand = (uint32_t)pos_tbl[slot];
        uint32_t prev_tag = (uint32_t)tag_tbl[slot];
        uint32_t cur_tag = word & 0xFFFFu;

        uint32_t valid_cand = (uint32_t)(cand >= DMA_BODY_START_BYTE);
        uint32_t dist = pos - cand;
        uint32_t in_win = (uint32_t)(dist >= 1u) & (uint32_t)(dist <= DMA_REPEAT_MAX_DIST);
        uint32_t tag_eq = (uint32_t)(prev_tag == cur_tag);
        uint32_t cand_word = load_le32_unaligned(page_4k + cand);
        uint32_t full_eq = (uint32_t)(cand_word == word);

        hits += (valid_cand & in_win & tag_eq & full_eq);
        pos_tbl[slot] = (uint16_t)pos;
        tag_tbl[slot] = (uint16_t)cur_tag;
    }
    return (uint16_t)hits;
}

static void scale_window_telemetry(ssd_guard_ctx_t *ctx, const int8_t *x_window) {
    for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
        const int8_t *telem_in = x_window + (step * SSD_GUARD_D_IN) + TELEM_INPUT_OFFSET;
        for (size_t chan = 0u; chan < SSD_GUARD_TELEM_DIM; ++chan) {
            ctx->telem_scaled[step][chan] = (int8_t)(
                (int32_t)telem_in[chan] * TELEM_SCALE_FACTOR
            );
        }
    }
}

static inline void infer_layer2_tile4(
    ssd_guard_ctx_t *ctx,
    const int8_t * restrict w_h1,
    const int8_t * restrict w_tm,
    size_t col,
    size_t step,
    int32_t bias_col,
    uint8_t shift_col
) {
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    int32_t acc2 = 0;
    int32_t acc3 = 0;

    for (size_t blk = 0u; blk < SSD_GUARD_L1_OUT; blk += TILE_BLOCK_LEN) {
        accum_tile4_span(
            ctx->h1[step + 0u] + blk,
            ctx->h1[step + 1u] + blk,
            ctx->h1[step + 2u] + blk,
            ctx->h1[step + 3u] + blk,
            w_h1 + blk,
            TILE_BLOCK_LEN,
            &acc0, &acc1, &acc2, &acc3
        );
    }

    accum_tile4_span(
        ctx->telem_scaled[step + 0u],
        ctx->telem_scaled[step + 1u],
        ctx->telem_scaled[step + 2u],
        ctx->telem_scaled[step + 3u],
        w_tm,
        SSD_GUARD_TELEM_DIM,
        &acc0, &acc1, &acc2, &acc3
    );

    ctx->h2[step + 0u][col] = clipped_relu(acc0, bias_col, shift_col);
    ctx->h2[step + 1u][col] = clipped_relu(acc1, bias_col, shift_col);
    ctx->h2[step + 2u][col] = clipped_relu(acc2, bias_col, shift_col);
    ctx->h2[step + 3u][col] = clipped_relu(acc3, bias_col, shift_col);
}

static void infer_layer2_gates(ssd_guard_ctx_t *ctx) {
    const uint8_t *w2_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W2];
    size_t packed_per_col = SSD_GUARD_L2_IN >> 2u;

    for (size_t col = 0u; col < SSD_GUARD_L2_OUT; ++col) {
        unpack_trit_row(w2_base + (col * packed_per_col), packed_per_col, ctx->w_col);
        const int8_t * restrict w_h1 = &ctx->w_col[0];
        const int8_t * restrict w_tm = &ctx->w_col[SSD_GUARD_L1_OUT];
        int32_t bias_col = SSD_GUARD_B2[col];
        uint8_t shift_col = SSD_GUARD_S2[col];

        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; step += 4u) {
            infer_layer2_tile4(ctx, w_h1, w_tm, col, step, bias_col, shift_col);
        }
    }
}

static inline void accum_causal_pair(
    const int8_t *q_step,
    const int8_t *k_past,
    const int8_t *v_past,
    int32_t neg_theta,
    uint8_t shift_score,
    int32_t *head_acc
) {
    int32_t dot = 0;
    for (size_t dim = 0u; dim < SSD_GUARD_HEAD_DIM; ++dim) {
        dot += (int32_t)q_step[dim] * (int32_t)k_past[dim];
    }
    int32_t score = (int32_t)clipped_relu(dot, neg_theta, shift_score);
    for (size_t dim = 0u; dim < SSD_GUARD_HEAD_DIM; ++dim) {
        head_acc[dim] += score * (int32_t)v_past[dim];
    }
}

static void infer_attention_head(ssd_guard_ctx_t *ctx, size_t head_idx) {
    size_t col_base = head_idx * SSD_GUARD_HEAD_DIM;
    int32_t neg_theta = -SSD_GUARD_THETA_ATTN[head_idx];
    uint8_t shift_score = SSD_GUARD_S_ATTN_SCORE[head_idx];
    uint8_t shift_ctx = SSD_GUARD_S_ATTN_CTX[head_idx];

    for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
        int32_t head_acc[SSD_GUARD_HEAD_DIM] = {0};
        const int8_t *q_step = &ctx->q[step][col_base];

        for (size_t past = 0u; past < step; ++past) {
            accum_causal_pair(
                q_step,
                &ctx->k[past][col_base],
                &ctx->v[past][col_base],
                neg_theta,
                shift_score,
                head_acc
            );
        }

        for (size_t dim = 0u; dim < SSD_GUARD_HEAD_DIM; ++dim) {
            ctx->ctx[step][col_base + dim] = clipped_relu(head_acc[dim], 0, shift_ctx);
        }
    }
}

static inline int32_t dot_row_i8(
    const int8_t *row_vec, const int8_t *col_weights, size_t dim_len
) {
    int32_t acc = 0;
    for (size_t idx = 0u; idx < dim_len; ++idx) {
        acc += (int32_t)row_vec[idx] * (int32_t)col_weights[idx];
    }
    return acc;
}

static void project_into_h3_slice(
    ssd_guard_ctx_t *ctx,
    const int8_t *src_seq,
    size_t in_dim,
    size_t out_cols,
    size_t dst_col_offset,
    const uint8_t *w_packed_base,
    const int32_t *bias,
    const uint8_t *shift
) {
    size_t packed_per_col = in_dim >> 2u;
    for (size_t col = 0u; col < out_cols; ++col) {
        unpack_trit_row(w_packed_base + (col * packed_per_col), packed_per_col, ctx->w_col);
        int32_t bias_col = bias[col];
        uint8_t shift_col = shift[col];

        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
            const int8_t *src_row = src_seq + (step * in_dim);
            int32_t acc = dot_row_i8(src_row, ctx->w_col, in_dim);
            ctx->h3[step][dst_col_offset + col] = clipped_relu(acc, bias_col, shift_col);
        }
    }
}

static inline void accum_conv_lag_tap(ssd_guard_ctx_t *ctx, size_t lag) {
    for (size_t step = lag; step < SSD_GUARD_SEQ_LEN; ++step) {
        const int8_t *h2_past = ctx->h2[step - lag];
        int32_t dot = 0;
        for (size_t tap_ch = 0u; tap_ch < SSD_GUARD_CONV_IN; ++tap_ch) {
            uint8_t src_ch = SSD_GUARD_CONV_IN_IDX[tap_ch];
            dot += (int32_t)h2_past[src_ch] * (int32_t)ctx->w_col[tap_ch];
        }
        ctx->conv_acc[step] += dot;
    }
}

static void infer_layer3b_conv(ssd_guard_ctx_t *ctx) {
    const uint8_t *wconv_ptr = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W_CONV];
    size_t packed_per_tap = SSD_GUARD_CONV_IN >> 2u;

    for (size_t out_col = 0u; out_col < SSD_GUARD_CONV_OUT; ++out_col) {
        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
            ctx->conv_acc[step] = 0;
        }
        for (size_t lag = 0u; lag < SSD_GUARD_CONV_K; ++lag) {
            unpack_trit_row(wconv_ptr, packed_per_tap, ctx->w_col);
            wconv_ptr += packed_per_tap;
            accum_conv_lag_tap(ctx, lag);
        }

        int32_t bias_col = SSD_GUARD_B_CONV[out_col];
        uint8_t shift_col = SSD_GUARD_S_CONV[out_col];
        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
            ctx->h3[step][H3_CONV_COL_OFFSET + out_col] = clipped_relu(
                ctx->conv_acc[step], bias_col, shift_col
            );
        }
    }
}

static void sum_pool_h3_slice(
    ssd_guard_ctx_t *ctx, size_t h3_col_base, size_t dst_offset, size_t count
) {
    for (size_t col = 0u; col < count; ++col) {
        int32_t sum = 0;
        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
            sum += (int32_t)ctx->h3[step][h3_col_base + col];
        }
        uint8_t pool_shift = SSD_GUARD_S_POOL[dst_offset + col];
        ctx->u_w[dst_offset + col] = clipped_relu(sum, 0, pool_shift);
    }
}

static void max_pool_h3_slice(
    ssd_guard_ctx_t *ctx, size_t h3_col_base, size_t dst_offset, size_t count
) {
    for (size_t col = 0u; col < count; ++col) {
        int8_t peak = 0;
        for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
            peak = branchless_max_i8(peak, ctx->h3[step][h3_col_base + col]);
        }
        ctx->u_w[dst_offset + col] = peak;
    }
}

static void pool_layer4_features(ssd_guard_ctx_t *ctx) {
    sum_pool_h3_slice(ctx, 0u, 0u, POOL_SUM_ATTN_COLS);
    sum_pool_h3_slice(
        ctx, H3_RES_COL_OFFSET, POOL_SUM_RES_OFFSET, SSD_GUARD_RES_DIM
    );
    sum_pool_h3_slice(
        ctx, H3_CONV_COL_OFFSET, POOL_SUM_CONV_OFFSET, SSD_GUARD_CONV_OUT
    );

    max_pool_h3_slice(
        ctx, POOL_SUM_ATTN_COLS, POOL_PEAK_ATTN_OFFSET, SSD_GUARD_HEAD_DIM
    );
    max_pool_h3_slice(
        ctx, H3_PEAK_RES_SRC_COL, POOL_PEAK_RES_OFFSET, POOL_PEAK_PAIR_COLS
    );
    max_pool_h3_slice(
        ctx, H3_CONV_COL_OFFSET, POOL_PEAK_CONV_OFFSET, POOL_PEAK_PAIR_COLS
    );
}

static void update_recurrent_carry(
    ssd_guard_ctx_t *ctx, bool update_carry, int8_t *r_next
) {
    uint8_t commit_mask = (uint8_t)(0u - (uint32_t)(update_carry ? 1u : 0u));
    for (size_t idx = 0u; idx < SSD_GUARD_CARRY_DIM; ++idx) {
        uint32_t prev_val = (uint32_t)(uint8_t)ctx->carry[idx];
        int32_t decayed = (int32_t)((15u * prev_val) >> 4u);

        uint8_t src_idx = SSD_GUARD_CARRY_SRC_IDX[idx];
        int32_t src_val = (int32_t)ctx->u_w[src_idx];
        uint32_t scaled = (uint32_t)(src_val * (int32_t)SSD_GUARD_CARRY_SRC_GAIN[idx]);
        int32_t trig_raw = (int32_t)(scaled >> SSD_GUARD_CARRY_SRC_SHIFT[idx]);
        int32_t cap_val = (int32_t)SSD_GUARD_CARRY_SRC_CAP[idx];
        int32_t trig = branchless_clamp_i32(trig_raw, 0, cap_val);

        r_next[idx] = clipped_relu(decayed + trig, 0, 0u);
        uint8_t next_bits = ((uint8_t)r_next[idx]) & commit_mask;
        uint8_t kept_bits = ((uint8_t)ctx->carry[idx]) & (uint8_t)(~commit_mask);
        ctx->carry[idx] = (int8_t)(next_bits | kept_bits);
    }
}

static void infer_layer4_head(ssd_guard_ctx_t *ctx, const int8_t *r_next) {
    const uint8_t *w4a_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W4A];
    size_t packed_4a = SSD_GUARD_L4_IN >> 2u;

    for (size_t col = 0u; col < SSD_GUARD_L4_HID; ++col) {
        unpack_trit_row(w4a_base + (col * packed_4a), packed_4a, ctx->w_col);
        int32_t acc = dot_row_i8(ctx->u_w, ctx->w_col, SSD_GUARD_POOL_DIM);
        acc += dot_row_i8(
            r_next, &ctx->w_col[SSD_GUARD_POOL_DIM], SSD_GUARD_CARRY_DIM
        );
        ctx->h4[col] = clipped_relu(acc, SSD_GUARD_B4A[col], SSD_GUARD_S4A[col]);
    }

    const uint8_t *w4b_base = &SSD_GUARD_WEIGHTS_BLOB[OFFSET_W4B];
    size_t packed_4b = SSD_GUARD_L4_HID >> 2u;
    for (size_t col = 0u; col < SSD_GUARD_L4_OUT; ++col) {
        unpack_trit_row(w4b_base + (col * packed_4b), packed_4b, ctx->w_col);
        int32_t acc = SSD_GUARD_B4B[col];
        acc += dot_row_i8(ctx->h4, ctx->w_col, SSD_GUARD_L4_HID);
        ctx->logits[col] = acc;
    }
}

static uint8_t branchless_argmax_class(const int32_t *logits) {
    int32_t best_val = logits[0];
    uint32_t best_cls = 0u;
    for (uint32_t cls_idx = 1u; cls_idx < WORKLOAD_CLASS_COUNT; ++cls_idx) {
        uint32_t gt_mask = 0u - (uint32_t)(logits[cls_idx] > best_val);
        uint32_t kept = ((uint32_t)best_val) & ~gt_mask;
        uint32_t cand = ((uint32_t)logits[cls_idx]) & gt_mask;
        best_val = (int32_t)(kept | cand);
        best_cls = (best_cls & ~gt_mask) | (cls_idx & gt_mask);
    }
    return (uint8_t)best_cls;
}

SSD_GUARD_API void ssd_guard_init(ssd_guard_ctx_t *ctx) {
    uint8_t *raw = (uint8_t *)ctx;
    for (size_t idx = 0u; idx < sizeof(ssd_guard_ctx_t); ++idx) {
        raw[idx] = 0u;
    }
}

SSD_GUARD_API void ssd_guard_reset_carry(ssd_guard_ctx_t *ctx) {
    for (size_t idx = 0u; idx < SSD_GUARD_CARRY_DIM; ++idx) {
        ctx->carry[idx] = 0;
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

SSD_GUARD_API uint16_t ssd_guard_dma_repeat_body_hits(const uint8_t *page_4k) {
    return dma_repeat_scan_limit(page_4k, DMA_BODY_LIMIT_EXCL);
}

SSD_GUARD_API uint16_t ssd_guard_dma_repeat_prefix2k_hits(const uint8_t *page_4k) {
    return dma_repeat_scan_limit(page_4k, DMA_PREFIX2K_LIMIT_EXCL);
}

SSD_GUARD_API void ssd_guard_infer_window(
    ssd_guard_ctx_t *ctx,
    const int8_t *x_window,
    bool update_carry,
    ssd_guard_result_t *out_result
) {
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
    scale_window_telemetry(ctx, x_window);
    infer_layer2_gates(ctx);

    project_seq_ternary(
        &ctx->h2[0][0], SSD_GUARD_L2_OUT, SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WQ], SSD_GUARD_BQ, SSD_GUARD_SQ,
        ctx->w_col, &ctx->q[0][0]
    );
    project_seq_ternary(
        &ctx->h2[0][0], SSD_GUARD_L2_OUT, SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WK], SSD_GUARD_BK, SSD_GUARD_SK,
        ctx->w_col, &ctx->k[0][0]
    );
    project_seq_ternary(
        &ctx->h2[0][0], SSD_GUARD_L2_OUT, SSD_GUARD_ATTN_DIM,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WV], SSD_GUARD_BV, SSD_GUARD_SV,
        ctx->w_col, &ctx->v[0][0]
    );

    for (size_t head_idx = 0u; head_idx < SSD_GUARD_ATTN_HEADS; ++head_idx) {
        infer_attention_head(ctx, head_idx);
    }

    project_into_h3_slice(
        ctx, &ctx->ctx[0][0], SSD_GUARD_ATTN_DIM, SSD_GUARD_ATTN_DIM, 0u,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WO], SSD_GUARD_BO, SSD_GUARD_SO
    );
    project_into_h3_slice(
        ctx, &ctx->h2[0][0], SSD_GUARD_L2_OUT, SSD_GUARD_RES_DIM, H3_RES_COL_OFFSET,
        &SSD_GUARD_WEIGHTS_BLOB[OFFSET_WR], SSD_GUARD_BR, SSD_GUARD_SR
    );
    infer_layer3b_conv(ctx);

    int8_t r_next[SSD_GUARD_CARRY_DIM];
    pool_layer4_features(ctx);
    update_recurrent_carry(ctx, update_carry, r_next);
    infer_layer4_head(ctx, r_next);

    uint8_t best_cls = branchless_argmax_class(ctx->logits);
    uint16_t prob_u16 = lookup_prob_constant_time(ctx->logits[ATTACK_LOGIT_INDEX]);
    ctx->prob_attack_u16 = prob_u16;
    ctx->predicted_class = best_cls;

    if (out_result == NULL) {
        return;
    }
    for (size_t col = 0u; col < SSD_GUARD_L4_OUT; ++col) {
        out_result->logits[col] = ctx->logits[col];
    }
    out_result->prob_attack_u16 = prob_u16;
    out_result->predicted_class = best_cls;
    out_result->is_yellow_or_above = (uint8_t)(prob_u16 >= SSD_GUARD_YELLOW_PROB_U16);
    out_result->is_red_threshold = (uint8_t)(prob_u16 >= SSD_GUARD_RED_PROB_U16);
}
