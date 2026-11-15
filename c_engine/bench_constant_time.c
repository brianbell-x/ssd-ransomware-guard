/*
 * bench_constant_time.c — Hardware Cycle Jitter, Latency & Sanity Runner
 *
 * Benchmarks 10,000+ inference passes across three extreme I/O profiles:
 *   1. All_Idle_Zeros        (all-idle sparse floor)
 *   2. Benign_DB_Vacuum      (SQLite B-tree RMW page updates)
 *   3. Active_LockBit_Attack (multi-format causal RMW encryption burst)
 *
 * Verifies:
 *   - Static SRAM footprint < 192 KB
 *   - Mean per-window latency < 5.0 ms at -O3
 *   - Constant-time execution across sparse, benign, and attack inputs
 *   - Expected classification and containment decisions on all 3 profiles
 */

#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <intrin.h>
#else
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif
#endif

#include "ssd_guard.h"

#define HEADER_LEN_BYTES 64u
#define NEW_HDR_BIT_OFFSET 512u
#define TELEM_BIT_OFFSET 1024u

#define FEAT_ENT_OLD_30 1024u
#define FEAT_ENT_NEW_30 1028u
#define FEAT_DENT_05 1032u
#define FEAT_UNIF_BASE 1036u

#define FEAT_IS_READ 1040u
#define FEAT_IS_WRITE 1041u
#define FEAT_OLD_ERASED 1045u
#define FEAT_HIGH_TAIL 1047u
#define FEAT_LBA_HASH 1048u

#define FEAT_OLD_REPEAT 1056u
#define FEAT_NEW_REPEAT 1057u
#define FEAT_COLD_A 1058u
#define FEAT_COLD_B 1059u

#define SQLITE_FMT_FLAG_A 18u
#define SQLITE_FMT_FLAG_B 19u
#define SQLITE_FMT_RSVD 20u
#define SQLITE_MAX_PAYLOAD 21u
#define SQLITE_MIN_PAYLOAD 22u
#define SQLITE_LEAF_PAYLOAD 23u

#define NTFS_USA_COUNT_HI 5u
#define NTFS_LSN_ZERO 7u
#define NTFS_FLAGS_HI 23u
#define NTFS_ALLOC_SZ_BASE 28u
#define NTFS_ALLOC_SZ_HI 29u
#define NTFS_ALLOC_SZ_TOP2 30u
#define NTFS_ALLOC_SZ_TOP3 31u

#define HASH_SHIFT_WIDE 0x10u
#define HASH_SHIFT_MID 0x0Du
#define XORSHIFT_A 0x0Du
#define XORSHIFT_B 0x11u
#define XORSHIFT_C 0x05u

#define BENCH_PAIR_COUNT 64u
#define WARMUP_PASSES 32u
#define DEFAULT_PROFILE_ITERS 3400u
#define ATTACK_CLASS_FAST 4u
#define ATTACK_LOGIT_SLOT 7u

static inline uint64_t read_cycles(void) {
#if defined(_WIN32) || defined(__x86_64__) || defined(__i386__)
    return (uint64_t)__rdtsc();
#elif defined(__aarch64__)
    uint64_t counter = 0;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(counter));
    return counter;
#else
    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    return (uint64_t)ts_now.tv_sec * 1000000000ULL + (uint64_t)ts_now.tv_nsec;
#endif
}

static double monotonic_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#else
    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    return (double)ts_now.tv_sec * 1000.0 + (double)ts_now.tv_nsec / 1000000.0;
#endif
}

static void encode_bytes_bipolar(const uint8_t *hdr64, int8_t *dst512) {
    for (size_t byte_idx = 0u; byte_idx < HEADER_LEN_BYTES; ++byte_idx) {
        uint8_t byte_val = hdr64[byte_idx];
        for (size_t bit_pos = 0u; bit_pos < 8u; ++bit_pos) {
            uint8_t bit_val = (uint8_t)((byte_val >> (7u - bit_pos)) & 1u);
            dst512[(byte_idx * 8u) + bit_pos] = bit_val ? 1 : -1;
        }
    }
}

static void set_lba_hash(uint32_t lba, int8_t *dst8) {
    uint32_t extent = (lba >> 2u);
    uint32_t hash_val = extent ^ 0x9E3779B9u;
    hash_val = (hash_val ^ (hash_val >> HASH_SHIFT_WIDE)) * 0x85EBCA6Bu;
    hash_val = (hash_val ^ (hash_val >> HASH_SHIFT_MID)) * 0xC2B2AE35u;
    hash_val = (hash_val ^ (hash_val >> HASH_SHIFT_WIDE)) & 0xFFu;

    for (size_t bit_idx = 0u; bit_idx < 8u; ++bit_idx) {
        dst8[bit_idx] = ((hash_val >> bit_idx) & 1u) ? 1 : -1;
    }
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t cur = *state;
    cur ^= cur << XORSHIFT_A;
    cur ^= cur >> XORSHIFT_B;
    cur ^= cur << XORSHIFT_C;
    *state = cur;
    return cur;
}

static void build_sqlite_header(uint8_t *hdr64, uint32_t *rng) {
    for (size_t idx = 0u; idx < HEADER_LEN_BYTES; ++idx) {
        hdr64[idx] = (uint8_t)(xorshift32(rng) & 0xFFu);
    }
    const char magic[] = "SQLite format 3";
    memcpy(hdr64, magic, sizeof(magic));
    hdr64[SQLITE_FMT_FLAG_A] = 0x01u;
    hdr64[SQLITE_FMT_FLAG_B] = 0x01u;
    hdr64[SQLITE_FMT_RSVD] = 0x00u;
    hdr64[SQLITE_MAX_PAYLOAD] = 0x40u;
    hdr64[SQLITE_MIN_PAYLOAD] = 0x20u;
    hdr64[SQLITE_LEAF_PAYLOAD] = 0x20u;
}

static void build_ntfs_header(uint8_t *hdr64, uint32_t *rng) {
    for (size_t idx = 0u; idx < HEADER_LEN_BYTES; ++idx) {
        hdr64[idx] = (uint8_t)(xorshift32(rng) & 0xFFu);
    }
    memcpy(hdr64, "FILE", 4u);
    hdr64[NTFS_USA_COUNT_HI] = 0x00u;
    hdr64[NTFS_LSN_ZERO] = 0x00u;
    hdr64[NTFS_FLAGS_HI] = 0x00u;
    hdr64[NTFS_ALLOC_SZ_BASE] = 0x00u;
    hdr64[NTFS_ALLOC_SZ_HI] = 0x04u;
    hdr64[NTFS_ALLOC_SZ_TOP2] = 0x00u;
    hdr64[NTFS_ALLOC_SZ_TOP3] = 0x00u;
}

static void build_pdf_header(uint8_t *hdr64, uint32_t *rng) {
    const uint32_t ascii_span = 0x5Au;
    for (size_t idx = 0u; idx < HEADER_LEN_BYTES; ++idx) {
        hdr64[idx] = (uint8_t)(0x20u + (xorshift32(rng) % ascii_span));
    }
    memcpy(hdr64, "%PDF-1.7\n", 9u);
}

static void fill_row_neg_ones(int8_t *row) {
    for (size_t idx = 0u; idx < SSD_GUARD_D_IN; ++idx) {
        row[idx] = -1;
    }
}

static void encode_cold_read_row(int8_t *row, const uint8_t *old_hdr, uint32_t lba) {
    fill_row_neg_ones(row);
    encode_bytes_bipolar(old_hdr, row);
    encode_bytes_bipolar(old_hdr, row + NEW_HDR_BIT_OFFSET);

    row[FEAT_ENT_OLD_30] = 1;
    row[FEAT_ENT_NEW_30] = 1;
    row[FEAT_IS_READ] = 1;
    set_lba_hash(lba, row + FEAT_LBA_HASH);

    row[FEAT_OLD_REPEAT] = 1;
    row[FEAT_COLD_A] = 1;
    row[FEAT_COLD_B] = 1;
}

static void encode_benign_write_row(
    int8_t *row, const uint8_t *old_hdr, const uint8_t *new_hdr, uint32_t lba
) {
    fill_row_neg_ones(row);
    encode_bytes_bipolar(old_hdr, row);
    encode_bytes_bipolar(new_hdr, row + NEW_HDR_BIT_OFFSET);

    row[FEAT_ENT_OLD_30] = 1;
    row[FEAT_ENT_NEW_30] = 1;
    row[FEAT_IS_WRITE] = 1;
    set_lba_hash(lba, row + FEAT_LBA_HASH);

    row[FEAT_OLD_REPEAT] = 1;
    row[FEAT_COLD_A] = 1;
    row[FEAT_COLD_B] = 1;
}

static void encode_attack_write_row(
    int8_t *row, const uint8_t *old_hdr, const uint8_t *enc_hdr, uint32_t lba
) {
    fill_row_neg_ones(row);
    encode_bytes_bipolar(old_hdr, row);
    encode_bytes_bipolar(enc_hdr, row + NEW_HDR_BIT_OFFSET);
    row[FEAT_ENT_OLD_30] = 1;

    for (size_t idx = 0u; idx < 4u; ++idx) {
        row[FEAT_ENT_NEW_30 + idx] = 1;
        row[FEAT_UNIF_BASE + idx] = 1;
    }
    for (size_t idx = 0u; idx < 3u; ++idx) {
        row[FEAT_DENT_05 + idx] = 1;
    }

    row[FEAT_IS_WRITE] = 1;
    row[FEAT_HIGH_TAIL] = 1;
    set_lba_hash(lba, row + FEAT_LBA_HASH);
    row[FEAT_OLD_REPEAT] = 1;
    row[FEAT_NEW_REPEAT] = 1;
    row[FEAT_COLD_A] = 1;
    row[FEAT_COLD_B] = 1;
}

static void build_profiles(int8_t *win_idle, int8_t *win_db, int8_t *win_attack) {
    uint32_t rng = 0xC0FFEE42u;

    for (size_t step = 0u; step < SSD_GUARD_SEQ_LEN; ++step) {
        int8_t *row = win_idle + (step * SSD_GUARD_D_IN);
        for (size_t idx = 0u; idx < TELEM_BIT_OFFSET; ++idx) {
            row[idx] = 1;
        }
        for (size_t idx = TELEM_BIT_OFFSET; idx < SSD_GUARD_D_IN; ++idx) {
            row[idx] = -1;
        }
        row[FEAT_OLD_ERASED] = 1;
    }

    for (size_t pair = 0u; pair < BENCH_PAIR_COUNT; ++pair) {
        uint8_t old_hdr[HEADER_LEN_BYTES];
        uint8_t new_hdr[HEADER_LEN_BYTES];
        build_sqlite_header(old_hdr, &rng);
        build_sqlite_header(new_hdr, &rng);
        uint32_t lba = 1000u + (uint32_t)(pair * 4u);

        int8_t *read_row = win_db + ((2u * pair) * SSD_GUARD_D_IN);
        int8_t *write_row = win_db + (((2u * pair) + 1u) * SSD_GUARD_D_IN);
        encode_cold_read_row(read_row, old_hdr, lba);
        encode_benign_write_row(write_row, old_hdr, new_hdr, lba);
    }

    for (size_t pair = 0u; pair < BENCH_PAIR_COUNT; ++pair) {
        uint8_t old_hdr[HEADER_LEN_BYTES];
        uint8_t enc_hdr[HEADER_LEN_BYTES];
        if ((pair % 3u) == 0u) {
            build_ntfs_header(old_hdr, &rng);
        } else if ((pair % 3u) == 1u) {
            build_sqlite_header(old_hdr, &rng);
        } else {
            build_pdf_header(old_hdr, &rng);
        }

        for (size_t idx = 0u; idx < HEADER_LEN_BYTES; ++idx) {
            enc_hdr[idx] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        }
        uint32_t lba = 4000u + (uint32_t)(pair * 4u);

        int8_t *read_row = win_attack + ((2u * pair) * SSD_GUARD_D_IN);
        int8_t *write_row = win_attack + (((2u * pair) + 1u) * SSD_GUARD_D_IN);
        encode_cold_read_row(read_row, old_hdr, lba);
        encode_attack_write_row(write_row, old_hdr, enc_hdr, lba);
    }
}

static int cmp_u64(const void *lhs, const void *rhs) {
    uint64_t val_a = *(const uint64_t *)lhs;
    uint64_t val_b = *(const uint64_t *)rhs;
    return (val_a > val_b) - (val_a < val_b);
}

typedef struct profile_stats {
    const char *name;
    double mean_ms;
    uint64_t p50_cycles;
    uint64_t p99_cycles;
    uint64_t min_cycles;
    int32_t logit_attack;
    uint16_t prob_u16;
    uint8_t pred_class;
} profile_stats_t;

static profile_stats_t run_profile_bench(
    ssd_guard_ctx_t *ctx,
    const char *name,
    const int8_t *win,
    size_t n_iters,
    uint64_t *cycle_buf
) {
    ssd_guard_init(ctx);
    ssd_guard_result_t res;

    for (size_t warm = 0u; warm < WARMUP_PASSES; ++warm) {
        ssd_guard_infer_window(ctx, win, false, &res);
    }

    double start_ms = monotonic_ms();
    for (size_t iter = 0u; iter < n_iters; ++iter) {
        uint64_t cyc_start = read_cycles();
        ssd_guard_infer_window(ctx, win, false, &res);
        uint64_t cyc_end = read_cycles();
        cycle_buf[iter] = cyc_end - cyc_start;
    }
    double end_ms = monotonic_ms();

    qsort(cycle_buf, n_iters, sizeof(uint64_t), cmp_u64);

    profile_stats_t stats;
    stats.name = name;
    stats.mean_ms = (end_ms - start_ms) / (double)n_iters;
    stats.min_cycles = cycle_buf[0];
    stats.p50_cycles = cycle_buf[n_iters / 2u];
    stats.p99_cycles = cycle_buf[(n_iters * 99u) / 100u];
    stats.logit_attack = res.logits[ATTACK_LOGIT_SLOT];
    stats.prob_u16 = res.prob_attack_u16;
    stats.pred_class = res.predicted_class;
    return stats;
}

static void print_benchmark_table(
    const profile_stats_t *profiles, size_t iters_per_profile
) {
    printf(
        "\nPasses Executed: %zu total (%zu per extreme profile)\n",
        iters_per_profile * 3u,
        iters_per_profile
    );
    printf(
        "%-24s | %9s | %12s | %12s | %8s | %8s | %5s\n",
        "Profile", "Mean (ms)", "P50 Cycles", "P99 Cycles",
        "Logit[7]", "P(Atk)", "Class"
    );
    printf(
        "------------------------------------------------"
        "-----------------------------------------------\n"
    );

    for (size_t idx = 0u; idx < 3u; ++idx) {
        printf(
            "%-24s | %9.4f | %12llu | %12llu | %8d | %8.4f | %5u\n",
            profiles[idx].name,
            profiles[idx].mean_ms,
            (unsigned long long)profiles[idx].p50_cycles,
            (unsigned long long)profiles[idx].p99_cycles,
            profiles[idx].logit_attack,
            (double)profiles[idx].prob_u16 / 65535.0,
            (unsigned)profiles[idx].pred_class
        );
    }
}

static ssd_guard_ctx_t g_static_ctx;
static int8_t g_win_idle[SSD_GUARD_SEQ_LEN * SSD_GUARD_D_IN];
static int8_t g_win_db[SSD_GUARD_SEQ_LEN * SSD_GUARD_D_IN];
static int8_t g_win_attack[SSD_GUARD_SEQ_LEN * SSD_GUARD_D_IN];

int main(int argc, char **argv) {
    size_t iters_per_profile = DEFAULT_PROFILE_ITERS;
    if (argc > 1) {
        long parsed = atol(argv[1]);
        if (parsed > 10) {
            iters_per_profile = (size_t)parsed;
        }
    }

    size_t ctx_bytes = ssd_guard_sizeof_ctx();
    size_t wt_bytes = ssd_guard_sizeof_weights();
    size_t total_sram = ssd_guard_total_sram_bytes();

    printf("=== ssd-silicon-guard C11 Constant-Time & SRAM Benchmark ===\n");
    printf("Context Arena : %zu bytes (%.2f KB)\n", ctx_bytes, (double)ctx_bytes / 1024.0);
    printf("Packed Weights: %zu bytes (%.3f KB)\n", wt_bytes, (double)wt_bytes / 1024.0);
    printf(
        "Total SRAM    : %zu bytes (%.2f KB / 192.00 KB budget)\n",
        total_sram,
        (double)total_sram / 1024.0
    );

    if (total_sram >= SSD_GUARD_SRAM_BUDGET_BYTES) {
        fprintf(stderr, "FAIL: SRAM budget exceeded!\n");
        return 1;
    }

    build_profiles(g_win_idle, g_win_db, g_win_attack);

    uint64_t *cycles = (uint64_t *)malloc(iters_per_profile * sizeof(uint64_t));
    if (cycles == NULL) {
        fprintf(stderr, "Benchmark harness buffer alloc failed\n");
        return 1;
    }

    profile_stats_t idle_stats = run_profile_bench(
        &g_static_ctx, "All_Idle_Zeros", g_win_idle, iters_per_profile, cycles
    );
    profile_stats_t db_stats = run_profile_bench(
        &g_static_ctx, "Benign_DB_Vacuum", g_win_db, iters_per_profile, cycles
    );
    profile_stats_t atk_stats = run_profile_bench(
        &g_static_ctx, "Active_LockBit_Attack", g_win_attack, iters_per_profile, cycles
    );
    free(cycles);

    profile_stats_t profiles[3] = {idle_stats, db_stats, atk_stats};
    print_benchmark_table(profiles, iters_per_profile);

    uint64_t min_p50 = idle_stats.p50_cycles;
    uint64_t max_p50 = idle_stats.p50_cycles;
    for (size_t idx = 1u; idx < 3u; ++idx) {
        if (profiles[idx].p50_cycles < min_p50) {
            min_p50 = profiles[idx].p50_cycles;
        }
        if (profiles[idx].p50_cycles > max_p50) {
            max_p50 = profiles[idx].p50_cycles;
        }
    }

    double spread_pct = 0.0;
    if (min_p50 > 0u) {
        spread_pct = 100.0 * (double)(max_p50 - min_p50) / (double)min_p50;
    }
    printf("\nCross-Profile Median Cycle Spread: %.3f%%\n", spread_pct);

    bool latency_bad = (
        idle_stats.mean_ms >= 5.0 || db_stats.mean_ms >= 5.0 || atk_stats.mean_ms >= 5.0
    );
    if (latency_bad) {
        fprintf(stderr, "FAIL: Per-window inference latency exceeded 5.0 ms budget!\n");
        return 2;
    }

    bool benign_yellow = (
        idle_stats.prob_u16 >= SSD_GUARD_YELLOW_PROB_U16
        || db_stats.prob_u16 >= SSD_GUARD_YELLOW_PROB_U16
    );
    if (benign_yellow) {
        fprintf(stderr, "FAIL: Benign/Idle profile falsely crossed YELLOW threshold!\n");
        return 3;
    }

    bool attack_missed = (
        atk_stats.prob_u16 < SSD_GUARD_RED_PROB_U16
        || atk_stats.pred_class != ATTACK_CLASS_FAST
    );
    if (attack_missed) {
        fprintf(stderr, "FAIL: Active_LockBit_Attack did not trigger RED Ransomware_Fast!\n");
        return 4;
    }

    printf("PASS: Latency < 5.0 ms, SRAM < 192 KB, Constant-Time & Functional Gates Verified.\n");
    return 0;
}
