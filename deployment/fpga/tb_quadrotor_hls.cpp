/*
 * C-Simulation & Bit-Exact Verification Testbench for quadrotor_hls().
 *
 * Tests runtime-writable AXI4-Lite weight loading plus bit-exact parity
 * against the reference Q8.8 algorithm (mirroring deployment/test_forward.c):
 *   1. Standard test_forward.c sample vector
 *   2. Upright hover zero vector
 *   3. Boundary / saturation vectors
 *   4. 1,000 deterministic pseudo-random flight-range vectors ([-3.5, +3.5])
 *   5. Extreme out-of-distribution vector (checks finite bounded safety)
 *   6. Runtime weight reload verification (zero weights -> reload weights.h)
 *
 * Returns 0 on PASS (required by Vitis HLS csim_design / cosim_design).
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "quadrotor_hls.h"
#include "../weights.h"

/* Pack weights.h arrays into flat AXI4-Lite weight buffer */
static void pack_weights(int16_t flat[WEIGHT_COUNT]) {
    int idx = 0;
    for (int i = 0; i < HIDDEN_DIM; i++) {
        for (int j = 0; j < OBS_DIM; j++) {
            flat[idx++] = W1[i][j];
        }
    }
    for (int i = 0; i < HIDDEN_DIM; i++) {
        flat[idx++] = B1[i];
    }
    for (int i = 0; i < HIDDEN_DIM; i++) {
        for (int j = 0; j < HIDDEN_DIM; j++) {
            flat[idx++] = W2[i][j];
        }
    }
    for (int i = 0; i < HIDDEN_DIM; i++) {
        flat[idx++] = B2[i];
    }
    for (int i = 0; i < ACT_DIM; i++) {
        for (int j = 0; j < HIDDEN_DIM; j++) {
            flat[idx++] = W3[i][j];
        }
    }
    for (int i = 0; i < ACT_DIM; i++) {
        flat[idx++] = B3[i];
    }
}

/* Exact reference mirroring deployment/test_forward.c */
static void ref_forward(const int16_t x[OBS_DIM], int16_t out[ACT_DIM]) {
    int32_t h1[HIDDEN_DIM];
    for (int i = 0; i < HIDDEN_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < OBS_DIM; j++) {
            acc += (int32_t)W1[i][j] * (int32_t)x[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B1[i];
        h1[i] = acc > 0 ? acc : 0;
    }

    int32_t h2[HIDDEN_DIM];
    for (int i = 0; i < HIDDEN_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < HIDDEN_DIM; j++) {
            acc += (int32_t)W2[i][j] * h1[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B2[i];
        h2[i] = acc > 0 ? acc : 0;
    }

    for (int i = 0; i < ACT_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < HIDDEN_DIM; j++) {
            acc += (int32_t)W3[i][j] * h2[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B3[i];
        if (acc > Q_SCALE) acc = Q_SCALE;
        if (acc < -Q_SCALE) acc = -Q_SCALE;
        out[i] = (int16_t)acc;
    }
}

/* Deterministic xorshift32 PRNG (portable across host g++ and Vitis HLS) */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int check_case(
    const char *label,
    const int16_t obs[OBS_DIM],
    const int16_t weights[WEIGHT_COUNT],
    int print_out
) {
    int16_t ref_out[ACT_DIM] = {0};
    int16_t hls_out[ACT_DIM] = {0};

    ref_forward(obs, ref_out);
    quadrotor_hls(obs, hls_out, weights, 0);

    int mismatches = 0;
    for (int i = 0; i < ACT_DIM; i++) {
        if (ref_out[i] != hls_out[i]) {
            mismatches++;
        }
    }

    if (print_out || mismatches > 0) {
        printf("[%s] %-22s | ref=[%4d, %4d, %4d, %4d] | hls=[%4d, %4d, %4d, %4d]\n",
               mismatches == 0 ? "OK" : "FAIL", label,
               ref_out[0], ref_out[1], ref_out[2], ref_out[3],
               hls_out[0], hls_out[1], hls_out[2], hls_out[3]);
    }
    return mismatches;
}

int main(void) {
    int total_failures = 0;

    printf("===================================================================\n");
    printf("  Quadrotor HLS Kernel Verification (Runtime-Writable Weights)\n");
    printf("  Total Parameters: %d int16_t (%zu bytes)\n", WEIGHT_COUNT, (size_t)WEIGHT_COUNT * sizeof(int16_t));
    printf("===================================================================\n");

    int16_t flat_weights[WEIGHT_COUNT];
    int16_t zero_weights[WEIGHT_COUNT];
    pack_weights(flat_weights);
    memset(zero_weights, 0, sizeof(zero_weights));

    int16_t dummy_obs[OBS_DIM] = {0};
    int16_t dummy_out[ACT_DIM] = {0};

    /* 0. Load trained weights into kernel on-chip buffers once */
    quadrotor_hls(dummy_obs, dummy_out, flat_weights, 1);

    /* 1. Standard test_forward.c vector */
    int16_t v_sample[OBS_DIM] = {0};
    v_sample[0] = (int16_t)(0.5 * Q_SCALE);
    v_sample[2] = (int16_t)(0.2 * Q_SCALE);
    v_sample[6] = (int16_t)(1.0 * Q_SCALE);
    total_failures += check_case("test_forward_sample", v_sample, flat_weights, 1);

    /* 2. Upright hover zero vector (z_body = 1.0) */
    int16_t v_hover[OBS_DIM] = {0};
    v_hover[8] = Q_SCALE; /* z_body_world[2] = 1.0 upright */
    total_failures += check_case("upright_hover_zero", v_hover, flat_weights, 1);

    /* 3. Boundary vectors (+/- 3.0) */
    int16_t v_pos[OBS_DIM];
    int16_t v_neg[OBS_DIM];
    for (int i = 0; i < OBS_DIM; i++) {
        v_pos[i] = (int16_t)(3.0 * Q_SCALE);
        v_neg[i] = (int16_t)(-3.0 * Q_SCALE);
    }
    total_failures += check_case("boundary_pos_3.0", v_pos, flat_weights, 1);
    total_failures += check_case("boundary_neg_3.0", v_neg, flat_weights, 1);

    /* 4. 1,000 randomized vectors covering measured flight range [-3.5, +3.5] */
    uint32_t rng = 0x13523093u;
    const int n_rand = 1000;
    const int range_q = (int)(3.5 * Q_SCALE); /* 896 */
    int rand_failures = 0;
    for (int t = 0; t < n_rand; t++) {
        int16_t obs[OBS_DIM];
        for (int i = 0; i < OBS_DIM; i++) {
            int32_t r = (int32_t)(xorshift32(&rng) % (uint32_t)(2 * range_q + 1)) - range_q;
            obs[i] = (int16_t)r;
        }
        rand_failures += check_case("random_flight", obs, flat_weights, 0);
    }
    printf("[%s] %-22s | %d vectors checked, %d mismatches\n",
           rand_failures == 0 ? "OK" : "FAIL", "random_flight_range",
           n_rand, rand_failures);
    total_failures += rand_failures;

    /* 5. Extreme OOD safety check (actions must stay clamped in [-Q_SCALE, +Q_SCALE]) */
    int16_t v_extreme[OBS_DIM];
    int16_t ext_out[ACT_DIM] = {0};
    for (int i = 0; i < OBS_DIM; i++) {
        v_extreme[i] = (i % 2 == 0) ? 25600 : -25600; /* +/- 100.0 in Q8.8 */
    }
    quadrotor_hls(v_extreme, ext_out, flat_weights, 0);
    int oob = 0;
    for (int i = 0; i < ACT_DIM; i++) {
        if (ext_out[i] > Q_SCALE || ext_out[i] < -Q_SCALE) {
            oob++;
        }
    }
    printf("[%s] %-22s | hls=[%4d, %4d, %4d, %4d] (clamped to [-%d, %d])\n",
           oob == 0 ? "OK" : "FAIL", "extreme_ood_clamp",
           ext_out[0], ext_out[1], ext_out[2], ext_out[3], Q_SCALE, Q_SCALE);
    total_failures += oob;

    /* 6. Runtime weight reload check: zero weights -> output [0,0,0,0] -> reload weights.h */
    int16_t zero_out[ACT_DIM] = {99, 99, 99, 99};
    quadrotor_hls(dummy_obs, dummy_out, zero_weights, 1);
    quadrotor_hls(v_sample, zero_out, zero_weights, 0);
    int zero_fail = 0;
    for (int i = 0; i < ACT_DIM; i++) {
        if (zero_out[i] != 0) {
            zero_fail++;
        }
    }
    printf("[%s] %-22s | hls=[%4d, %4d, %4d, %4d] (expect [0, 0, 0, 0])\n",
           zero_fail == 0 ? "OK" : "FAIL", "reload_zero_weights",
           zero_out[0], zero_out[1], zero_out[2], zero_out[3]);
    total_failures += zero_fail;

    /* Reload trained weights and verify parity again */
    quadrotor_hls(dummy_obs, dummy_out, flat_weights, 1);
    total_failures += check_case("reload_trained_weights", v_sample, flat_weights, 1);

    /* Sanity-benchmark software execution time on host (inference mode) */
    clock_t t0 = clock();
    const int iters = 50000;
    volatile int16_t sink = 0;
    int16_t bench_out[ACT_DIM];
    for (int k = 0; k < iters; k++) {
        quadrotor_hls(v_sample, bench_out, flat_weights, 0);
        sink += bench_out[0];
    }
    clock_t t1 = clock();
    (void)sink;
    double us_per_call = ((double)(t1 - t0) / CLOCKS_PER_SEC) * 1e6 / iters;

    printf("-------------------------------------------------------------------\n");
    printf("Host Software Latency (sanity): %.3f us/call\n", us_per_call);
    printf("Total Failures: %d\n", total_failures);
    printf("===================================================================\n");

    return total_failures == 0 ? 0 : 1;
}
