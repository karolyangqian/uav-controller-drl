#ifndef QUADROTOR_HLS_H
#define QUADROTOR_HLS_H

#include <stdint.h>

#define OBS_DIM      16
#define HIDDEN_DIM   64
#define ACT_DIM      4

/* Flat Q8.8 weight buffer layout: [W1, B1, W2, B2, W3, B3] */
#define W1_SIZE      (HIDDEN_DIM * OBS_DIM)      /* 1024 */
#define B1_SIZE      HIDDEN_DIM                  /*   64 */
#define W2_SIZE      (HIDDEN_DIM * HIDDEN_DIM)   /* 4096 */
#define B2_SIZE      HIDDEN_DIM                  /*   64 */
#define W3_SIZE      (ACT_DIM * HIDDEN_DIM)      /*  256 */
#define B3_SIZE      ACT_DIM                     /*    4 */

#define W1_OFFSET    0
#define B1_OFFSET    (W1_OFFSET + W1_SIZE)       /* 1024 */
#define W2_OFFSET    (B1_OFFSET + B1_SIZE)       /* 1088 */
#define B2_OFFSET    (W2_OFFSET + W2_SIZE)       /* 5184 */
#define W3_OFFSET    (B2_OFFSET + B2_SIZE)       /* 5248 */
#define B3_OFFSET    (W3_OFFSET + W3_SIZE)       /* 5504 */
#define WEIGHT_COUNT (B3_OFFSET + B3_SIZE)       /* 5508 int16_t (11,016 B) */

/* Fixed-point Q8.8 format (1.0 = 256) */
#define Q_SCALE      256
#define Q_SHIFT      8

/*
 * Top-level Vitis HLS kernel for the 16 -> 64 -> 64 -> 4 Q8.8 MLP policy
 * (ReLU hidden activations, [-1, 1] output clamp) with runtime-writable
 * weights over AXI4-Lite.
 *
 * Modes:
 *   load_weights != 0 : Copies WEIGHT_COUNT Q8.8 parameters from AXI4-Lite
 *                       `weights` into on-chip partitioned BRAM/registers.
 *                       No inference is executed on this call.
 *   load_weights == 0 : Runs forward inference on `obs[16]` using the loaded
 *                       on-chip weights and writes `action[4]`.
 *
 * Synthesized with AXI4-Lite slave registers (bundle=control) for control
 * from the Kria KR260 ARM Cortex-A53 Processing System (PS).
 */
void quadrotor_hls(
    const int16_t obs[OBS_DIM],
    int16_t       action[ACT_DIM],
    const int16_t weights[WEIGHT_COUNT],
    uint8_t       load_weights
);

#endif /* QUADROTOR_HLS_H */
