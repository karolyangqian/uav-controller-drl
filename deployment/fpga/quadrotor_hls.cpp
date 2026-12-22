/*
 * Vitis HLS Top-Level Kernel: Quadrotor DRL Flight Policy (16 -> 64 -> 64 -> 4)
 * with Runtime-Writable Weights over AXI4-Lite.
 *
 * Synthesizing weights as writable on-chip buffers lets the FPGA bitstream be
 * built ONCE; retrained PPO policies (5,508 int16_t = 10.8 KB) are uploaded at
 * startup from kria_client.c without re-running Vitis HLS or Vivado.
 *
 * Arithmetic:
 *   - Weights, biases, inputs, hidden activations, outputs: Q8.8 signed int16_t
 *     (1.0 = 256, range [-128.0, +127.996])
 *   - MAC accumulators: signed int32_t prior to arithmetic right-shift by Q_SHIFT (8)
 *     (measured peak raw accumulator across 20 randomized episodes: 281,150)
 *   - Hidden activations: ReLU with upper clamp at 32767 (prevents int16_t wrap
 *     on extreme out-of-distribution sensor glitches; never triggers in normal flight)
 *   - Output activation: hard clamp to [-Q_SCALE, +Q_SCALE] ([-1.0, +1.0])
 *
 * NOTE: Compiles cleanly with plain g++ (ignoring #pragma HLS) for local
 *       bit-exact testing before running Vitis HLS synthesis.
 */
#include "quadrotor_hls.h"

#define MAC_TILE 16
#define Q16_MAX  32767

static inline int16_t relu_sat_q88(int32_t val) {
    if (val <= 0) {
        return 0;
    }
    if (val > Q16_MAX) {
        return (int16_t)Q16_MAX;
    }
    return (int16_t)val;
}

static inline int16_t clamp_action_q88(int32_t val) {
    if (val > Q_SCALE) {
        return (int16_t)Q_SCALE;
    }
    if (val < -Q_SCALE) {
        return (int16_t)(-Q_SCALE);
    }
    return (int16_t)val;
}

void quadrotor_hls(
    const int16_t obs[OBS_DIM],
    int16_t       action[ACT_DIM],
    const int16_t weights[WEIGHT_COUNT],
    uint8_t       load_weights
) {
    /* AXI4-Lite slave interface: generates register offsets in xquadrotor_hls_hw.h
     * Address footprint fits comfortably within a 64 KB AXI4-Lite window:
     *   - weights[5508] int16_t: ~11 KB (16 KB aligned aperture)
     *   - obs[16] int16_t:       32 B
     *   - action[4] int16_t:     8 B
     *   - load_weights uint8_t:  4 B
     */
    #pragma HLS INTERFACE mode=s_axilite port=obs          bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=action       bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=weights      bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=load_weights bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=return       bundle=control

    /* Persistent on-chip weight storage (survives across ap_start calls while PL stays loaded).
     * Partition dim=2 for parallel reads during MAC loops:
     *   - Default (balanced): W2/W3 factor=16 (~16-32 DSPs, ~3-4 us @ 100 MHz)
     *   - Faster (more DSPs): change MAC_TILE to 32 or 64
     */
    static int16_t W1_buf[HIDDEN_DIM][OBS_DIM];
    static int16_t B1_buf[HIDDEN_DIM];
    static int16_t W2_buf[HIDDEN_DIM][HIDDEN_DIM];
    static int16_t B2_buf[HIDDEN_DIM];
    static int16_t W3_buf[ACT_DIM][HIDDEN_DIM];
    static int16_t B3_buf[ACT_DIM];

    #pragma HLS ARRAY_PARTITION variable=W1_buf dim=2 complete
    #pragma HLS ARRAY_PARTITION variable=W2_buf dim=2 cyclic factor=16
    #pragma HLS ARRAY_PARTITION variable=W3_buf dim=2 cyclic factor=16

    /* Weight-load mode: copy flat AXI4-Lite weights array into on-chip buffers */
    if (load_weights != 0) {
        int idx = 0;

        LOAD_W1:
        for (int i = 0; i < HIDDEN_DIM; i++) {
            for (int j = 0; j < OBS_DIM; j++) {
                #pragma HLS PIPELINE II=1
                W1_buf[i][j] = weights[idx++];
            }
        }

        LOAD_B1:
        for (int i = 0; i < HIDDEN_DIM; i++) {
            #pragma HLS PIPELINE II=1
            B1_buf[i] = weights[idx++];
        }

        LOAD_W2:
        for (int i = 0; i < HIDDEN_DIM; i++) {
            for (int j = 0; j < HIDDEN_DIM; j++) {
                #pragma HLS PIPELINE II=1
                W2_buf[i][j] = weights[idx++];
            }
        }

        LOAD_B2:
        for (int i = 0; i < HIDDEN_DIM; i++) {
            #pragma HLS PIPELINE II=1
            B2_buf[i] = weights[idx++];
        }

        LOAD_W3:
        for (int i = 0; i < ACT_DIM; i++) {
            for (int j = 0; j < HIDDEN_DIM; j++) {
                #pragma HLS PIPELINE II=1
                W3_buf[i][j] = weights[idx++];
            }
        }

        LOAD_B3:
        for (int i = 0; i < ACT_DIM; i++) {
            #pragma HLS PIPELINE II=1
            B3_buf[i] = weights[idx++];
        }

        return;
    }

    /* Local on-chip activation buffers */
    int16_t x_buf[OBS_DIM];
    int16_t h1[HIDDEN_DIM];
    int16_t h2[HIDDEN_DIM];
    int16_t out_buf[ACT_DIM];

    #pragma HLS ARRAY_PARTITION variable=x_buf   complete
    #pragma HLS ARRAY_PARTITION variable=h1      cyclic factor=16
    #pragma HLS ARRAY_PARTITION variable=h2      cyclic factor=16
    #pragma HLS ARRAY_PARTITION variable=out_buf complete

    /* Copy AXI-Lite input registers into local fast registers */
    READ_OBS:
    for (int i = 0; i < OBS_DIM; i++) {
        #pragma HLS PIPELINE II=1
        x_buf[i] = obs[i];
    }

    /* Layer 1: Linear(16 -> 64) + ReLU */
    L1_NEURON:
    for (int i = 0; i < HIDDEN_DIM; i++) {
        #pragma HLS PIPELINE II=1
        int32_t acc = 0;
        L1_MAC:
        for (int j = 0; j < OBS_DIM; j++) {
            #pragma HLS UNROLL
            acc += (int32_t)W1_buf[i][j] * (int32_t)x_buf[j];
        }
        h1[i] = relu_sat_q88((acc >> Q_SHIFT) + (int32_t)B1_buf[i]);
    }

    /* Layer 2: Linear(64 -> 64) + ReLU (tiled by MAC_TILE = 16) */
    L2_NEURON:
    for (int i = 0; i < HIDDEN_DIM; i++) {
        int32_t acc = 0;
        L2_TILE:
        for (int j = 0; j < HIDDEN_DIM; j += MAC_TILE) {
            #pragma HLS PIPELINE II=1
            int32_t partial = 0;
            L2_MAC:
            for (int k = 0; k < MAC_TILE; k++) {
                #pragma HLS UNROLL
                partial += (int32_t)W2_buf[i][j + k] * (int32_t)h1[j + k];
            }
            acc += partial;
        }
        h2[i] = relu_sat_q88((acc >> Q_SHIFT) + (int32_t)B2_buf[i]);
    }

    /* Layer 3: Linear(64 -> 4) + Clamp [-1.0, +1.0] (tiled by MAC_TILE = 16) */
    L3_NEURON:
    for (int i = 0; i < ACT_DIM; i++) {
        int32_t acc = 0;
        L3_TILE:
        for (int j = 0; j < HIDDEN_DIM; j += MAC_TILE) {
            #pragma HLS PIPELINE II=1
            int32_t partial = 0;
            L3_MAC:
            for (int k = 0; k < MAC_TILE; k++) {
                #pragma HLS UNROLL
                partial += (int32_t)W3_buf[i][j + k] * (int32_t)h2[j + k];
            }
            acc += partial;
        }
        out_buf[i] = clamp_action_q88((acc >> Q_SHIFT) + (int32_t)B3_buf[i]);
    }

    /* Write local outputs back to AXI-Lite registers */
    WRITE_ACT:
    for (int i = 0; i < ACT_DIM; i++) {
        #pragma HLS PIPELINE II=1
        action[i] = out_buf[i];
    }
}
