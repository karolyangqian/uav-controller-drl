/*
 * AMD Kria KR260 Hardware-in-the-Loop (HIL) C Client.
 *
 * Supports two execution backends behind the exact same UDP binary protocol:
 *   1. Default (PS CPU): Q8.8 fixed-point C inference on ARM Cortex-A53 / x86.
 *   2. --hw    (PL FPGA): AXI4-Lite UIO mmap() offload to the synthesized
 *                         quadrotor_hls Vitis HLS IP core with runtime-writable
 *                         weights uploaded once at startup.
 *
 * Build (CPU-only / local loopback):
 *   gcc -O3 deployment/kria_client.c -o deployment/kria_client
 *
 * Build (KR260 PL offload, after xquadrotor_hls_hw.h is generated):
 *   gcc -O3 -DUSE_VITIS_HW_H -Ideployment/fpga deployment/kria_client.c -o deployment/kria_client
 *   (or simply run: sudo ./scripts/setup_kria_pl.sh)
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <dirent.h>
#include <sys/mman.h>
#include <arpa/inet.h>
#include <sys/socket.h>

#include "weights.h"
#include "fpga/quadrotor_hls.h"

#ifdef USE_VITIS_HW_H
#include "xquadrotor_hls_hw.h"
#endif

#define STATE_MAGIC  0x55415653  // "UAVS"
#define ACTION_MAGIC 0x55415641  // "UAVA"
#define Q16_MAX      32767

#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t seq_id;
    float obs[16];
} StatePacket;

typedef struct {
    uint32_t magic;
    uint32_t seq_id;
    float action[4];
} ActionPacket;
#pragma pack(pop)

static volatile int g_running = 1;

void handle_sigint(int sig) {
    (void)sig;
    g_running = 0;
}

/* Pack weights.h arrays into flat Q8.8 buffer matching quadrotor_hls() layout */
static void pack_weights_flat(int16_t flat[WEIGHT_COUNT]) {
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

/* CPU Q8.8 Fixed-Point Forward Pass (bit-exact match with quadrotor_hls.cpp) */
static void quadrotor_forward_cpu(const int16_t x[OBS_DIM], int16_t out[ACT_DIM]) {
    /* Layer 1: 16 -> 64 with saturating ReLU */
    int16_t h1[HIDDEN_DIM];
    for (int i = 0; i < HIDDEN_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < OBS_DIM; j++) {
            acc += (int32_t)W1[i][j] * (int32_t)x[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B1[i];
        if (acc <= 0) {
            h1[i] = 0;
        } else if (acc > Q16_MAX) {
            h1[i] = Q16_MAX;
        } else {
            h1[i] = (int16_t)acc;
        }
    }

    /* Layer 2: 64 -> 64 with saturating ReLU */
    int16_t h2[HIDDEN_DIM];
    for (int i = 0; i < HIDDEN_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < HIDDEN_DIM; j++) {
            acc += (int32_t)W2[i][j] * (int32_t)h1[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B2[i];
        if (acc <= 0) {
            h2[i] = 0;
        } else if (acc > Q16_MAX) {
            h2[i] = Q16_MAX;
        } else {
            h2[i] = (int16_t)acc;
        }
    }

    /* Output Layer: 64 -> 4 with clamping to [-1.0, 1.0] in Q8.8 */
    for (int i = 0; i < ACT_DIM; i++) {
        int32_t acc = 0;
        for (int j = 0; j < HIDDEN_DIM; j++) {
            acc += (int32_t)W3[i][j] * (int32_t)h2[j];
        }
        acc = (acc >> Q_SHIFT) + (int32_t)B3[i];
        if (acc > Q_SCALE) acc = Q_SCALE;
        if (acc < -Q_SCALE) acc = -Q_SCALE;
        out[i] = (int16_t)acc;
    }
}

/* =========================================================================
 * PL AXI4-Lite UIO Backend (enabled when compiled with -DUSE_VITIS_HW_H)
 * ========================================================================= */
#ifdef USE_VITIS_HW_H

typedef struct {
    int fd;
    void *map_base;
    size_t map_size;
    volatile uint32_t *regs;
    char dev_path[280];
} PlAccelerator;

static inline void pl_write32(PlAccelerator *pl, uint32_t byte_offset, uint32_t val) {
    pl->regs[byte_offset >> 2] = val;
}

static inline uint32_t pl_read32(const PlAccelerator *pl, uint32_t byte_offset) {
    return pl->regs[byte_offset >> 2];
}

/* Write an int16_t array to a Vitis HLS s_axilite memory region */
static void pl_write_i16_array(
    PlAccelerator *pl,
    uint32_t base_offset,
    uint32_t elem_width_bits,
    const int16_t *src,
    int count
) {
    if (elem_width_bits == 16) {
        /* Standard Vitis HLS s_axilite packing: 2 x int16_t per 32-bit word */
        for (int i = 0; i < count; i += 2) {
            uint32_t lo = (uint16_t)src[i];
            uint32_t hi = (i + 1 < count) ? (uint32_t)(uint16_t)src[i + 1] : 0u;
            pl_write32(pl, base_offset + (uint32_t)(i * 2), lo | (hi << 16));
        }
    } else {
        /* Fallback if synthesized with 32-bit word stride per element */
        for (int i = 0; i < count; i++) {
            pl_write32(pl, base_offset + (uint32_t)(i * 4), (uint32_t)(int32_t)src[i]);
        }
    }
}

/* Read an int16_t array from a Vitis HLS s_axilite memory region */
static void pl_read_i16_array(
    const PlAccelerator *pl,
    uint32_t base_offset,
    uint32_t elem_width_bits,
    int16_t *dst,
    int count
) {
    if (elem_width_bits == 16) {
        for (int i = 0; i < count; i += 2) {
            uint32_t word = pl_read32(pl, base_offset + (uint32_t)(i * 2));
            dst[i] = (int16_t)(word & 0xFFFFu);
            if (i + 1 < count) {
                dst[i + 1] = (int16_t)((word >> 16) & 0xFFFFu);
            }
        }
    } else {
        for (int i = 0; i < count; i++) {
            dst[i] = (int16_t)(pl_read32(pl, base_offset + (uint32_t)(i * 4)) & 0xFFFFu);
        }
    }
}

static int pl_wait_done(const PlAccelerator *pl, uint32_t max_polls) {
    for (uint32_t p = 0; p < max_polls; p++) {
        if ((pl_read32(pl, XQUADROTOR_HLS_CONTROL_ADDR_AP_CTRL) & 0x2u) != 0u) {
            return 0;
        }
    }
    return -1;
}

static int pl_find_uio(char *out_path, size_t out_len, size_t *out_map_size) {
    DIR *dir = opendir("/sys/class/uio");
    if (!dir) {
        return -1;
    }

    struct dirent *ent;
    int found = -1;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "uio", 3) != 0) {
            continue;
        }
        char name_file[512];
        snprintf(name_file, sizeof(name_file), "/sys/class/uio/%s/name", ent->d_name);
        FILE *fp = fopen(name_file, "r");
        if (!fp) {
            continue;
        }
        char name_buf[128] = {0};
        if (fgets(name_buf, sizeof(name_buf), fp)) {
            name_buf[strcspn(name_buf, "\r\n")] = '\0';
            if (strstr(name_buf, "quadrotor_hls") != NULL) {
                snprintf(out_path, out_len, "/dev/%s", ent->d_name);
                *out_map_size = 0x10000;

                char size_file[512];
                snprintf(size_file, sizeof(size_file), "/sys/class/uio/%s/maps/map0/size", ent->d_name);
                FILE *sfp = fopen(size_file, "r");
                if (sfp) {
                    unsigned long sz = 0;
                    if (fscanf(sfp, "0x%lx", &sz) == 1 && sz >= 0x4000) {
                        *out_map_size = (size_t)sz;
                    }
                    fclose(sfp);
                }
                found = 0;
                fclose(fp);
                break;
            }
        }
        fclose(fp);
    }

    closedir(dir);
    return found;
}

static int pl_open(PlAccelerator *pl, const char *uio_override) {
    memset(pl, 0, sizeof(*pl));
    pl->fd = -1;
    pl->map_size = 0x10000;

    if (uio_override && uio_override[0] != '\0') {
        snprintf(pl->dev_path, sizeof(pl->dev_path), "%s", uio_override);
    } else if (pl_find_uio(pl->dev_path, sizeof(pl->dev_path), &pl->map_size) != 0) {
        fprintf(stderr, "[ERROR] Could not auto-locate UIO device named 'quadrotor_hls'.\n");
        fprintf(stderr, "        Ensure PL is loaded (sudo ./scripts/setup_kria_pl.sh) or pass --uio /dev/uioX.\n");
        return -1;
    }

    pl->fd = open(pl->dev_path, O_RDWR | O_SYNC);
    if (pl->fd < 0) {
        fprintf(stderr, "[ERROR] Failed to open %s: %s (try running with sudo)\n",
                pl->dev_path, strerror(errno));
        return -1;
    }

    pl->map_base = mmap(NULL, pl->map_size, PROT_READ | PROT_WRITE, MAP_SHARED, pl->fd, 0);
    if (pl->map_base == MAP_FAILED) {
        fprintf(stderr, "[ERROR] mmap(%s, %zu) failed: %s\n",
                pl->dev_path, pl->map_size, strerror(errno));
        close(pl->fd);
        pl->fd = -1;
        return -1;
    }

    pl->regs = (volatile uint32_t *)pl->map_base;
    return 0;
}

static void pl_close(PlAccelerator *pl) {
    if (pl->map_base && pl->map_base != MAP_FAILED) {
        munmap(pl->map_base, pl->map_size);
        pl->map_base = NULL;
    }
    if (pl->fd >= 0) {
        close(pl->fd);
        pl->fd = -1;
    }
}

static int pl_load_weights(PlAccelerator *pl, const int16_t weights[WEIGHT_COUNT]) {
    pl_write_i16_array(pl,
                       XQUADROTOR_HLS_CONTROL_ADDR_WEIGHTS_BASE,
                       XQUADROTOR_HLS_CONTROL_WIDTH_WEIGHTS,
                       weights,
                       WEIGHT_COUNT);
    pl_write32(pl, XQUADROTOR_HLS_CONTROL_ADDR_LOAD_WEIGHTS_DATA, 1u);
    pl_write32(pl, XQUADROTOR_HLS_CONTROL_ADDR_AP_CTRL, 0x1u); /* ap_start */

    if (pl_wait_done(pl, 50000000u) != 0) {
        fprintf(stderr, "[ERROR] Timed out waiting for PL ap_done during weight upload.\n");
        return -1;
    }
    pl_write32(pl, XQUADROTOR_HLS_CONTROL_ADDR_LOAD_WEIGHTS_DATA, 0u);
    return 0;
}

static int quadrotor_forward_pl(PlAccelerator *pl, const int16_t x[OBS_DIM], int16_t out[ACT_DIM]) {
    pl_write_i16_array(pl,
                       XQUADROTOR_HLS_CONTROL_ADDR_OBS_BASE,
                       XQUADROTOR_HLS_CONTROL_WIDTH_OBS,
                       x,
                       OBS_DIM);
    pl_write32(pl, XQUADROTOR_HLS_CONTROL_ADDR_LOAD_WEIGHTS_DATA, 0u);
    pl_write32(pl, XQUADROTOR_HLS_CONTROL_ADDR_AP_CTRL, 0x1u); /* ap_start */

    if (pl_wait_done(pl, 10000000u) != 0) {
        fprintf(stderr, "[ERROR] Timed out waiting for PL ap_done during inference.\n");
        return -1;
    }

    pl_read_i16_array(pl,
                      XQUADROTOR_HLS_CONTROL_ADDR_ACTION_BASE,
                      XQUADROTOR_HLS_CONTROL_WIDTH_ACTION,
                      out,
                      ACT_DIM);
    return 0;
}

#endif /* USE_VITIS_HW_H */

int main(int argc, char *argv[]) {
    int client_port = 5005;
    int server_port = 5006;
    const char *server_ip = "127.0.0.1";
    const char *uio_path = NULL;
    int max_steps = 0;
    int use_hw = 0;

    /* Parse CLI options */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            client_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            server_ip = argv[++i];
        } else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            server_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            max_steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--hw") == 0) {
            use_hw = 1;
        } else if (strcmp(argv[i], "--uio") == 0 && i + 1 < argc) {
            uio_path = argv[++i];
            use_hw = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-p client_port] [-s server_ip] [-r server_port] [-m max_steps] [--hw] [--uio /dev/uioX]\n", argv[0]);
            return 0;
        }
    }

    signal(SIGINT, handle_sigint);
    signal(SIGTERM, handle_sigint);

#ifdef USE_VITIS_HW_H
    PlAccelerator pl;
    pl.fd = -1;
    pl.map_base = NULL;
    if (use_hw) {
        if (pl_open(&pl, uio_path) != 0) {
            return 1;
        }
        int16_t flat_weights[WEIGHT_COUNT];
        pack_weights_flat(flat_weights);

        struct timespec w0, w1;
        clock_gettime(CLOCK_MONOTONIC, &w0);
        if (pl_load_weights(&pl, flat_weights) != 0) {
            pl_close(&pl);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &w1);
        double load_ms = (w1.tv_sec - w0.tv_sec) * 1e3 + (w1.tv_nsec - w0.tv_nsec) / 1e6;
        printf("[PL INIT] Mapped %s (%zu B) and uploaded %d Q8.8 weights in %.3f ms.\n",
               pl.dev_path, pl.map_size, WEIGHT_COUNT, load_ms);
    }
#else
    if (use_hw) {
        (void)uio_path;
        (void)pack_weights_flat;
        fprintf(stderr, "[ERROR] --hw requested, but this binary was compiled without PL support.\n");
        fprintf(stderr, "        Generate deployment/fpga/xquadrotor_hls_hw.h via Vitis HLS and rebuild with:\n");
        fprintf(stderr, "        gcc -O3 -DUSE_VITIS_HW_H -Ideployment/fpga deployment/kria_client.c -o deployment/kria_client\n");
        return 1;
    }
    (void)pack_weights_flat;
#endif

    printf("============================================================\n");
    printf("  AMD Kria KR260 Fixed-Point C HIL Inference Client\n");
    printf("============================================================\n");
    printf("  Backend:             %s\n", use_hw ? "FPGA PL Accelerator (AXI4-Lite UIO)" : "PS CPU Software (Q8.8 C)");
    printf("  Listening on Port:   %d\n", client_port);
    printf("  Server Target:       %s:%d\n", server_ip, server_port);
    printf("  Arithmetic Mode:     Signed 16-Bit Q8.8 Fixed-Point\n");
    printf("============================================================\n");

    /* Create UDP Socket */
    int sockfd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sockfd < 0) {
        perror("[ERROR] Failed to create UDP socket");
#ifdef USE_VITIS_HW_H
        if (use_hw) pl_close(&pl);
#endif
        return 1;
    }

    struct sockaddr_in client_addr, server_addr;
    memset(&client_addr, 0, sizeof(client_addr));
    client_addr.sin_family = AF_INET;
    client_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    client_addr.sin_port = htons(client_port);

    if (bind(sockfd, (struct sockaddr *)&client_addr, sizeof(client_addr)) < 0) {
        perror("[ERROR] Failed to bind client socket");
        close(sockfd);
#ifdef USE_VITIS_HW_H
        if (use_hw) pl_close(&pl);
#endif
        return 1;
    }

    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(server_port);
    if (inet_pton(AF_INET, server_ip, &server_addr.sin_addr) <= 0) {
        perror("[ERROR] Invalid server IP address");
        close(sockfd);
#ifdef USE_VITIS_HW_H
        if (use_hw) pl_close(&pl);
#endif
        return 1;
    }

    /* Set 100ms socket timeout so loop can check g_running */
    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 100000;
    setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    StatePacket in_pkt;
    ActionPacket out_pkt;
    out_pkt.magic = ACTION_MAGIC;

    uint32_t step_count = 0;
    double total_infer_us = 0.0;
    struct timespec t0, t1;

    printf("\n[READY] Listening for simulation states... (Press Ctrl+C to terminate)\n\n");

    while (g_running) {
        ssize_t n = recv(sockfd, &in_pkt, sizeof(StatePacket), 0);
        if (n < 0) {
            continue;
        }

        if (n != sizeof(StatePacket) || in_pkt.magic != STATE_MAGIC) {
            continue;
        }

        /* Measure microsecond inference latency */
        clock_gettime(CLOCK_MONOTONIC, &t0);

        /* Convert incoming float observations to Q8.8 fixed-point int16_t */
        int16_t q_x[OBS_DIM];
        for (int i = 0; i < OBS_DIM; i++) {
            float scaled = in_pkt.obs[i] * (float)Q_SCALE;
            int32_t q = (int32_t)(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
            if (q > 32767) q = 32767;
            if (q < -32768) q = -32768;
            q_x[i] = (int16_t)q;
        }

        /* Execute forward pass (PL AXI4-Lite or PS CPU fallback) */
        int16_t q_out[ACT_DIM];
#ifdef USE_VITIS_HW_H
        if (use_hw) {
            if (quadrotor_forward_pl(&pl, q_x, q_out) != 0) {
                break;
            }
        } else {
            quadrotor_forward_cpu(q_x, q_out);
        }
#else
        quadrotor_forward_cpu(q_x, q_out);
#endif

        /* Convert back to floating-point action for transmission */
        out_pkt.seq_id = in_pkt.seq_id;
        for (int i = 0; i < ACT_DIM; i++) {
            out_pkt.action[i] = (float)q_out[i] / (float)Q_SCALE;
        }

        clock_gettime(CLOCK_MONOTONIC, &t1);
        double infer_us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
        total_infer_us += infer_us;

        /* Transmit ActionPacket back to server */
        sendto(sockfd, &out_pkt, sizeof(ActionPacket), 0, (struct sockaddr *)&server_addr, sizeof(server_addr));

        step_count++;
        if (step_count % 50 == 0) {
            printf("[KRIA %s] Step %5u | Seq %5u | Latency: %5.2f µs | Action: [%5.2f, %5.2f, %5.2f, %5.2f]\n",
                   use_hw ? "PL" : "PS",
                   step_count, in_pkt.seq_id, infer_us,
                   out_pkt.action[0], out_pkt.action[1], out_pkt.action[2], out_pkt.action[3]);
        }

        if (max_steps > 0 && step_count >= (uint32_t)max_steps) {
            break;
        }
    }

    close(sockfd);
#ifdef USE_VITIS_HW_H
    if (use_hw) pl_close(&pl);
#endif

    printf("\n============================================================\n");
    printf("  Kria KR260 Fixed-Point C Client Benchmark Summary\n");
    printf("============================================================\n");
    printf("  Backend:               %s\n", use_hw ? "PL AXI4-Lite UIO" : "PS CPU Software");
    printf("  Total Inferences:      %u\n", step_count);
    if (step_count > 0) {
        double avg_lat = total_infer_us / step_count;
        printf("  Average Latency:       %.3f microseconds / inference\n", avg_lat);
        printf("  Throughput Capacity:   %.1f kHz (%.0f inferences/sec)\n", 1000.0 / avg_lat, 1e6 / avg_lat);
    }
    printf("============================================================\n");

    return 0;
}
