/*
 * fbp_cuda_v1.cu
 * Versao CUDA v1 (baseline explicito):
 *  - Alocacao explicita (cudaMalloc) e copias sincronas (cudaMemcpy H2D/D2H)
 *  - Grid 2D (1 thread por elemento no filtro Ram-Lak e 1 thread por pixel na retroprojecao)
 *  - Processamento fatia por fatia (sem streams, sem Unified Memory, sem Shared Memory)
 *
 * Uso:
 *   ./bin/fbp_cuda_v1 <input.sino> <out_prefix> [seq_ref.bin]
 */

#include <cuda_runtime.h>
#include "fbp_common.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA erro em %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static void build_ramlak_kernel(float *kernel, int num_detectors) {
    int center = num_detectors - 1;
    int len = 2 * num_detectors - 1;
    for (int i = 0; i < len; ++i) {
        int n = i - center;
        if (n == 0) {
            kernel[i] = 0.25f;
        } else if ((n & 1) == 0) {
            kernel[i] = 0.0f;
        } else {
            float nf = (float)n;
            kernel[i] = -1.0f / ((float)(M_PI * M_PI) * nf * nf);
        }
    }
}

/* Kernel 1: Convolucao 1D Ram-Lak — 1 thread por (detector d, angulo a) */
__global__ void filter_sinogram_v1(const float *sino, float *sino_filt,
                                   const float *kernel,
                                   int num_angles, int num_detectors) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;

    if (d >= num_detectors || a >= num_angles) return;

    int k_center = num_detectors - 1;
    const float *row_in = sino + (size_t)a * num_detectors;
    float acc = 0.0f;

    for (int j = 0; j < num_detectors; ++j) {
        acc += row_in[j] * kernel[(d - j) + k_center];
    }
    sino_filt[(size_t)a * num_detectors + d] = acc;
}

/* Kernel 2: Retroprojecao (Backprojection) — 1 thread por pixel (x, y) */
__global__ void backproject_v1(const float *sino_filt, float *img,
                               const float *cos_tab, const float *sin_tab,
                               int img_size, int num_angles, int num_detectors) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= img_size || y >= img_size) return;

    float center = 0.5f * (float)(img_size - 1);
    float det_center = 0.5f * (float)(num_detectors - 1);
    float scale = (float)M_PI / (float)num_angles;

    float xc = (float)x - center;
    float yc = (float)y - center;
    float sum = 0.0f;

    for (int a = 0; a < num_angles; ++a) {
        float t = xc * cos_tab[a] + yc * sin_tab[a] + det_center;
        int t0 = (int)floorf(t);
        if (t0 >= 0 && t0 < num_detectors - 1) {
            float frac = t - (float)t0;
            const float *row = sino_filt + (size_t)a * num_detectors;
            sum += (1.0f - frac) * row[t0] + frac * row[t0 + 1];
        }
    }

    float val = sum * scale;
    img[(size_t)y * img_size + x] = (val < 0.0f) ? 0.0f : val;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Uso: %s <input.sino> <out_prefix> [seq_ref.bin]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *out_prefix = argv[2];
    const char *ref_path = (argc >= 4) ? argv[3] : NULL;

    SinogramHeader hdr;
    float *h_sino_vol = NULL;
    if (read_sinogram_file(in_path, &hdr, &h_sino_vol) != 0) {
        return 1;
    }

    int N = (int)hdr.img_size;
    int A = (int)hdr.num_angles;
    int D = (int)hdr.num_detectors;
    int S = (int)hdr.num_slices;

    size_t img_elems = (size_t)N * N;
    size_t sino_elems = (size_t)A * D;
    size_t img_bytes = img_elems * sizeof(float);
    size_t sino_bytes = sino_elems * sizeof(float);
    size_t kern_bytes = (size_t)(2 * D - 1) * sizeof(float);
    size_t trig_bytes = (size_t)A * sizeof(float);

    float *h_recon_vol = (float *)malloc((size_t)S * img_bytes);
    float *h_kernel = (float *)malloc(kern_bytes);
    float *h_cos = (float *)malloc(trig_bytes);
    float *h_sin = (float *)malloc(trig_bytes);

    build_ramlak_kernel(h_kernel, D);
    for (int a = 0; a < A; ++a) {
        float theta = (float)a * (float)M_PI / (float)A;
        h_cos[a] = cosf(theta);
        h_sin[a] = sinf(theta);
    }

    /* Alocacao na GPU (1 fatia por vez) */
    float *d_sino, *d_sino_filt, *d_img, *d_kernel, *d_cos, *d_sin;
    CUDA_CHECK(cudaMalloc(&d_sino, sino_bytes));
    CUDA_CHECK(cudaMalloc(&d_sino_filt, sino_bytes));
    CUDA_CHECK(cudaMalloc(&d_img, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_kernel, kern_bytes));
    CUDA_CHECK(cudaMalloc(&d_cos, trig_bytes));
    CUDA_CHECK(cudaMalloc(&d_sin, trig_bytes));

    /* Eventos para medir tempo puro de kernel */
    cudaEvent_t ev_f0, ev_f1, ev_b0, ev_b1;
    CUDA_CHECK(cudaEventCreate(&ev_f0));
    CUDA_CHECK(cudaEventCreate(&ev_f1));
    CUDA_CHECK(cudaEventCreate(&ev_b0));
    CUDA_CHECK(cudaEventCreate(&ev_b1));

    /* Configuracao dos Grids 2D */
    dim3 block_filt(32, 8);
    dim3 grid_filt((D + block_filt.x - 1) / block_filt.x,
                   (A + block_filt.y - 1) / block_filt.y);

    dim3 block_bp(16, 16);
    dim3 grid_bp((N + block_bp.x - 1) / block_bp.x,
                 (N + block_bp.y - 1) / block_bp.y);

    double t_total_start = get_time_sec();

    CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel, kern_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos, trig_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin, trig_bytes, cudaMemcpyHostToDevice));

    float total_filt_ms = 0.0f;
    float total_bp_ms = 0.0f;

    for (int s = 0; s < S; ++s) {
        const float *h_sino = h_sino_vol + (size_t)s * sino_elems;
        float *h_img = h_recon_vol + (size_t)s * img_elems;

        CUDA_CHECK(cudaMemcpy(d_sino, h_sino, sino_bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(ev_f0));
        filter_sinogram_v1<<<grid_filt, block_filt>>>(d_sino, d_sino_filt, d_kernel, A, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_f1));

        CUDA_CHECK(cudaEventRecord(ev_b0));
        backproject_v1<<<grid_bp, block_bp>>>(d_sino_filt, d_img, d_cos, d_sin, N, A, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_b1));

        CUDA_CHECK(cudaMemcpy(h_img, d_img, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventSynchronize(ev_b1));

        float f_ms = 0.0f, b_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&f_ms, ev_f0, ev_f1));
        CUDA_CHECK(cudaEventElapsedTime(&b_ms, ev_b0, ev_b1));
        total_filt_ms += f_ms;
        total_bp_ms += b_ms;
    }

    double t_total_end = get_time_sec();

    char path_bin[512], path_pgm[512];
    snprintf(path_bin, sizeof(path_bin), "%s_v1.bin", out_prefix);
    snprintf(path_pgm, sizeof(path_pgm), "%s_v1_s0.pgm", out_prefix);

    write_raw_float(path_bin, h_recon_vol, (size_t)S * img_elems);
    save_pgm(path_pgm, h_recon_vol, N, N, 0, 0.0f, 1.0f);

    printf("[fbp_cuda_v1] %dx%d | angles=%d | slices=%d | filter=%.4fs | backproj=%.4fs | total_e2e=%.4fs\n",
           N, N, A, S, total_filt_ms * 1e-3, total_bp_ms * 1e-3,
           t_total_end - t_total_start);

    if (ref_path) {
        float *ref_vol = (float *)malloc((size_t)S * img_bytes);
        if (ref_vol && read_raw_float(ref_path, ref_vol, (size_t)S * img_elems) == 0) {
            double rmse = 0.0, max_err = 0.0;
            compute_error_metrics(ref_vol, h_recon_vol, (size_t)S * img_elems, &rmse, &max_err);
            printf("  Validacao vs fbp_seq: RMSE=%.6e | MaxErr=%.6e [%s]\n",
                   rmse, max_err, (rmse < 1e-4) ? "PASS" : "FAIL");
        }
        free(ref_vol);
    }

    CUDA_CHECK(cudaEventDestroy(ev_f0));
    CUDA_CHECK(cudaEventDestroy(ev_f1));
    CUDA_CHECK(cudaEventDestroy(ev_b0));
    CUDA_CHECK(cudaEventDestroy(ev_b1));
    CUDA_CHECK(cudaFree(d_sino));
    CUDA_CHECK(cudaFree(d_sino_filt));
    CUDA_CHECK(cudaFree(d_img));
    CUDA_CHECK(cudaFree(d_kernel));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));

    free(h_sino_vol);
    free(h_recon_vol);
    free(h_kernel);
    free(h_cos);
    free(h_sin);
    return 0;
}
