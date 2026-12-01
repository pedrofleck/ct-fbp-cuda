/*
 * fbp_cuda_v3.cu
 * Versao CUDA v3 (Concurrent CUDA Streams + Pinned Memory):
 *  - Memoria host fixada (cudaMallocHost) para DMA assincrono real via PCIe
 *  - Multiplos streams concorrentes (padrao: 4) processando fatias em pipeline:
 *      H2D (cudaMemcpyAsync) -> filter_kernel -> backproj_kernel -> D2H (cudaMemcpyAsync)
 *  - Kernels 2D coalescidos (sem divisao inteira de indice 1D)
 *  - Sincronizacao unica ao final de todas as fatias
 *
 * Uso:
 *   ./bin/fbp_cuda_v3 <input.sino> <out_prefix> [seq_ref.bin] [num_streams]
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
        if (n == 0) kernel[i] = 0.25f;
        else if ((n & 1) == 0) kernel[i] = 0.0f;
        else {
            float nf = (float)n;
            kernel[i] = -1.0f / ((float)(M_PI * M_PI) * nf * nf);
        }
    }
}

/* Kernel 1: Filtro Ram-Lak 2D coalescido */
__global__ void filter_sinogram_v3(const float *sino, float *sino_filt,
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

/* Kernel 2: Backprojection 2D */
__global__ void backproject_v3(const float *sino_filt, float *img,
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
        fprintf(stderr, "Uso: %s <input.sino> <out_prefix> [seq_ref.bin] [num_streams]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *out_prefix = argv[2];
    const char *ref_path = (argc >= 4 && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
    int num_streams = (argc >= 5) ? atoi(argv[4]) : 4;
    if (num_streams < 1) num_streams = 1;
    if (num_streams > 16) num_streams = 16;

    SinogramHeader hdr;
    float *tmp_sino = NULL;
    if (read_sinogram_file(in_path, &hdr, &tmp_sino) != 0) return 1;

    int N = (int)hdr.img_size, A = (int)hdr.num_angles;
    int D = (int)hdr.num_detectors, S = (int)hdr.num_slices;
    if (num_streams > S) num_streams = S;

    size_t img_elems = (size_t)N * N;
    size_t sino_elems = (size_t)A * D;
    size_t img_bytes = img_elems * sizeof(float);
    size_t sino_bytes = sino_elems * sizeof(float);
    size_t total_img_bytes = (size_t)S * img_bytes;
    size_t total_sino_bytes = (size_t)S * sino_bytes;
    size_t kern_bytes = (size_t)(2 * D - 1) * sizeof(float);
    size_t trig_bytes = (size_t)A * sizeof(float);

    /* Memoria host Pinned (page-locked) para permitir cudaMemcpyAsync real */
    float *h_sino_vol = NULL, *h_recon_vol = NULL;
    CUDA_CHECK(cudaMallocHost(&h_sino_vol, total_sino_bytes));
    CUDA_CHECK(cudaMallocHost(&h_recon_vol, total_img_bytes));
    memcpy(h_sino_vol, tmp_sino, total_sino_bytes);
    free(tmp_sino);

    float *h_kernel = (float *)malloc(kern_bytes);
    float *h_cos = (float *)malloc(trig_bytes);
    float *h_sin = (float *)malloc(trig_bytes);
    build_ramlak_kernel(h_kernel, D);
    for (int a = 0; a < A; ++a) {
        float theta = (float)a * (float)M_PI / (float)A;
        h_cos[a] = cosf(theta);
        h_sin[a] = sinf(theta);
    }

    /* Tabelas compartilhadas somente-leitura na GPU */
    float *d_kernel, *d_cos, *d_sin;
    CUDA_CHECK(cudaMalloc(&d_kernel, kern_bytes));
    CUDA_CHECK(cudaMalloc(&d_cos, trig_bytes));
    CUDA_CHECK(cudaMalloc(&d_sin, trig_bytes));

    /* Buffers e streams independentes para pipeline concorrente */
    cudaStream_t streams[16];
    float *d_sino[16], *d_sino_filt[16], *d_img[16];
    for (int k = 0; k < num_streams; ++k) {
        CUDA_CHECK(cudaStreamCreate(&streams[k]));
        CUDA_CHECK(cudaMalloc(&d_sino[k], sino_bytes));
        CUDA_CHECK(cudaMalloc(&d_sino_filt[k], sino_bytes));
        CUDA_CHECK(cudaMalloc(&d_img[k], img_bytes));
    }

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

    /* Disparo assincrono em pipeline (round-robin entre streams) */
    for (int s = 0; s < S; ++s) {
        int k = s % num_streams;
        const float *h_sino = h_sino_vol + (size_t)s * sino_elems;
        float *h_img = h_recon_vol + (size_t)s * img_elems;

        CUDA_CHECK(cudaMemcpyAsync(d_sino[k], h_sino, sino_bytes,
                                   cudaMemcpyHostToDevice, streams[k]));
        filter_sinogram_v3<<<grid_filt, block_filt, 0, streams[k]>>>(
            d_sino[k], d_sino_filt[k], d_kernel, A, D);
        CUDA_CHECK(cudaGetLastError());
        backproject_v3<<<grid_bp, block_bp, 0, streams[k]>>>(
            d_sino_filt[k], d_img[k], d_cos, d_sin, N, A, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_img, d_img[k], img_bytes,
                                   cudaMemcpyDeviceToHost, streams[k]));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double t_total_end = get_time_sec();

    char path_bin[512], path_pgm[512];
    snprintf(path_bin, sizeof(path_bin), "%s_v3.bin", out_prefix);
    snprintf(path_pgm, sizeof(path_pgm), "%s_v3_s0.pgm", out_prefix);
    write_raw_float(path_bin, h_recon_vol, (size_t)S * img_elems);
    save_pgm(path_pgm, h_recon_vol, N, N, 0, 0.0f, 1.0f);

    printf("[fbp_cuda_v3|streams=%d] %dx%d | angles=%d | slices=%d | total_e2e=%.4fs\n",
           num_streams, N, N, A, S, t_total_end - t_total_start);

    if (ref_path) {
        float *ref_vol = (float *)malloc(total_img_bytes);
        if (ref_vol && read_raw_float(ref_path, ref_vol, (size_t)S * img_elems) == 0) {
            double rmse = 0.0, max_err = 0.0;
            compute_error_metrics(ref_vol, h_recon_vol, (size_t)S * img_elems, &rmse, &max_err);
            printf("  Validacao vs fbp_seq: RMSE=%.6e | MaxErr=%.6e [%s]\n",
                   rmse, max_err, (rmse < 1e-4) ? "PASS" : "FAIL");
        }
        free(ref_vol);
    }

    for (int k = 0; k < num_streams; ++k) {
        CUDA_CHECK(cudaStreamDestroy(streams[k]));
        CUDA_CHECK(cudaFree(d_sino[k]));
        CUDA_CHECK(cudaFree(d_sino_filt[k]));
        CUDA_CHECK(cudaFree(d_img[k]));
    }
    CUDA_CHECK(cudaFree(d_kernel));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFreeHost(h_sino_vol));
    CUDA_CHECK(cudaFreeHost(h_recon_vol));
    free(h_kernel);
    free(h_cos);
    free(h_sin);
    return 0;
}
