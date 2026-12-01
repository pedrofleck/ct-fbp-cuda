/*
 * fbp_cuda_v2.cu
 * Versao CUDA v2 (Unified Memory + Grid-Stride Loops + dimensionamento por SMs + Prefetch):
 *  - Alocacao via Unified Memory (cudaMallocManaged)
 *  - Grid-Stride Loops nos dois kernels com grid dimensionado por cudaDevAttrMultiProcessorCount
 *  - Prefetch assincrono (cudaMemPrefetchAsync) com compatibilidade CUDA 12.x e 13.x
 *  - Flag opcional --no-prefetch para medir o impacto de Unified Memory Page Faults no nsys
 *
 * Uso:
 *   ./bin/fbp_cuda_v2 <input.sino> <out_prefix> [seq_ref.bin] [--no-prefetch]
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

static inline cudaError_t prefetch_to_device(const void *ptr, size_t bytes,
                                             int deviceId, cudaStream_t stream = 0) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc;
    loc.type = cudaMemLocationTypeDevice;
    loc.id = deviceId;
    return cudaMemPrefetchAsync(ptr, bytes, loc, 0, stream);
#else
    return cudaMemPrefetchAsync(ptr, bytes, deviceId, stream);
#endif
}

static inline cudaError_t prefetch_to_host(const void *ptr, size_t bytes,
                                           cudaStream_t stream = 0) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc;
    loc.type = cudaMemLocationTypeHost;
    loc.id = 0;
    return cudaMemPrefetchAsync(ptr, bytes, loc, 0, stream);
#else
    return cudaMemPrefetchAsync(ptr, bytes, cudaCpuDeviceId, stream);
#endif
}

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

/* Kernel 1: Filtro Ram-Lak com Grid-Stride Loop 1D (acesso coalescido em d) */
__global__ void filter_sinogram_v2(const float *sino, float *sino_filt,
                                   const float *kernel,
                                   int num_angles, int num_detectors) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t total = (size_t)num_angles * num_detectors;
    int k_center = num_detectors - 1;

    for (size_t pos = idx; pos < total; pos += stride) {
        int a = (int)(pos / num_detectors);
        int d = (int)(pos % num_detectors);
        const float *row_in = sino + (size_t)a * num_detectors;
        float acc = 0.0f;
        for (int j = 0; j < num_detectors; ++j) {
            acc += row_in[j] * kernel[(d - j) + k_center];
        }
        sino_filt[pos] = acc;
    }
}

/* Kernel 2: Backprojection com Grid-Stride Loop 1D (acesso coalescido em x) */
__global__ void backproject_v2(const float *sino_filt, float *img,
                               const float *cos_tab, const float *sin_tab,
                               int img_size, int num_angles, int num_detectors) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t total = (size_t)img_size * img_size;

    float center = 0.5f * (float)(img_size - 1);
    float det_center = 0.5f * (float)(num_detectors - 1);
    float scale = (float)M_PI / (float)num_angles;

    for (size_t pos = idx; pos < total; pos += stride) {
        int y = (int)(pos / img_size);
        int x = (int)(pos % img_size);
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
        img[pos] = (val < 0.0f) ? 0.0f : val;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Uso: %s <input.sino> <out_prefix> [seq_ref.bin] [--no-prefetch]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *out_prefix = argv[2];
    const char *ref_path = NULL;
    int use_prefetch = 1;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--no-prefetch") == 0) {
            use_prefetch = 0;
        } else if (!ref_path) {
            ref_path = argv[i];
        }
    }

    SinogramHeader hdr;
    float *tmp_sino = NULL;
    if (read_sinogram_file(in_path, &hdr, &tmp_sino) != 0) {
        return 1;
    }

    int N = (int)hdr.img_size;
    int A = (int)hdr.num_angles;
    int D = (int)hdr.num_detectors;
    int S = (int)hdr.num_slices;

    size_t img_elems = (size_t)N * N;
    size_t sino_elems = (size_t)A * D;
    size_t total_img_bytes = (size_t)S * img_elems * sizeof(float);
    size_t total_sino_bytes = (size_t)S * sino_elems * sizeof(float);
    size_t sino_slice_bytes = sino_elems * sizeof(float);
    size_t kern_bytes = (size_t)(2 * D - 1) * sizeof(float);
    size_t trig_bytes = (size_t)A * sizeof(float);

    int deviceId = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, deviceId));

    /* Alocacao via Unified Memory */
    float *sino_vol, *sino_filt, *recon_vol, *kernel, *cos_tab, *sin_tab;
    CUDA_CHECK(cudaMallocManaged(&sino_vol, total_sino_bytes));
    CUDA_CHECK(cudaMallocManaged(&sino_filt, sino_slice_bytes));
    CUDA_CHECK(cudaMallocManaged(&recon_vol, total_img_bytes));
    CUDA_CHECK(cudaMallocManaged(&kernel, kern_bytes));
    CUDA_CHECK(cudaMallocManaged(&cos_tab, trig_bytes));
    CUDA_CHECK(cudaMallocManaged(&sin_tab, trig_bytes));

    /* Inicializacao na CPU (paginas residentes no host antes do timer) */
    memcpy(sino_vol, tmp_sino, total_sino_bytes);
    free(tmp_sino);
    build_ramlak_kernel(kernel, D);
    for (int a = 0; a < A; ++a) {
        float theta = (float)a * (float)M_PI / (float)A;
        cos_tab[a] = cosf(theta);
        sin_tab[a] = sinf(theta);
    }

    int threads_per_block = 256;
    int num_blocks = numSMs * 32;

    cudaEvent_t ev_f0, ev_f1, ev_b0, ev_b1;
    CUDA_CHECK(cudaEventCreate(&ev_f0));
    CUDA_CHECK(cudaEventCreate(&ev_f1));
    CUDA_CHECK(cudaEventCreate(&ev_b0));
    CUDA_CHECK(cudaEventCreate(&ev_b1));

    double t_total_start = get_time_sec();

    if (use_prefetch) {
        CUDA_CHECK(prefetch_to_device(sino_vol, total_sino_bytes, deviceId));
        CUDA_CHECK(prefetch_to_device(sino_filt, sino_slice_bytes, deviceId));
        CUDA_CHECK(prefetch_to_device(recon_vol, total_img_bytes, deviceId));
        CUDA_CHECK(prefetch_to_device(kernel, kern_bytes, deviceId));
        CUDA_CHECK(prefetch_to_device(cos_tab, trig_bytes, deviceId));
        CUDA_CHECK(prefetch_to_device(sin_tab, trig_bytes, deviceId));
    }

    float total_filt_ms = 0.0f;
    float total_bp_ms = 0.0f;

    for (int s = 0; s < S; ++s) {
        const float *sino = sino_vol + (size_t)s * sino_elems;
        float *img = recon_vol + (size_t)s * img_elems;

        CUDA_CHECK(cudaEventRecord(ev_f0));
        filter_sinogram_v2<<<num_blocks, threads_per_block>>>(sino, sino_filt, kernel, A, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_f1));

        CUDA_CHECK(cudaEventRecord(ev_b0));
        backproject_v2<<<num_blocks, threads_per_block>>>(sino_filt, img, cos_tab, sin_tab, N, A, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_b1));

        CUDA_CHECK(cudaEventSynchronize(ev_b1));
        float f_ms = 0.0f, b_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&f_ms, ev_f0, ev_f1));
        CUDA_CHECK(cudaEventElapsedTime(&b_ms, ev_b0, ev_b1));
        total_filt_ms += f_ms;
        total_bp_ms += b_ms;
    }

    if (use_prefetch) {
        CUDA_CHECK(prefetch_to_host(recon_vol, total_img_bytes));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Forca leitura na CPU para incluir eventual migracao de volta no e2e (justo com v1 D2H) */
    volatile float sink = recon_vol[0] + recon_vol[(size_t)S * img_elems - 1];
    (void)sink;

    double t_total_end = get_time_sec();

    char path_bin[512], path_pgm[512];
    snprintf(path_bin, sizeof(path_bin), "%s_v2.bin", out_prefix);
    snprintf(path_pgm, sizeof(path_pgm), "%s_v2_s0.pgm", out_prefix);

    write_raw_float(path_bin, recon_vol, (size_t)S * img_elems);
    save_pgm(path_pgm, recon_vol, N, N, 0, 0.0f, 1.0f);

    printf("[fbp_cuda_v2|%s] %dx%d | angles=%d | slices=%d | SMs=%d | grid=%dx%d | filter=%.4fs | backproj=%.4fs | total_e2e=%.4fs\n",
           use_prefetch ? "prefetch" : "no-prefetch",
           N, N, A, S, numSMs, num_blocks, threads_per_block,
           total_filt_ms * 1e-3, total_bp_ms * 1e-3,
           t_total_end - t_total_start);

    if (ref_path) {
        float *ref_vol = (float *)malloc(total_img_bytes);
        if (ref_vol && read_raw_float(ref_path, ref_vol, (size_t)S * img_elems) == 0) {
            double rmse = 0.0, max_err = 0.0;
            compute_error_metrics(ref_vol, recon_vol, (size_t)S * img_elems, &rmse, &max_err);
            printf("  Validacao vs fbp_seq: RMSE=%.6e | MaxErr=%.6e [%s]\n",
                   rmse, max_err, (rmse < 1e-4) ? "PASS" : "FAIL");
        }
        free(ref_vol);
    }

    CUDA_CHECK(cudaEventDestroy(ev_f0));
    CUDA_CHECK(cudaEventDestroy(ev_f1));
    CUDA_CHECK(cudaEventDestroy(ev_b0));
    CUDA_CHECK(cudaEventDestroy(ev_b1));
    CUDA_CHECK(cudaFree(sino_vol));
    CUDA_CHECK(cudaFree(sino_filt));
    CUDA_CHECK(cudaFree(recon_vol));
    CUDA_CHECK(cudaFree(kernel));
    CUDA_CHECK(cudaFree(cos_tab));
    CUDA_CHECK(cudaFree(sin_tab));
    return 0;
}
