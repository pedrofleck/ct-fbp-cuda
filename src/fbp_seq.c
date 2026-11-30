/*
 * fbp_seq.c
 * Versao sequencial (baseline CPU) da Reconstrucao de Tomografia Computadorizada
 * por Retroprojecao Filtrada (Filtered Backprojection - FBP) com filtro Ram-Lak.
 *
 * Uso:
 *   ./bin/fbp_seq <input.sino> <out_prefix> [phantom_ref.bin]
 */

#include "fbp_common.h"

/* Gera o kernel espacial do filtro rampa Ram-Lak de tamanho (2*N_d - 1) */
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

/* Etapa 1: Convolucao 1D ao longo dos detectores para cada angulo */
static void filter_sinogram_seq(const float *sino, float *sino_filt,
                                const float *kernel,
                                int num_angles, int num_detectors) {
    int k_center = num_detectors - 1;
    for (int a = 0; a < num_angles; ++a) {
        const float *row_in = sino + (size_t)a * num_detectors;
        float *row_out = sino_filt + (size_t)a * num_detectors;
        for (int d = 0; d < num_detectors; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < num_detectors; ++j) {
                acc += row_in[j] * kernel[(d - j) + k_center];
            }
            row_out[d] = acc;
        }
    }
}

/* Etapa 2: Retroprojecao (Backprojection) com interpolacao linear */
static void backproject_seq(const float *sino_filt, float *img,
                            const float *cos_tab, const float *sin_tab,
                            int img_size, int num_angles, int num_detectors) {
    float center = 0.5f * (float)(img_size - 1);
    float det_center = 0.5f * (float)(num_detectors - 1);
    float scale = (float)M_PI / (float)num_angles;

    for (int y = 0; y < img_size; ++y) {
        float yc = (float)y - center;
        for (int x = 0; x < img_size; ++x) {
            float xc = (float)x - center;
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
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Uso: %s <input.sino> <out_prefix> [phantom_ref.bin]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    const char *out_prefix = argv[2];
    const char *ref_path = (argc >= 4) ? argv[3] : NULL;

    SinogramHeader hdr;
    float *sino_vol = NULL;
    if (read_sinogram_file(in_path, &hdr, &sino_vol) != 0) {
        return 1;
    }

    int N = (int)hdr.img_size;
    int A = (int)hdr.num_angles;
    int D = (int)hdr.num_detectors;
    int S = (int)hdr.num_slices;

    size_t img_elems = (size_t)N * N;
    size_t sino_elems = (size_t)A * D;

    float *sino_filt = (float *)malloc(sino_elems * sizeof(float));
    float *recon_vol = (float *)malloc((size_t)S * img_elems * sizeof(float));
    float *kernel = (float *)malloc((size_t)(2 * D - 1) * sizeof(float));
    float *cos_tab = (float *)malloc((size_t)A * sizeof(float));
    float *sin_tab = (float *)malloc((size_t)A * sizeof(float));

    if (!sino_filt || !recon_vol || !kernel || !cos_tab || !sin_tab) {
        fprintf(stderr, "Erro de alocacao de memoria.\n");
        return 1;
    }

    build_ramlak_kernel(kernel, D);
    for (int a = 0; a < A; ++a) {
        float theta = (float)a * (float)M_PI / (float)A;
        cos_tab[a] = cosf(theta);
        sin_tab[a] = sinf(theta);
    }

    double t_filter_total = 0.0;
    double t_bp_total = 0.0;
    double t_start = get_time_sec();

    for (int s = 0; s < S; ++s) {
        const float *sino = sino_vol + (size_t)s * sino_elems;
        float *img = recon_vol + (size_t)s * img_elems;

        double tf0 = get_time_sec();
        filter_sinogram_seq(sino, sino_filt, kernel, A, D);
        double tf1 = get_time_sec();

        backproject_seq(sino_filt, img, cos_tab, sin_tab, N, A, D);
        double tb1 = get_time_sec();

        t_filter_total += (tf1 - tf0);
        t_bp_total += (tb1 - tf1);
    }

    double t_end = get_time_sec();
    double t_total = t_end - t_start;

    char path_bin[512], path_pgm[512];
    snprintf(path_bin, sizeof(path_bin), "%s_seq.bin", out_prefix);
    snprintf(path_pgm, sizeof(path_pgm), "%s_seq_s0.pgm", out_prefix);

    write_raw_float(path_bin, recon_vol, (size_t)S * img_elems);
    save_pgm(path_pgm, recon_vol, N, N, 0, 0.0f, 1.0f);

    printf("[fbp_seq] %dx%d | angles=%d | slices=%d | filter=%.4fs | backproj=%.4fs | total=%.4fs\n",
           N, N, A, S, t_filter_total, t_bp_total, t_total);

    if (ref_path) {
        float *ref_vol = (float *)malloc((size_t)S * img_elems * sizeof(float));
        if (ref_vol && read_raw_float(ref_path, ref_vol, (size_t)S * img_elems) == 0) {
            double rmse = 0.0, max_err = 0.0;
            compute_error_metrics(ref_vol, recon_vol, (size_t)S * img_elems, &rmse, &max_err);
            printf("  Comparacao vs Phantom original: RMSE=%.5f | MaxErr=%.5f\n", rmse, max_err);
        }
        free(ref_vol);
    }

    free(sino_vol);
    free(sino_filt);
    free(recon_vol);
    free(kernel);
    free(cos_tab);
    free(sin_tab);
    return 0;
}
