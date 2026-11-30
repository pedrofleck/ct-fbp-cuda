#ifndef FBP_COMMON_H
#define FBP_COMMON_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SINO_MAGIC 0x53494E4F /* "SINO" */

typedef struct {
    uint32_t magic;
    uint32_t img_size;      /* N (imagem N x N) */
    uint32_t num_angles;    /* N_theta em [0, pi) */
    uint32_t num_detectors; /* N_d */
    uint32_t num_slices;    /* Numero de fatias no volume */
} SinogramHeader;

/* Timer monotonic em segundos */
static inline double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Salva matriz float [rows x cols] como imagem PGM (8-bit) normalizada */
static inline int save_pgm(const char *path, const float *data, int width, int height,
                           int auto_scale, float min_val, float max_val) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir %s para escrita.\n", path);
        return -1;
    }

    int total = width * height;
    if (auto_scale) {
        min_val = data[0];
        max_val = data[0];
        for (int i = 1; i < total; ++i) {
            if (data[i] < min_val) min_val = data[i];
            if (data[i] > max_val) max_val = data[i];
        }
    }

    float range = max_val - min_val;
    if (range < 1e-12f) range = 1.0f;

    fprintf(fp, "P5\n%d %d\n255\n", width, height);
    unsigned char *buf = (unsigned char *)malloc((size_t)total);
    if (!buf) {
        fclose(fp);
        return -1;
    }

    for (int i = 0; i < total; ++i) {
        float norm = (data[i] - min_val) / range;
        if (norm < 0.0f) norm = 0.0f;
        if (norm > 1.0f) norm = 1.0f;
        buf[i] = (unsigned char)(norm * 255.0f + 0.5f);
    }

    fwrite(buf, 1, (size_t)total, fp);
    free(buf);
    fclose(fp);
    return 0;
}

/* Salva volume de sinogramas em formato binario (.sino) */
static inline int write_sinogram_file(const char *path, const SinogramHeader *hdr,
                                      const float *sinograms) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir %s para escrita.\n", path);
        return -1;
    }
    if (fwrite(hdr, sizeof(SinogramHeader), 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    size_t count = (size_t)hdr->num_slices * hdr->num_angles * hdr->num_detectors;
    if (fwrite(sinograms, sizeof(float), count, fp) != count) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

/* Carrega volume de sinogramas (.sino) */
static inline int read_sinogram_file(const char *path, SinogramHeader *hdr,
                                     float **sinograms_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir %s para leitura.\n", path);
        return -1;
    }
    if (fread(hdr, sizeof(SinogramHeader), 1, fp) != 1 || hdr->magic != SINO_MAGIC) {
        fprintf(stderr, "Cabecalho invalido em %s.\n", path);
        fclose(fp);
        return -1;
    }
    size_t count = (size_t)hdr->num_slices * hdr->num_angles * hdr->num_detectors;
    float *data = (float *)malloc(count * sizeof(float));
    if (!data) {
        fclose(fp);
        return -1;
    }
    if (fread(data, sizeof(float), count, fp) != count) {
        free(data);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *sinograms_out = data;
    return 0;
}

/* Salva volume reconstruido bruto (.bin) para validacao exata CPU vs GPU */
static inline int write_raw_float(const char *path, const float *data, size_t count) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t written = fwrite(data, sizeof(float), count, fp);
    fclose(fp);
    return (written == count) ? 0 : -1;
}

static inline int read_raw_float(const char *path, float *data, size_t count) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t rd = fread(data, sizeof(float), count, fp);
    fclose(fp);
    return (rd == count) ? 0 : -1;
}

/* Calcula RMSE e erro maximo absoluto entre dois arrays */
static inline void compute_error_metrics(const float *ref, const float *test, size_t n,
                                         double *rmse_out, double *max_err_out) {
    double sum_sq = 0.0;
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double diff = fabs((double)ref[i] - (double)test[i]);
        sum_sq += diff * diff;
        if (diff > max_err) max_err = diff;
    }
    *rmse_out = sqrt(sum_sq / (double)n);
    *max_err_out = max_err;
}

#endif /* FBP_COMMON_H */
