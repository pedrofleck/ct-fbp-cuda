/*
 * gen_sinogram.c
 * Gera um volume de imagens do Modified Shepp-Logan Phantom e calcula
 * seus sinogramas via Transformada de Radon direta (feixe paralelo).
 *
 * Uso:
 *   ./bin/gen_sinogram <img_size> <num_angles> <num_slices> <out_prefix>
 *
 * Exemplo:
 *   ./bin/gen_sinogram 512 360 4 data/shepp_512
 */

#include "fbp_common.h"

typedef struct {
    float A;   /* Intensidade / atenuacao */
    float a;   /* Semi-eixo horizontal */
    float b;   /* Semi-eixo vertical */
    float x0;  /* Centro x em [-1, 1] */
    float y0;  /* Centro y em [-1, 1] */
    float phi; /* Angulo de rotacao em graus */
} Ellipse;

/* Modified Shepp-Logan Phantom (Toft 1996) - alto contraste visual */
static const Ellipse BASE_ELLIPSES[10] = {
    { 1.00f, 0.6900f, 0.9200f,  0.00f,  0.0000f,   0.0f},
    {-0.80f, 0.6624f, 0.8740f,  0.00f, -0.0184f,   0.0f},
    {-0.20f, 0.1100f, 0.3100f,  0.22f,  0.0000f, -18.0f},
    {-0.20f, 0.1600f, 0.4100f, -0.22f,  0.0000f,  18.0f},
    { 0.10f, 0.2100f, 0.2500f,  0.00f,  0.3500f,   0.0f},
    { 0.10f, 0.0460f, 0.0460f,  0.00f,  0.1000f,   0.0f},
    { 0.10f, 0.0460f, 0.0460f,  0.00f, -0.1000f,   0.0f},
    { 0.10f, 0.0460f, 0.0230f, -0.08f, -0.6050f,   0.0f},
    { 0.10f, 0.0230f, 0.0230f,  0.00f, -0.6060f,   0.0f},
    { 0.10f, 0.0230f, 0.0460f,  0.06f, -0.6050f,   0.0f}
};

static void generate_phantom_slice(float *img, int N, int slice_idx, int num_slices) {
    /* Variacao suave ao longo do eixo z para simular fatias diferentes de um exame 3D */
    float z = (num_slices > 1) ? ((float)slice_idx / (float)(num_slices - 1) - 0.5f) : 0.0f;
    float cos_p[10], sin_p[10];
    Ellipse ell[10];

    for (int e = 0; e < 10; ++e) {
        ell[e] = BASE_ELLIPSES[e];
        if (slice_idx > 0 && e >= 2) {
            /* Leve modulacao nas estruturas internas entre fatias */
            float scale = 1.0f - 0.18f * fabsf(z);
            ell[e].a *= scale;
            ell[e].b *= scale;
            ell[e].y0 += 0.04f * z;
        }
        float rad = ell[e].phi * (float)M_PI / 180.0f;
        cos_p[e] = cosf(rad);
        sin_p[e] = sinf(rad);
    }

    for (int y = 0; y < N; ++y) {
        /* y_norm em [+1, -1] (topo para base) */
        float yn = 1.0f - 2.0f * ((float)y + 0.5f) / (float)N;
        for (int x = 0; x < N; ++x) {
            float xn = -1.0f + 2.0f * ((float)x + 0.5f) / (float)N;
            float val = 0.0f;
            for (int e = 0; e < 10; ++e) {
                float dx = xn - ell[e].x0;
                float dy = yn - ell[e].y0;
                float xr = dx * cos_p[e] + dy * sin_p[e];
                float yr = -dx * sin_p[e] + dy * cos_p[e];
                float u = xr / ell[e].a;
                float v = yr / ell[e].b;
                if (u * u + v * v <= 1.0f) {
                    val += ell[e].A;
                }
            }
            img[y * N + x] = (val < 0.0f) ? 0.0f : val;
        }
    }
}

static inline float sample_bilinear(const float *img, int N, float x, float y) {
    if (x < 0.0f || y < 0.0f || x >= (float)(N - 1) || y >= (float)(N - 1)) {
        return 0.0f;
    }
    int x0 = (int)x;
    int y0 = (int)y;
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    float v00 = img[y0 * N + x0];
    float v10 = img[y0 * N + (x0 + 1)];
    float v01 = img[(y0 + 1) * N + x0];
    float v11 = img[(y0 + 1) * N + (x0 + 1)];

    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v10) +
           fy * ((1.0f - fx) * v01 + fx * v11);
}

static void radon_transform(const float *img, int N, float *sino,
                            int num_angles, int num_detectors) {
    float center = 0.5f * (float)(N - 1);
    float det_center = 0.5f * (float)(num_detectors - 1);
    int half_ray = num_detectors / 2;
    float ds = 0.5f; /* Passo sub-pixel para maior precisao na integral */
    int num_steps = (int)(2.0f * (float)half_ray / ds);

    for (int a = 0; a < num_angles; ++a) {
        float theta = (float)a * (float)M_PI / (float)num_angles;
        float cos_t = cosf(theta);
        float sin_t = sinf(theta);

        for (int d = 0; d < num_detectors; ++d) {
            float t = (float)d - det_center;
            float base_x = center + t * cos_t;
            float base_y = center + t * sin_t;
            float sum = 0.0f;

            for (int k = 0; k <= num_steps; ++k) {
                float s = -(float)half_ray + (float)k * ds;
                float rx = base_x - s * sin_t;
                float ry = base_y + s * cos_t;
                sum += sample_bilinear(img, N, rx, ry);
            }
            sino[a * num_detectors + d] = sum * ds;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Uso: %s <img_size> <num_angles> <num_slices> <out_prefix>\n", argv[0]);
        return 1;
    }

    int img_size = atoi(argv[1]);
    int num_angles = atoi(argv[2]);
    int num_slices = atoi(argv[3]);
    const char *prefix = argv[4];

    if (img_size <= 0 || num_angles <= 0 || num_slices <= 0) {
        fprintf(stderr, "Parametros invalidos.\n");
        return 1;
    }

    /* Garante cobertura completa da diagonal da imagem sem corte nos cantos */
    int num_detectors = ((int)ceil(sqrt(2.0) * (double)img_size) | 1) + 2;

    size_t img_elems = (size_t)img_size * img_size;
    size_t sino_slice_elems = (size_t)num_angles * num_detectors;

    float *phantom_vol = (float *)malloc((size_t)num_slices * img_elems * sizeof(float));
    float *sino_vol = (float *)malloc((size_t)num_slices * sino_slice_elems * sizeof(float));
    if (!phantom_vol || !sino_vol) {
        fprintf(stderr, "Erro de alocacao de memoria.\n");
        free(phantom_vol);
        free(sino_vol);
        return 1;
    }

    double t0 = get_time_sec();
    for (int s = 0; s < num_slices; ++s) {
        float *img = phantom_vol + (size_t)s * img_elems;
        float *sino = sino_vol + (size_t)s * sino_slice_elems;
        generate_phantom_slice(img, img_size, s, num_slices);
        radon_transform(img, img_size, sino, num_angles, num_detectors);
    }
    double t1 = get_time_sec();

    SinogramHeader hdr;
    hdr.magic = SINO_MAGIC;
    hdr.img_size = (uint32_t)img_size;
    hdr.num_angles = (uint32_t)num_angles;
    hdr.num_detectors = (uint32_t)num_detectors;
    hdr.num_slices = (uint32_t)num_slices;

    char path_sino[512], path_ref[512], path_pgm_ph[512], path_pgm_sino[512];
    snprintf(path_sino, sizeof(path_sino), "%s.sino", prefix);
    snprintf(path_ref, sizeof(path_ref), "%s_phantom.bin", prefix);
    snprintf(path_pgm_ph, sizeof(path_pgm_ph), "%s_phantom_s0.pgm", prefix);
    snprintf(path_pgm_sino, sizeof(path_pgm_sino), "%s_sinogram_s0.pgm", prefix);

    if (write_sinogram_file(path_sino, &hdr, sino_vol) != 0 ||
        write_raw_float(path_ref, phantom_vol, (size_t)num_slices * img_elems) != 0) {
        fprintf(stderr, "Erro ao salvar arquivos de saida.\n");
        free(phantom_vol);
        free(sino_vol);
        return 1;
    }

    /* Salva slice 0 em PGM para inspecao visual */
    save_pgm(path_pgm_ph, phantom_vol, img_size, img_size, 0, 0.0f, 1.0f);
    save_pgm(path_pgm_sino, sino_vol, num_detectors, num_angles, 1, 0.0f, 1.0f);

    printf("[gen_sinogram] %dx%d | angles=%d | detectors=%d | slices=%d | tempo=%.3fs\n",
           img_size, img_size, num_angles, num_detectors, num_slices, t1 - t0);
    printf("  Sinograma: %s\n", path_sino);
    printf("  Phantom ref: %s (%s)\n", path_ref, path_pgm_ph);
    printf("  Preview sinograma: %s\n", path_pgm_sino);

    free(phantom_vol);
    free(sino_vol);
    return 0;
}
