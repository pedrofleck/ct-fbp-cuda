# Reconstrução de Tomografia Computadorizada (FBP) em CUDA

Trabalho de **INF01008 – Programação Paralela (UFRGS)** focado na paralelização e otimização progressiva do algoritmo **Filtered Backprojection (FBP)** para reconstrução de imagens de Tomografia Computadorizada (CT) a partir de sinogramas sintéticos do *Modified Shepp-Logan Phantom*.

## Estrutura do Projeto

- `include/fbp_common.h`: cabeçalho compartilhado (formato binário `.sino`, escrita de imagens `.pgm`, temporização e cálculo de erro RMSE/MaxErr).
- `src/gen_sinogram.c`: gera um volume de fatias do *Modified Shepp-Logan Phantom* e calcula os sinogramas via Transformada de Radon direta.
- `src/fbp_seq.c`: implementação sequencial (baseline CPU com `-O3`) do filtro Ram-Lak 1D e da retroprojeção com interpolação linear.
- `scripts/run_seq.sh`: script de compilação, geração de entrada e execução sequencial.
- `Makefile`: compilação CPU e pré-configuração CUDA multi-arquitetura (`sm_75`, `sm_80`, `sm_86`, `sm_89` + fallback PTX) para portabilidade entre RTX 3080 e Google Colab.
- `PLAN_ANTIGRAVITY.md`: roteiro técnico das próximas versões CUDA e benchmarks.

## Como Compilar e Rodar (Etapa 1 — Sequencial)

```bash
chmod +x scripts/run_seq.sh
./scripts/run_seq.sh 256 360 2
```

Os parâmetros opcionais são `<img_size> <num_angles> <num_slices>`. As imagens `.pgm` de verificação são gravadas em `data/` (phantom original e sinograma) e `output/` (reconstrução).

## Benchmarks (A Preencher)

| Versão | Descrição | 512x512 (16 slices) | 1024x1024 (16 slices) | Speedup vs. Seq |
| :--- | :--- | :---: | :---: | :---: |
| `fbp_seq` | Baseline CPU (`gcc -O3`) | — | — | 1.0x |
| `fbp_cuda_v1` | CUDA básico (`cudaMalloc` + Grid 2D) | — | — | — |
| `fbp_cuda_v2` | Unified Memory + Grid-Stride + SMs + Prefetch | — | — | — |
| `fbp_cuda_v3` | CUDA Streams concorrentes por fatia + Pinned Memory | — | — | — |
| `fbp_cuda_v4` | Constant Memory (`cos/sin`) + Shared Memory no filtro 1D | — | — | — |
