# Reconstrução de Tomografia Computadorizada (FBP) em CUDA

 **INF01008 – Programação Paralela (UFRGS)** 
 **Pedro Henrique Freitas Fleck - 00233700**
 Implementação e análise da paralelização progressiva em **CUDA++** do algoritmo clássico de **Retroprojeção Filtrada (*Filtered Backprojection — FBP*)** para reconstrução de imagens de Tomografia Computadorizada (CT).

## 1. Algoritmo e Geração de Entradas

O projeto é 100% autocontido (sem dependências de bibliotecas externas ou datasets DICOM) e utiliza o **Modified Shepp-Logan Phantom** (10 elipses que modelam um corte axial da cabeça humana com variação suave entre fatias para simular um volume 3D):

1. **Geração do Sinograma (`src/gen_sinogram.c`)**: gera o volume de phantoms e aplica a Transformada de Radon direta (feixe paralelo), salvando o sinograma em formato binário `.sino` e prévias `.pgm`.
2. **Filtro Ram-Lak 1D**: convolução espacial ao longo dos detectores de cada ângulo com o kernel rampa analítico ($h[0] = 1/4$, $h[n] = -1/(\pi^2 n^2)$ para $n$ ímpar, $0$ para $n$ par) para eliminar o borramento $1/r$.
3. **Retroprojeção (*Backprojection*)**: para cada pixel $(x, y)$ da imagem reconstruída, projeta-se a coordenada no detector $t = x\cos\theta + y\sin\theta$ para todos os ângulos $\theta \in [0, \pi)$, aplicando interpolação linear e normalização por $\pi / N_\theta$.

## 2. Estrutura do Projeto

```text
ct-fbp-cuda/
├── include/
│   └── fbp_common.h           # Formato binario .sino, escrita PGM, timer POSIX e metricas RMSE/MaxErr
├── src/
│   ├── gen_sinogram.c         # Gerador do Modified Shepp-Logan Phantom e sinogramas (Radon)
│   ├── fbp_seq.c              # Versao sequencial (baseline CPU com gcc -O3)
│   ├── fbp_cuda_v1.cu         # CUDA v1: cudaMalloc/cudaMemcpy explicito + Grid 2D
│   ├── fbp_cuda_v2.cu         # CUDA v2: Unified Memory + Grid-Stride + SMs + cudaMemPrefetchAsync
│   └── fbp_cuda_v3.cu         # CUDA v3: Concurrent CUDA Streams + Pinned Memory (pipeline multi-fatia)
├── scripts/
│   ├── run_seq.sh             # Execucao rapida apenas da versao sequencial
│   └── run_benchmarks.sh      # Compila, gera entradas, executa todas as versoes e valida RMSE
├── Makefile                   # Build CPU + CUDA multi-arquitetura (sm_75, sm_80, sm_86, sm_89 + PTX)
└── README.md                  # Este arquivo
```

## 3. Versões Implementadas

- **`fbp_seq` (CPU)**: implementação sequencial em C puro (`gcc -O3`), usada como baseline de desempenho e referência numérica.
- **`fbp_cuda_v1` (CUDA Básico Explícito)**: alocação explícita com `cudaMalloc`, transferências síncronas `cudaMemcpy` fatia por fatia e dois kernels com Grid 2D (blocos `32x8` no filtro para coalescência em detectores e `16x16` na retroprojeção).
- **`fbp_cuda_v2` (Unified Memory + Grid-Stride + SMs + Prefetch)**: alocação via `cudaMallocManaged`, grid dimensionado dinamicamente por `cudaDevAttrMultiProcessorCount * 32` blocos × `256` threads com *Grid-Stride Loops*, e `cudaMemPrefetchAsync` (com `#if CUDART_VERSION >= 13000` para portabilidade entre CUDA 12 e CUDA 13). Inclui a flag `--no-prefetch` para demonstrar o impacto de *page faults*.
- **`fbp_cuda_v3` (CUDA Streams Concorrentes + Pinned Memory)**: usa memória host fixada (`cudaMallocHost`) e `N` streams concorrentes (`cudaStreamCreate` + `cudaMemcpyAsync`) distribuindo as fatias em *round-robin*, sobrepondo transferências PCIe (H2D/D2H) com a execução dos kernels 2D.

## 4. Como Compilar e Executar

### Requisitos
- Linux com `gcc`, `make` e NVIDIA CUDA Toolkit (`nvcc`).
- *(Opcional)* `nsys` (NVIDIA Nsight Systems) para profiling.
- Projeto foi testado no Google Colab com GPU L4.

### Execução completa (compilação + geração de entradas + benchmarks + validação)

```bash
chmod +x scripts/run_benchmarks.sh scripts/run_seq.sh
./scripts/run_benchmarks.sh
```

Para executar também o profiling automático com `nsys`:

```bash
./scripts/run_benchmarks.sh --profile
```

### Compilação manual

```bash
make all        # Compila CPU + todas as versoes CUDA (v1, v2, v3)
make clean      # Remove binarios e arquivos temporarios
```

## 5. Resultados e Análise de Profiling (`nsys`)

Ambiente testado: **Google Colab — NVIDIA L4 (Ada Lovelace, `sm_89`, 58 SMs, 24 GB VRAM), CUDA 13.0**.

### Benchmark principal (`512x512`, 720 ângulos, 727 detectores, 8 fatias)

| Versão | Descrição | Tempo total (`e2e`) | Speedup vs. CPU | RMSE vs. `fbp_seq` |
| :--- | :--- | :---: | :---: | :---: |
| `fbp_seq` | Baseline CPU (`gcc -O3`) | `12.7189 s` | `1.0x` | Referência |
| `fbp_cuda_v1` | Explícito (`cudaMalloc`/`cudaMemcpy`, Grid 2D) | `0.0184 s` | **691x** | `3.59e-07` (PASS) |
| `fbp_cuda_v2` | Unified Memory + Grid-Stride (`--no-prefetch`) | `0.0127 s` | **1.001x** | `3.59e-07` (PASS) |
| `fbp_cuda_v2` | Unified Memory + Grid-Stride + `PrefetchAsync` | `0.0108 s` | **1.178x** | `3.59e-07` (PASS) |
| `fbp_cuda_v3` | Pinned Memory + `1` Stream | `0.0096 s` | **1.325x** | `3.59e-07` (PASS) |
| `fbp_cuda_v3` | Pinned Memory + `4` Streams concorrentes | **`0.0076 s`** | **1.674x** | `3.59e-07` (PASS) |

*(No caso de validação rápida `256x256`, 360 ângulos, 2 fatias: `fbp_seq = 0.3799 s` vs. `fbp_cuda_v1 = 0.0022 s`, speedup de 173x com `RMSE = 2.63e-07`.)*

### Principais achados no Nsight Systems (`nsys`)

1. **Gargalo de cópia síncrona na `v1`**: os kernels somados levaram apenas `7,36 ms` (`4,01 ms` backprojection + `3,34 ms` filtro), mas o tempo total foi `18,4 ms` porque `cudaMemcpy` síncrono em memória paginada bloqueou a CPU por `17,84 ms`.
2. **Impacto real de *Page Faults* na `v2`**: sem `cudaMemPrefetchAsync`, o `nsys` registrou **301 transferências H2D** minúsculas (mediana `12 KB`) e **50 D2H**, inflando o kernel do filtro de `3,37 ms` para `7,95 ms` (+136%). Com prefetch, caiu para **11 transferências H2D** e **4 D2H** em blocos de `~2,1 MB`, reduzindo o tempo total para `10,8 ms`.
3. **Sobreposição real com Streams + Pinned Memory na `v3`**: com 4 streams concorrentes, a soma isolada dos kernels + DMA na GPU foi `10,92 ms` (`4,92 ms` backprojection + `3,90 ms` filtro + `1,44 ms` H2D + `0,66 ms` D2H), mas o tempo de relógio total caiu para **`7,6 ms`** (`cudaMemcpyAsync` custou apenas `0,082 ms` na CPU), comprovando sobreposição efetiva entre transferências PCIe e execução concorrente de kernels — **2,42x** mais rápido que a `v1` e **1.674x** mais rápido que a versão sequencial.
