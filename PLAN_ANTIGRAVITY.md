# Roteiro de Implementação CUDA (Guia para o Antigravity)

Este arquivo concentra todas as decisões técnicas já definidas para implementar as versões CUDA sem gastar iterando do zero.

## 1. Contrato de Entrada, Saída e Validação

- Todas as versões CUDA devem ler o mesmo arquivo `.sino` via `read_sinogram_file()` (`include/fbp_common.h`).
- Saída: salvar `<out_prefix>_<versao>.bin` (volume reconstruído completo) e `<out_prefix>_<versao>_s0.pgm` (slice 0).
- **Validação obrigatória**: comparar o `.bin` da GPU diretamente contra o `<out_prefix>_seq.bin` usando `compute_error_metrics()`. Critério de aceitação: `RMSE < 1e-4` e `MaxErr < 1e-3` (diferenças apenas de arredondamento FMA/float32).
- **Medição de tempo**: reportar separadamente tempo de transferência/alocação (ou total end-to-end) e tempo de kernel (usando `cudaEventRecord` + `get_time_sec()`).

## 2. Versões Incrementais a Implementar

### `src/fbp_cuda_v1.cu` — Baseline CUDA Explícito
- Alocação explícita com `cudaMalloc` e transferências síncronas `cudaMemcpy` (H2D e D2H).
- **Kernel 1 (Filtro Ram-Lak)**: Grid 2D `(num_detectors, num_angles)` com bloco `16x16` (ou `32x8`).
- **Kernel 2 (Backprojection)**: Grid 2D `(img_size, img_size)` com bloco `16x16`.
- Processa fatia por fatia em um loop no host.
- Verificar erros com macro `CUDA_CHECK(call)` e `cudaGetLastError()`.

### `src/fbp_cuda_v2.cu` — Unified Memory + Grid-Stride + SMs + Prefetch
- Alocação com `cudaMallocManaged`.
- Consultar `cudaDevAttrMultiProcessorCount` em tempo de execução e dimensionar o grid como múltiplo do número de SMs (`numberOfSMs * 32` blocos) usando **Grid-Stride Loops** nos dois kernels (desacoplando o grid do tamanho da entrada).
- Usar `cudaMemPrefetchAsync` (para `deviceId` antes dos kernels e para `cudaCpuDeviceId` após a reconstrução) e comparar no `nsys` a redução de *Unified Memory Page Faults*.

### `src/fbp_cuda_v3.cu` — CUDA Streams Concorrentes (Pipeline Multi-Slice)
- Alocar buffers do host em **Pinned Memory** (`cudaMallocHost`) para permitir cópias verdadeiramente assíncronas.
- Criar `NUM_STREAMS` (ex: 4) streams com `cudaStreamCreate`.
- Distribuir as fatias em round-robin (`stream = streams[s % NUM_STREAMS]`):
  1. `cudaMemcpyAsync` H2D da fatia `s`
  2. `filter_kernel<<<..., 0, stream>>>`
  3. `backproj_kernel<<<..., 0, stream>>>`
  4. `cudaMemcpyAsync` D2H da fatia `s`
- Objetivo no `nsys`: visualizar sobreposição (overlap) entre transferências PCIe e execução de kernels.

### `src/fbp_cuda_v4.cu` — Otimizações de Hierarquia de Memória
- Mover `cos_tab` e `sin_tab` (até ~4096 ângulos) para **`__constant__` memory** (`cudaMemcpyToSymbol`).
- No **Kernel 1 (Filtro Ram-Lak)**: carregar a linha inteira do sinograma (por ângulo) em **`__shared__` memory** para evitar reler da memória global $N_d$ vezes por thread.
- Manter o pipeline de Streams da `v3` combinado com as otimizações de memória.

## 3. Matriz de Benchmarks Sugerida

- **Teste rápido (validação)**: `256x256`, `360` ângulos, `4` slices.
- **Benchmark médio**: `512x512`, `720` ângulos, `16` slices.
- **Benchmark pesado (RTX 3080 vs. Colab)**: `1024x1024`, `720` ângulos, `16` slices.

## 4. Profiling com Nsight Systems (`nsys`)

```bash
nsys profile --stats=true -o profile_v1 ./bin/fbp_cuda_v1 data/shepp_512_a720_s16.sino output/v1
nsys profile --stats=true -o profile_v2 ./bin/fbp_cuda_v2 data/shepp_512_a720_s16.sino output/v2
nsys profile --stats=true -o profile_v3 ./bin/fbp_cuda_v3 data/shepp_512_a720_s16.sino output/v3
```

## 5. Checklist de Entrega (`.zip` da Disciplina)

- [ ] Códigos sequencial (`fbp_seq.c`) e paralelos (`fbp_cuda_v1..v4.cu`).
- [ ] `Makefile` compilando tudo (`make all`) na RTX 3080 e no Google Colab.
- [ ] Script `scripts/run_benchmarks.sh` gerando entradas, rodando todas as versões, validando RMSE contra o sequencial e salvando CSV de tempos/speedups.
- [ ] `README.md` completo com instruções, tabela de speedup (local + Colab) e análise dos gargalos vistos no `nsys`.
