#!/usr/bin/env bash
set -euo pipefail

# Uso:
#   ./scripts/run_benchmarks.sh             # Compila, gera entradas e executa CPU + v1..v3
#   ./scripts/run_benchmarks.sh --profile   # Tambem executa nsys profile em v1, v2 e v3

DO_PROFILE=0
if [[ "${1:-}" == "--profile" ]]; then
    DO_PROFILE=1
fi

mkdir -p data output

echo "=== 1. Compilando versoes CPU e CUDA ==="
make all

run_case() {
    local N=$1
    local A=$2
    local S=$3
    local PREFIX="data/shepp_${N}_a${A}_s${S}"
    local OUT="output/r${N}_a${A}_s${S}"

    echo ""
    echo "================================================================"
    echo " Caso: ${N}x${N} | ${A} angulos | ${S} fatias"
    echo "================================================================"

    if [[ ! -f "${PREFIX}.sino" ]]; then
        ./bin/gen_sinogram "$N" "$A" "$S" "$PREFIX"
    else
        echo "[gen_sinogram] Reutilizando ${PREFIX}.sino existente."
    fi

    ./bin/fbp_seq "${PREFIX}.sino" "$OUT" "${PREFIX}_phantom.bin"
    ./bin/fbp_cuda_v1 "${PREFIX}.sino" "$OUT" "${OUT}_seq.bin"
    ./bin/fbp_cuda_v2 "${PREFIX}.sino" "$OUT" "${OUT}_seq.bin" --no-prefetch
    ./bin/fbp_cuda_v2 "${PREFIX}.sino" "$OUT" "${OUT}_seq.bin"
    ./bin/fbp_cuda_v3 "${PREFIX}.sino" "$OUT" "${OUT}_seq.bin" 1
    ./bin/fbp_cuda_v3 "${PREFIX}.sino" "$OUT" "${OUT}_seq.bin" 4
}

# Caso 1: teste rapido de validacao
run_case 256 360 2

# Caso 2: benchmark principal
run_case 512 720 8

if [[ "$DO_PROFILE" -eq 1 ]]; then
    echo ""
    echo "=== Executando profiling com Nsight Systems (nsys) no caso 512x512 ==="
    SINO="data/shepp_512_a720_s8.sino"
    OUT="output/r512_a720_s8"
    nsys profile --stats=true -o profile_v1 --force-overwrite=true ./bin/fbp_cuda_v1 "$SINO" "$OUT"
    nsys profile --stats=true -o profile_v2_nopref --force-overwrite=true ./bin/fbp_cuda_v2 "$SINO" "$OUT" --no-prefetch
    nsys profile --stats=true -o profile_v2_pref --force-overwrite=true ./bin/fbp_cuda_v2 "$SINO" "$OUT"
    nsys profile --stats=true -o profile_v3_s4 --force-overwrite=true ./bin/fbp_cuda_v3 "$SINO" "$OUT" - 4
fi

echo ""
echo "=== Concluido! Imagens .pgm geradas em data/ e output/ ==="
