#!/usr/bin/env bash
set -euo pipefail

mkdir -p data output

echo "=== Compilando versao CPU (gerador + FBP sequencial) ==="
make cpu

# Configuracao padrao rapida para teste inicial (pode aumentar para 512/1024 nos benchmarks)
IMG_SIZE=${1:-256}
NUM_ANGLES=${2:-360}
NUM_SLICES=${3:-2}

PREFIX="data/shepp_${IMG_SIZE}_a${NUM_ANGLES}_s${NUM_SLICES}"
OUT_PREFIX="output/recon_${IMG_SIZE}_a${NUM_ANGLES}_s${NUM_SLICES}"

echo "=== Gerando sinograma sintetico (Modified Shepp-Logan) ==="
./bin/gen_sinogram "$IMG_SIZE" "$NUM_ANGLES" "$NUM_SLICES" "$PREFIX"

echo "=== Executando FBP sequencial ==="
./bin/fbp_seq "${PREFIX}.sino" "$OUT_PREFIX" "${PREFIX}_phantom.bin"

echo "=== Concluido! Imagens .pgm geradas em data/ e output/ ==="
