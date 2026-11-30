CC      := gcc
NVCC    := nvcc

CFLAGS  := -O3 -Wall -Wextra -std=c11 -Iinclude
LDFLAGS := -lm

# Portabilidade CUDA: T4 (sm_75), A100 (sm_80), RTX 3080 (sm_86), L4 (sm_89) + PTX fallback
GENCODE := \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_80,code=sm_80 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_89,code=sm_89 \
	-gencode arch=compute_75,code=compute_75

NVCCFLAGS := -O3 -Iinclude $(GENCODE)

BIN_DIR := bin

CPU_TARGETS := $(BIN_DIR)/gen_sinogram $(BIN_DIR)/fbp_seq
# Descomente conforme for criando as versoes CUDA:
# CUDA_TARGETS := $(BIN_DIR)/fbp_cuda_v1 $(BIN_DIR)/fbp_cuda_v2 $(BIN_DIR)/fbp_cuda_v3 $(BIN_DIR)/fbp_cuda_v4

.PHONY: all cpu cuda clean

all: cpu

cpu: $(CPU_TARGETS)

cuda: $(CUDA_TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/gen_sinogram: src/gen_sinogram.c include/fbp_common.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/fbp_seq: src/fbp_seq.c include/fbp_common.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

# Regra generica para futuras versoes CUDA em src/fbp_cuda_*.cu
$(BIN_DIR)/fbp_cuda_%: src/fbp_cuda_%.cu include/fbp_common.h | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BIN_DIR) data/*.bin data/*.sino data/*.pgm output/*.bin output/*.pgm
