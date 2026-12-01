CC      := gcc
NVCC    := nvcc

CFLAGS  := -O3 -Wall -Wextra -std=c11 -Iinclude
LDFLAGS := -lm

# Detecta automaticamente a compute capability da GPU local via nvidia-smi.
# Se compilado em no de login sem GPU, usa multi-arquitetura + PTX fallback.
# Tambem aceita override manual: make GENCODE="-arch=sm_86"
DETECTED_SM := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ')
ifneq ($(DETECTED_SM),)
	GENCODE ?= -gencode arch=compute_$(DETECTED_SM),code=sm_$(DETECTED_SM) \
	           -gencode arch=compute_$(DETECTED_SM),code=compute_$(DETECTED_SM)
else
	GENCODE ?= -gencode arch=compute_75,code=sm_75 \
	           -gencode arch=compute_80,code=sm_80 \
	           -gencode arch=compute_86,code=sm_86 \
	           -gencode arch=compute_89,code=sm_89 \
	           -gencode arch=compute_75,code=compute_75
endif

NVCCFLAGS := -O3 -Iinclude $(GENCODE)

BIN_DIR := bin

CPU_TARGETS  := $(BIN_DIR)/gen_sinogram $(BIN_DIR)/fbp_seq
CUDA_TARGETS := $(BIN_DIR)/fbp_cuda_v1 $(BIN_DIR)/fbp_cuda_v2 $(BIN_DIR)/fbp_cuda_v3

.PHONY: all cpu cuda clean

all: cpu cuda

cpu: $(CPU_TARGETS)

cuda: $(CUDA_TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/gen_sinogram: src/gen_sinogram.c include/fbp_common.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/fbp_seq: src/fbp_seq.c include/fbp_common.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/fbp_cuda_%: src/fbp_cuda_%.cu include/fbp_common.h | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BIN_DIR) data/*.bin data/*.sino data/*.pgm output/*.bin output/*.pgm *.nsys-rep *.sqlite
