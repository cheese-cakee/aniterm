NVCC ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
HAS_NVCC := $(shell test -x "$(NVCC)" && echo 1 || echo 0)
DETECTED_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' | grep -E '^[0-9]+$$')
CUDA_ARCH ?= $(if $(DETECTED_ARCH),sm_$(DETECTED_ARCH),sm_89)

.PHONY: all cpu cuda clean

cpu: aniterm/_ansi.so aniterm/_player.so

cuda: aniterm/_glyph_kernels.so aniterm/_features_tc.so

ifeq ($(HAS_NVCC),1)
all: cpu cuda
else
all: cpu
	@echo "[aniterm] nvcc not found at '$(NVCC)' — built CPU extensions only (GPU kernels skipped)."
endif

aniterm/_ansi.so: csrc/ansi.c
	gcc -O3 -march=native -Wall -Wextra -shared -fPIC -o $@ $<

aniterm/_player.so: csrc/player.c
	gcc -O3 -march=native -Wall -Wextra -pthread -shared -fPIC -o $@ $<

aniterm/_glyph_kernels.so: csrc/glyph_kernels.cu
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler -fPIC,-Wall -o $@ $<

aniterm/_features_tc.so: csrc/features_tc.cu
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler -fPIC,-Wall -o $@ $<

clean:
	rm -f aniterm/_ansi.so aniterm/_player.so aniterm/_glyph_kernels.so aniterm/_features_tc.so
