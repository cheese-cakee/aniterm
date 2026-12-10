UNAME_S := $(shell uname -s)
SHLIB_EXT := $(if $(filter Darwin,$(UNAME_S)),.dylib,.so)
CC ?= $(if $(filter Darwin,$(UNAME_S)),clang,gcc)
CFLAGS ?= -O3 -Wall -Wextra -fPIC
AUDIO_LDFLAGS := $(if $(filter Darwin,$(UNAME_S)),-framework CoreAudio -framework AudioToolbox -framework CoreFoundation -lm -pthread,-ldl -lm -pthread)

NVCC ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
HAS_NVCC := $(shell test -x "$(NVCC)" && echo 1 || echo 0)
DETECTED_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' | grep -E '^[0-9]+$$')
CUDA_ARCH ?= $(if $(DETECTED_ARCH),sm_$(DETECTED_ARCH),sm_89)

ifeq ($(CUDA_FATBIN),1)
NVCC_ARCH_FLAGS := -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
else
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif

.PHONY: all cpu audio cuda clean

cpu: aniterm/_ansi$(SHLIB_EXT) aniterm/_player$(SHLIB_EXT) aniterm/_audio$(SHLIB_EXT)

audio: aniterm/_audio$(SHLIB_EXT)

cuda: aniterm/_glyph_kernels.so aniterm/_features_tc.so

ifeq ($(HAS_NVCC),1)
all: cpu cuda
else
all: cpu
	@echo "[aniterm] nvcc not found at '$(NVCC)' — built CPU extensions only (GPU kernels skipped)."
endif

aniterm/_ansi$(SHLIB_EXT): csrc/ansi.c
	$(CC) $(CFLAGS) -shared -o $@ $<

aniterm/_player$(SHLIB_EXT): csrc/player.c
	$(CC) $(CFLAGS) -pthread -shared -o $@ $<

aniterm/_audio$(SHLIB_EXT): csrc/audio.c csrc/third_party/miniaudio.h
	$(CC) -O3 -fPIC -shared -o $@ $< $(AUDIO_LDFLAGS)

aniterm/_glyph_kernels.so: csrc/glyph_kernels.cu
	$(NVCC) -O3 $(NVCC_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<

aniterm/_features_tc.so: csrc/features_tc.cu
	$(NVCC) -O3 $(NVCC_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<

clean:
	rm -f aniterm/_ansi.so aniterm/_ansi.dylib aniterm/_player.so aniterm/_player.dylib aniterm/_audio.so aniterm/_audio.dylib aniterm/_glyph_kernels.so aniterm/_features_tc.so
