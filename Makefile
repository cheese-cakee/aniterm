UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
SHLIB_EXT := .dylib
CC ?= clang
CPU_LDFLAGS := -Wl,-dead_strip
AUDIO_LDFLAGS := -framework CoreAudio -framework AudioToolbox -framework CoreFoundation -lm -pthread
else
SHLIB_EXT := .so
CC ?= gcc
CPU_LDFLAGS := -Wl,--gc-sections -Wl,-s
AUDIO_LDFLAGS := -ldl -lm -pthread
endif
CFLAGS ?= -O3 -Wall -Wextra -fPIC
VIS_CFLAGS := -fvisibility=hidden -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables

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
	$(CC) $(CFLAGS) $(VIS_CFLAGS) -shared -o $@ $< -lm $(CPU_LDFLAGS)
ifeq ($(UNAME_S),Darwin)
	strip -S -x $@ && codesign --force --sign - $@
endif

aniterm/_player$(SHLIB_EXT): csrc/player.c
	$(CC) $(CFLAGS) $(VIS_CFLAGS) -pthread -shared -o $@ $< $(CPU_LDFLAGS)
ifeq ($(UNAME_S),Darwin)
	strip -S -x $@ && codesign --force --sign - $@
endif

aniterm/_audio$(SHLIB_EXT): csrc/audio.c csrc/third_party/miniaudio.h
	$(CC) -Os -fPIC $(VIS_CFLAGS) -Wno-unused-function -shared -o $@ $< $(AUDIO_LDFLAGS) $(CPU_LDFLAGS)
ifeq ($(UNAME_S),Darwin)
	strip -S -x $@ && codesign --force --sign - $@
endif

aniterm/_glyph_kernels.so: csrc/glyph_kernels.cu
	$(NVCC) -O3 $(NVCC_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<
	-strip --strip-unneeded $@ 2>/dev/null || true

aniterm/_features_tc.so: csrc/features_tc.cu
	$(NVCC) -O3 $(NVCC_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<
	-strip --strip-unneeded $@ 2>/dev/null || true

clean:
	rm -f aniterm/_ansi.so aniterm/_ansi.dylib aniterm/_player.so aniterm/_player.dylib aniterm/_audio.so aniterm/_audio.dylib aniterm/_glyph_kernels.so aniterm/_features_tc.so
