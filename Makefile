UNAME_S := $(shell uname -s)
ifneq ($(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)),)
IS_WINDOWS := 1
endif
ifeq ($(UNAME_S),Darwin)
SHLIB_EXT := .dylib
CC ?= clang
MACOS_ARCH_FLAGS := $(if $(filter 1,$(MACOS_UNIVERSAL)),-arch arm64 -arch x86_64,)
CPU_LDFLAGS := -Wl,-dead_strip
AUDIO_LDFLAGS := -framework CoreAudio -framework AudioToolbox -framework CoreFoundation -lm -pthread
else ifdef IS_WINDOWS
SHLIB_EXT := .dll
CC ?= gcc
CPU_LDFLAGS := -Wl,--gc-sections -Wl,-s
AUDIO_LDFLAGS := -lole32 -lm
else
SHLIB_EXT := .so
CC ?= gcc
CPU_LDFLAGS := -Wl,--gc-sections -Wl,-s
AUDIO_LDFLAGS := -ldl -lm -pthread
endif
CFLAGS ?= -O3 -Wall -Wextra -fPIC
VIS_CFLAGS := -fvisibility=hidden -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables

CORE_SRCS := csrc/ansi.c csrc/infer_cpu.c
ifndef IS_WINDOWS
CORE_SRCS += csrc/player.c
endif

NVCC ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
HAS_NVCC := $(shell test -x "$(NVCC)" && echo 1 || echo 0)
DETECTED_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' | grep -E '^[0-9]+$$')
CUDA_ARCH ?= $(if $(DETECTED_ARCH),sm_$(DETECTED_ARCH),sm_89)

ifeq ($(CUDA_FATBIN),1)
NVCC_ARCH_FLAGS := -gencode arch=compute_61,code=sm_61 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
NVCC_LEGACY_ARCH_FLAGS := -gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
else
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
NVCC_LEGACY_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif

.PHONY: all cpu audio cuda cuda-legacy legacy clean

cpu: aniterm/_core$(SHLIB_EXT) aniterm/_audio$(SHLIB_EXT)

audio: aniterm/_audio$(SHLIB_EXT)

cuda: aniterm/_infer_cuda.so

cuda-legacy: aniterm/_glyph_kernels.so aniterm/_features_tc.so

legacy: aniterm/_ansi$(SHLIB_EXT) aniterm/_player$(SHLIB_EXT)

ifeq ($(HAS_NVCC),1)
all: cpu cuda
else
all: cpu
	@echo "[aniterm] nvcc not found at '$(NVCC)' — built CPU extensions only (GPU kernels skipped)."
endif

aniterm/_core$(SHLIB_EXT): $(CORE_SRCS) csrc/aniterm_infer.h csrc/safetensors_v3.h
ifeq ($(UNAME_S),Darwin)
	$(CC) $(MACOS_ARCH_FLAGS) $(CFLAGS) $(VIS_CFLAGS) -Wno-deprecated-declarations -shared -o $@ $(CORE_SRCS) -framework Accelerate -lm -pthread $(CPU_LDFLAGS)
	strip -S -x $@ && codesign --force --sign - $@
else
	$(CC) $(CFLAGS) $(VIS_CFLAGS) -shared -o $@ $(CORE_SRCS) -lm -pthread $(CPU_LDFLAGS)
endif

aniterm/_audio$(SHLIB_EXT): csrc/audio.c csrc/third_party/miniaudio.h
	$(CC) $(MACOS_ARCH_FLAGS) -Os -fPIC $(VIS_CFLAGS) -Wno-unused-function -shared -o $@ $< $(AUDIO_LDFLAGS) $(CPU_LDFLAGS)
ifeq ($(UNAME_S),Darwin)
	strip -S -x $@ && codesign --force --sign - $@
endif

aniterm/_infer_cuda.so: csrc/infer_cuda.cu csrc/infer_cuda_kernels.cuh csrc/aniterm_infer.h csrc/safetensors_v3.h
	$(NVCC) -O3 --cudart static --cudadevrt none -Xfatbin -compress-all $(NVCC_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall,-fvisibility=hidden,-ffunction-sections,-fdata-sections -Xlinker --as-needed -o $@ $<
	-strip --strip-unneeded $@ 2>/dev/null || true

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

aniterm/_glyph_kernels.so: csrc/glyph_kernels.cu
	$(NVCC) -O3 $(NVCC_LEGACY_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<
	-strip --strip-unneeded $@ 2>/dev/null || true

aniterm/_features_tc.so: csrc/features_tc.cu
	$(NVCC) -O3 $(NVCC_LEGACY_ARCH_FLAGS) -shared -Xcompiler -fPIC,-Wall -o $@ $<
	-strip --strip-unneeded $@ 2>/dev/null || true

clean:
	rm -f aniterm/_core.so aniterm/_core.dylib aniterm/_core.dll aniterm/_infer_cuda.so aniterm/_infer_cuda.dll aniterm/_ansi.so aniterm/_ansi.dylib aniterm/_ansi.dll aniterm/_player.so aniterm/_player.dylib aniterm/_audio.so aniterm/_audio.dylib aniterm/_audio.dll aniterm/_glyph_kernels.so aniterm/_features_tc.so
