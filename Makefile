NVCC ?= /usr/local/cuda/bin/nvcc

all: aniterm/_ansi.so aniterm/_glyph_kernels.so aniterm/_features_tc.so

aniterm/_ansi.so: csrc/ansi.c
	gcc -O2 -Wall -Wextra -shared -fPIC -o $@ $<

# -fmad=false keeps each multiply and add rounded separately, as in the PyTorch reference.
aniterm/_glyph_kernels.so: csrc/glyph_kernels.cu
	$(NVCC) -O3 -fmad=false -arch=sm_89 -shared -Xcompiler -fPIC,-Wall -o $@ $<

aniterm/_features_tc.so: csrc/features_tc.cu
	$(NVCC) -O3 -arch=sm_89 -shared -Xcompiler -fPIC,-Wall -o $@ $<
