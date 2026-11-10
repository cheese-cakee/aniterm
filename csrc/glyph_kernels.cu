// Fused playback kernels: per-cell glyph features for GlyphNet, and glyph pick + colours + feedback draw.
// One CUDA block per terminal cell; images are uint8 (N, H, W, 3), cells are 12x6 pixels.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

constexpr int CELL_H = 12, CELL_W = 6, PIXELS = CELL_H * CELL_W, GLYPHS = 76, THREADS = 96;
constexpr int CELL_VALUES = PIXELS * 3;
constexpr int FEATURES = 3 * CELL_VALUES + GLYPHS;  // current, previous source, previous shown, relative errors

__device__ bool in_mask(const int *bits, int g, int p) { return (bits[g * 3 + p / 32] >> (p % 32)) & 1; }

__device__ int pixel_offset(int n, int row, int col, int p, int H, int W) {
    int y = row * CELL_H + p / CELL_W, x = col * CELL_W + p % CELL_W;
    return ((n * H + y) * W + x) * 3;
}

// Squared error per pixel ([0, 1] units) of glyph g drawn with its mean colours, from exact integer sums.
__device__ float glyph_error(const int (*px)[3], const int *bits, int g, const long long *total, long long energy) {
    long long in[3] = {0, 0, 0};
    int n_in = 0;
    for (int p = 0; p < PIXELS; p++) {
        if (in_mask(bits, g, p)) {
            n_in++;
            for (int k = 0; k < 3; k++) in[k] += px[p][k];
        }
    }
    int n_out = PIXELS - n_in;
    double sse;
    if (n_in == 0 || n_out == 0) {
        long long all = total[0] * total[0] + total[1] * total[1] + total[2] * total[2];
        sse = (double)(energy * PIXELS - all) / PIXELS;
    } else {
        long long in_sq = 0, out_sq = 0;
        for (int k = 0; k < 3; k++) {
            long long out = total[k] - in[k];
            in_sq += in[k] * in[k];
            out_sq += out * out;
        }
        sse = (double)(energy * n_in * n_out - n_out * in_sq - n_in * out_sq) / ((long long)n_in * n_out);
    }
    return (float)(sse / (255.0 * 255.0) / PIXELS);
}

__global__ void features_kernel(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const int *bits,
                                float *features, float *relative, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ int px[PIXELS][3];
    __shared__ float err[GLYPHS];
    __shared__ float stats[2];
    float *out = features + (size_t)cell * FEATURES;

    for (int i = threadIdx.x; i < CELL_VALUES; i += THREADS) {
        int at = pixel_offset(n, row, col, i / 3, H, W) + i % 3;
        px[i / 3][i % 3] = cur[at];
        out[i] = (float)cur[at] / 255.0f * 2.0f - 1.0f;
        out[CELL_VALUES + i] = (float)prev[at] / 255.0f * 2.0f - 1.0f;
        out[2 * CELL_VALUES + i] = (float)shown[at] / 255.0f * 2.0f - 1.0f;
    }
    __syncthreads();

    int g = threadIdx.x;
    if (g < GLYPHS) {
        long long total[3] = {0, 0, 0}, energy = 0;
        for (int p = 0; p < PIXELS; p++) {
            for (int k = 0; k < 3; k++) {
                total[k] += px[p][k];
                energy += px[p][k] * px[p][k];
            }
        }
        err[g] = glyph_error(px, bits, g, total, energy);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float lo = err[0], mean = 0.0f;
        for (int i = 0; i < GLYPHS; i++) {
            lo = fminf(lo, err[i]);
            mean += err[i];
        }
        mean /= GLYPHS;
        float var = 0.0f;
        for (int i = 0; i < GLYPHS; i++) var += (err[i] - mean) * (err[i] - mean);
        stats[0] = lo;
        stats[1] = sqrtf(var / (GLYPHS - 1));  // unbiased, as torch.std
    }
    __syncthreads();

    if (g < GLYPHS) {
        float rel = (err[g] - stats[0]) / (stats[1] + 1e-4f);
        relative[(size_t)cell * GLYPHS + g] = rel;
        out[3 * CELL_VALUES + g] = fminf(rel, 10.0f) / 5.0f;
    }
}

__global__ void pick_kernel(const uint8_t *cur, const float *head, const float *colour_head, const float *relative,
                            const int *bits, float prior_scale, float colour_range, int64_t *glyph_out,
                            uint8_t *fg_out, uint8_t *bg_out, uint8_t *shown, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ int chosen;
    __shared__ uint8_t colours[2][3];

    if (threadIdx.x == 0) {
        int best = 0;
        float best_logit = 0.0f;
        for (int g = 0; g < GLYPHS; g++) {
            float logit = head[(size_t)cell * GLYPHS + g] - prior_scale * relative[(size_t)cell * GLYPHS + g];
            if (g == 0 || logit > best_logit) best = g, best_logit = logit;  // first maximum, as torch.argmax
        }
        chosen = best;
        glyph_out[cell] = best;

        float in[3] = {0, 0, 0}, out[3] = {0, 0, 0};
        int n_in = 0;
        for (int p = 0; p < PIXELS; p++) {
            int at = pixel_offset(n, row, col, p, H, W);
            bool inside = in_mask(bits, best, p);
            n_in += inside;
            for (int k = 0; k < 3; k++) (inside ? in : out)[k] += (float)cur[at + k] / 255.0f;
        }
        int n_out = PIXELS - n_in;
        for (int k = 0; k < 3; k++) {
            float fg = n_in ? in[k] / n_in : out[k] / n_out;
            float bg = n_out ? out[k] / n_out : fg;
            float shift_fg = tanhf(colour_head[(size_t)cell * 6 + k]) * colour_range;
            float shift_bg = tanhf(colour_head[(size_t)cell * 6 + 3 + k]) * colour_range;
            // Round half to even, matching np.rint on the reference path.
            colours[0][k] = (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(fg + shift_fg, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
            colours[1][k] = (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(bg + shift_bg, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
            fg_out[(size_t)cell * 3 + k] = colours[0][k];
            bg_out[(size_t)cell * 3 + k] = colours[1][k];
        }
    }
    __syncthreads();

    for (int p = threadIdx.x; p < PIXELS; p += THREADS) {
        int at = pixel_offset(n, row, col, p, H, W);
        const uint8_t *c = colours[in_mask(bits, chosen, p) ? 0 : 1];
        for (int k = 0; k < 3; k++) shown[at + k] = c[k];
    }
}

void check_image(const torch::Tensor &t) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kUInt8 && t.is_contiguous() && t.dim() == 4 && t.size(3) == 3,
                "expected a contiguous uint8 CUDA image (N, H, W, 3)");
    TORCH_CHECK(t.size(1) % CELL_H == 0 && t.size(2) % CELL_W == 0, "image size must be a whole number of cells");
}

std::vector<torch::Tensor> features(torch::Tensor cur, torch::Tensor prev, torch::Tensor shown, torch::Tensor bits) {
    for (auto *t : {&cur, &prev, &shown}) check_image(*t);
    TORCH_CHECK(prev.sizes() == cur.sizes() && shown.sizes() == cur.sizes(), "images must have the same shape");
    TORCH_CHECK(bits.is_cuda() && bits.scalar_type() == torch::kInt32 && bits.numel() == GLYPHS * 3, "bad glyph bits");
    int N = cur.size(0), H = cur.size(1), W = cur.size(2), rows = H / CELL_H, cols = W / CELL_W;
    auto opts = cur.options().dtype(torch::kFloat32);
    // Channels-last storage: each cell's 724 features are contiguous, so a block's writes coalesce.
    auto feats = torch::empty({N, rows, cols, FEATURES}, opts);
    auto relative = torch::empty({N, rows, cols, GLYPHS}, opts);
    features_kernel<<<N * rows * cols, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(cur.data_ptr<uint8_t>(), prev.data_ptr<uint8_t>(),
                                                   shown.data_ptr<uint8_t>(), bits.data_ptr<int>(),
                                                   feats.data_ptr<float>(), relative.data_ptr<float>(), H, W);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {feats.permute({0, 3, 1, 2}), relative};
}

std::vector<torch::Tensor> pick(torch::Tensor cur, torch::Tensor head, torch::Tensor colour_head, torch::Tensor relative,
                                torch::Tensor bits, double prior_scale, double colour_range) {
    check_image(cur);
    int N = cur.size(0), H = cur.size(1), W = cur.size(2), rows = H / CELL_H, cols = W / CELL_W;
    TORCH_CHECK(head.is_contiguous() && head.numel() == (int64_t)N * rows * cols * GLYPHS, "head must be (N, rows, cols, 76)");
    TORCH_CHECK(colour_head.is_contiguous() && colour_head.numel() == (int64_t)N * rows * cols * 6, "colour head must be (N, rows, cols, 6)");
    TORCH_CHECK(relative.is_contiguous() && relative.numel() == head.numel(), "relative must match head");
    auto glyph = torch::empty({N, rows, cols}, cur.options().dtype(torch::kInt64));
    auto fg = torch::empty({N, rows, cols, 3}, cur.options());
    auto bg = torch::empty({N, rows, cols, 3}, cur.options());
    auto shown = torch::empty_like(cur);
    pick_kernel<<<N * rows * cols, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(cur.data_ptr<uint8_t>(), head.data_ptr<float>(),
                                               colour_head.data_ptr<float>(), relative.data_ptr<float>(),
                                               bits.data_ptr<int>(), (float)prior_scale, (float)colour_range,
                                               glyph.data_ptr<int64_t>(), fg.data_ptr<uint8_t>(),
                                               bg.data_ptr<uint8_t>(), shown.data_ptr<uint8_t>(), H, W);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {glyph, fg, bg, shown};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("features", &features, "GlyphNet input features and relative glyph errors per cell");
    m.def("pick", &pick, "Glyph argmax, shifted least-squares colours, and the drawn frame per cell");
}
