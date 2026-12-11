/* Zero-dependency pure C11 CPU + Apple Accelerate inference engine for GlyphNetV3.
 * Implements all aniterm_cpu_* symbols declared in csrc/aniterm_infer.h.
 *
 * Platforms & Backends:
 *  - Apple (macOS/iOS): Accelerate cblas_sgemm (main thread ONLY; macOS 11.0+ compat) -> "cpu-accelerate"
 *  - x86_64: runtime CPUID+XGETBV AVX2+FMA blocked 6x16 micro-kernel -> "cpu-avx2"
 *  - AArch64: NEON FMA blocked 8x8 micro-kernel -> "cpu-neon"
 *  - Portable scalar fallback -> "cpu-scalar"
 */

#if !defined(_WIN32) && !defined(__APPLE__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "aniterm_infer.h"
#include "safetensors_v3.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <malloc.h>
#include <process.h>
#include <windows.h>
#else
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

#if !defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64))
#define ANITERM_ARCH_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define ANITERM_AVX2_TARGET
#else
#define ANITERM_AVX2_TARGET __attribute__((target("avx2,fma")))
#endif
#elif !defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
#define ANITERM_ARCH_AARCH64 1
#include <arm_neon.h>
#endif

#define ANITERM_MAX_THREADS     64
#define ANITERM_TOPK_MAX        32
#define ANITERM_OKLAB_TILE_CPU  8    /* 3*8 = 24 rows (multiple of 6 and 8), L1/L2 resident */
#define ANITERM_OKLAB_TILE_MAC  128  /* 3*128 = 384 rows for AMX/Accelerate */
#define ANITERM_ENC_TILE_CPU    16   /* 16 cells = 128 enc0 patches per thread tile */
#define ANITERM_ENC_TILE_MAC    256  /* 256 cells = 2048 enc0 patches for AMX/Accelerate */

/* ============================================================================
 * 1. Aligned memory & small helpers
 * ============================================================================ */

static void *aniterm_aligned_alloc(size_t nbytes) {
    size_t sz = nbytes ? nbytes : 64;
    sz = (sz + 63u) & ~(size_t)63u;
#if defined(_WIN32)
    void *p = _aligned_malloc(sz, 64);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#endif
}

static void aniterm_aligned_free(void *p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int aniterm_detect_cpus(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
#else
    long n_l = sysconf(_SC_NPROCESSORS_ONLN);
    int n = (n_l > 0) ? (int)n_l : 1;
#endif
    if (n < 1) n = 1;
    if (n > ANITERM_MAX_THREADS) n = ANITERM_MAX_THREADS;
    return n;
}

/* ============================================================================
 * 2. Fork-safe persistent thread pool (POSIX pthreads + Win32)
 * ============================================================================ */

typedef void (*aniterm_work_fn)(void *arg, int tid, int n_threads);

#if defined(_WIN32)

typedef struct {
    CRITICAL_SECTION   cs;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    HANDLE             threads[ANITERM_MAX_THREADS];
    int                n_workers;
    int                ready_workers;
    int                started;
    int                shutdown;
    int                in_flight;
    int                active_n;
    int                pending;
    uint64_t           gen;
    aniterm_work_fn    fn;
    void              *arg;
} aniterm_pool_t;

static aniterm_pool_t g_pool;
static INIT_ONCE g_pool_once = INIT_ONCE_STATIC_INIT;

static unsigned __stdcall pool_worker_main(void *arg) {
    int wid = (int)(intptr_t)arg;
    EnterCriticalSection(&g_pool.cs);
    uint64_t my_gen = g_pool.gen;
    g_pool.ready_workers++;
    WakeAllConditionVariable(&g_pool.cv_done);
    for (;;) {
        while (g_pool.gen == my_gen && !g_pool.shutdown) {
            SleepConditionVariableCS(&g_pool.cv_work, &g_pool.cs, INFINITE);
        }
        if (g_pool.shutdown) {
            LeaveCriticalSection(&g_pool.cs);
            return 0;
        }
        my_gen = g_pool.gen;
        aniterm_work_fn fn = g_pool.fn;
        void *farg = g_pool.arg;
        int active_n = g_pool.active_n;
        LeaveCriticalSection(&g_pool.cs);

        if (wid < active_n && fn) fn(farg, wid, active_n);

        EnterCriticalSection(&g_pool.cs);
        if (wid < active_n) {
            if (--g_pool.pending == 0) {
                WakeAllConditionVariable(&g_pool.cv_done);
            }
        }
    }
}

static void pool_atexit_shutdown(void) {
    EnterCriticalSection(&g_pool.cs);
    if (!g_pool.started) {
        LeaveCriticalSection(&g_pool.cs);
        return;
    }
    while (g_pool.in_flight || g_pool.pending > 0) {
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.cs, INFINITE);
    }
    g_pool.shutdown = 1;
    int nw = g_pool.n_workers;
    WakeAllConditionVariable(&g_pool.cv_work);
    LeaveCriticalSection(&g_pool.cs);
    for (int i = 0; i < nw; i++) {
        if (g_pool.threads[i]) {
            WaitForSingleObject(g_pool.threads[i], INFINITE);
            CloseHandle(g_pool.threads[i]);
            g_pool.threads[i] = NULL;
        }
    }
    EnterCriticalSection(&g_pool.cs);
    g_pool.started = 0;
    g_pool.n_workers = 0;
    g_pool.ready_workers = 0;
    g_pool.shutdown = 0;
    LeaveCriticalSection(&g_pool.cs);
}

static BOOL CALLBACK pool_init_once_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    memset(&g_pool, 0, sizeof(g_pool));
    InitializeCriticalSection(&g_pool.cs);
    InitializeConditionVariable(&g_pool.cv_work);
    InitializeConditionVariable(&g_pool.cv_done);
    /* Do NOT register atexit(pool_atexit_shutdown) inside a Windows /MD /LD DLL:
     * UCRT runs DLL atexit under the OS Loader Lock during DLL_PROCESS_DETACH, where
     * WaitForSingleObject on worker threads deadlocks. OS cleans up threads on exit. */
    (void)pool_atexit_shutdown;
    return TRUE;
}

static void aniterm_pool_ensure(int want_threads) {
    InitOnceExecuteOnce(&g_pool_once, pool_init_once_cb, NULL, NULL);
    int want_workers = want_threads - 1;
    if (want_workers <= 0) return;
    if (want_workers > ANITERM_MAX_THREADS) want_workers = ANITERM_MAX_THREADS;

    EnterCriticalSection(&g_pool.cs);
    while (g_pool.in_flight && !g_pool.shutdown) {
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.cs, INFINITE);
    }
    if (!g_pool.shutdown && g_pool.n_workers < want_workers) {
        int cur = g_pool.n_workers;
        for (int i = cur; i < want_workers; i++) {
            HANDLE h = (HANDLE)_beginthreadex(NULL, 0, pool_worker_main, (void *)(intptr_t)(i + 1), 0, NULL);
            if (!h) break;
            g_pool.threads[i] = h;
            g_pool.n_workers++;
        }
        while (g_pool.ready_workers < g_pool.n_workers) {
            SleepConditionVariableCS(&g_pool.cv_done, &g_pool.cs, INFINITE);
        }
        if (g_pool.n_workers > 0) g_pool.started = 1;
    }
    LeaveCriticalSection(&g_pool.cs);
}

static void aniterm_pool_run(int n_threads, aniterm_work_fn fn, void *arg) {
    if (n_threads <= 1) {
        fn(arg, 0, 1);
        return;
    }
    aniterm_pool_ensure(n_threads);
    EnterCriticalSection(&g_pool.cs);
    while (g_pool.in_flight && !g_pool.shutdown) {
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.cs, INFINITE);
    }
    if (g_pool.shutdown || !g_pool.started || g_pool.n_workers <= 0) {
        LeaveCriticalSection(&g_pool.cs);
        fn(arg, 0, 1);
        return;
    }
    int use_n = n_threads;
    if (use_n > g_pool.n_workers + 1) use_n = g_pool.n_workers + 1;
    g_pool.in_flight = 1;
    g_pool.fn = fn;
    g_pool.arg = arg;
    g_pool.active_n = use_n;
    g_pool.pending = use_n - 1;
    g_pool.gen++;
    WakeAllConditionVariable(&g_pool.cv_work);
    LeaveCriticalSection(&g_pool.cs);

    fn(arg, 0, use_n);

    EnterCriticalSection(&g_pool.cs);
    while (g_pool.pending > 0) {
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.cs, INFINITE);
    }
    g_pool.in_flight = 0;
    WakeAllConditionVariable(&g_pool.cv_done);
    LeaveCriticalSection(&g_pool.cs);
}

#else /* POSIX pthreads */

static inline void aniterm_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[ANITERM_MAX_THREADS];
    int             n_workers;
    int             ready_workers;
    int             started;
    int             shutdown;
    int             in_flight;
    int             active_n;
    int             pending;
    int             sleeping_workers;
    int             main_sleeping;
    uint64_t        gen;
    aniterm_work_fn fn;
    void           *arg;
} aniterm_pool_t;

static aniterm_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .n_workers = 0,
    .ready_workers = 0,
    .started = 0,
    .shutdown = 0,
    .in_flight = 0,
    .active_n = 0,
    .pending = 0,
    .sleeping_workers = 0,
    .main_sleeping = 0,
    .gen = 0,
    .fn = NULL,
    .arg = NULL,
};
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

static void pool_mask_worker_signals(sigset_t *old_mask) {
    sigset_t set;
    sigemptyset(&set);
#ifdef SIGWINCH
    sigaddset(&set, SIGWINCH);
#endif
#ifdef SIGTSTP
    sigaddset(&set, SIGTSTP);
#endif
#ifdef SIGINT
    sigaddset(&set, SIGINT);
#endif
    pthread_sigmask(SIG_BLOCK, &set, old_mask);
}

static void *pool_worker_main(void *arg) {
    int wid = (int)(intptr_t)arg;
    pool_mask_worker_signals(NULL);

    pthread_mutex_lock(&g_pool.mu);
    uint64_t my_gen = __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE);
    g_pool.ready_workers++;
    pthread_cond_broadcast(&g_pool.cv_done);
    pthread_mutex_unlock(&g_pool.mu);

    for (;;) {
        int spin = 0;
        while (__atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE) == my_gen &&
               !__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE) &&
               spin < 8000) {
            aniterm_cpu_pause();
            spin++;
        }
        if (__atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE) == my_gen &&
            !__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) {
            pthread_mutex_lock(&g_pool.mu);
            __atomic_add_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE) == my_gen &&
                   !__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) {
                pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
            }
            __atomic_sub_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&g_pool.mu);
        }
        if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) {
            return NULL;
        }
        my_gen = __atomic_load_n(&g_pool.gen, __ATOMIC_ACQUIRE);
        aniterm_work_fn fn = g_pool.fn;
        void *farg = g_pool.arg;
        int active_n = g_pool.active_n;

        if (wid < active_n && fn) fn(farg, wid, active_n);

        /* Every worker decrements pending (initialized to g_pool.n_workers) so all workers
         * finish reading fn/arg/active_n before aniterm_pool_run returns — prevents race/UAF
         * when a context calls with n_threads < g_pool.n_workers + 1. */
        if (__atomic_sub_fetch(&g_pool.pending, 1, __ATOMIC_SEQ_CST) == 0) {
            if (__atomic_load_n(&g_pool.main_sleeping, __ATOMIC_SEQ_CST)) {
                pthread_mutex_lock(&g_pool.mu);
                pthread_cond_broadcast(&g_pool.cv_done);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
    }
}

static void pool_fork_prepare(void) {
    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.in_flight) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
}

static void pool_fork_parent(void) {
    pthread_mutex_unlock(&g_pool.mu);
}

static void pool_fork_child(void) {
    /* Only the calling thread exists in the child: re-init sync primitives & mark pool unstarted. */
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.n_workers = 0;
    g_pool.ready_workers = 0;
    g_pool.started = 0;
    g_pool.shutdown = 0;
    g_pool.in_flight = 0;
    g_pool.active_n = 0;
    g_pool.pending = 0;
    g_pool.sleeping_workers = 0;
    g_pool.main_sleeping = 0;
    g_pool.gen = 0;
    g_pool.fn = NULL;
    g_pool.arg = NULL;
}

static void pool_atexit_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.started) {
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    while (g_pool.in_flight || __atomic_load_n(&g_pool.pending, __ATOMIC_ACQUIRE) > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    __atomic_store_n(&g_pool.shutdown, 1, __ATOMIC_SEQ_CST);
    int nw = g_pool.n_workers;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    for (int i = 0; i < nw; i++) {
        pthread_join(g_pool.threads[i], NULL);
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.started = 0;
    g_pool.n_workers = 0;
    g_pool.ready_workers = 0;
    __atomic_store_n(&g_pool.shutdown, 0, __ATOMIC_SEQ_CST);
    g_pool.sleeping_workers = 0;
    g_pool.main_sleeping = 0;
    pthread_mutex_unlock(&g_pool.mu);
}

static void pool_init_once(void) {
    pthread_atfork(pool_fork_prepare, pool_fork_parent, pool_fork_child);
    atexit(pool_atexit_shutdown);
}

static void aniterm_pool_ensure(int want_threads) {
    pthread_once(&g_pool_once, pool_init_once);
    int want_workers = want_threads - 1;
    if (want_workers <= 0) return;
    if (want_workers > ANITERM_MAX_THREADS) want_workers = ANITERM_MAX_THREADS;

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.in_flight && !__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    if (!__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE) && g_pool.n_workers < want_workers) {
        sigset_t old_mask;
        pool_mask_worker_signals(&old_mask);
        int cur = g_pool.n_workers;
        for (int i = cur; i < want_workers; i++) {
            if (pthread_create(&g_pool.threads[i], NULL, pool_worker_main, (void *)(intptr_t)(i + 1)) != 0) {
                break;
            }
            g_pool.n_workers++;
        }
        pthread_sigmask(SIG_SETMASK, &old_mask, NULL);
        while (g_pool.ready_workers < g_pool.n_workers) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        }
        if (g_pool.n_workers > 0) g_pool.started = 1;
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static void aniterm_pool_run(int n_threads, aniterm_work_fn fn, void *arg) {
    if (n_threads <= 1) {
        fn(arg, 0, 1);
        return;
    }
    aniterm_pool_ensure(n_threads);
    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.in_flight && !__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE) || !g_pool.started || g_pool.n_workers <= 0) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(arg, 0, 1);
        return;
    }
    int use_n = n_threads;
    if (use_n > g_pool.n_workers + 1) use_n = g_pool.n_workers + 1;
    g_pool.in_flight = 1;
    g_pool.fn = fn;
    g_pool.arg = arg;
    g_pool.active_n = use_n;
    __atomic_store_n(&g_pool.pending, g_pool.n_workers, __ATOMIC_RELEASE);
    uint64_t next_gen = __atomic_load_n(&g_pool.gen, __ATOMIC_RELAXED) + 1u;
    __atomic_store_n(&g_pool.gen, next_gen, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_pool.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
        pthread_cond_broadcast(&g_pool.cv_work);
    }
    pthread_mutex_unlock(&g_pool.mu);

    fn(arg, 0, use_n);

    int spin = 0;
    while (__atomic_load_n(&g_pool.pending, __ATOMIC_ACQUIRE) > 0 && spin < 8000) {
        aniterm_cpu_pause();
        spin++;
    }
    if (__atomic_load_n(&g_pool.pending, __ATOMIC_ACQUIRE) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        __atomic_store_n(&g_pool.main_sleeping, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&g_pool.pending, __ATOMIC_SEQ_CST) > 0) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        }
        __atomic_store_n(&g_pool.main_sleeping, 0, __ATOMIC_SEQ_CST);
        g_pool.in_flight = 0;
        pthread_cond_broadcast(&g_pool.cv_done);
        pthread_mutex_unlock(&g_pool.mu);
    } else {
        pthread_mutex_lock(&g_pool.mu);
        g_pool.in_flight = 0;
        pthread_cond_broadcast(&g_pool.cv_done);
        pthread_mutex_unlock(&g_pool.mu);
    }
}

#endif

/* ============================================================================
 * 3. Runtime SIMD detection & sRGB/Oklab LUTs
 * ============================================================================ */

static float g_lut_lin[256];
static float g_lut_u2f[256];
static float g_lut_2m1[256];

static void aniterm_init_luts_impl(void) {
    for (int i = 0; i < 256; i++) {
        double s = (double)i / 255.0;
        double lin = (s <= 0.04045) ? (s / 12.92) : pow((s + 0.055) / 1.055, 2.4);
        g_lut_lin[i] = (float)lin;
        g_lut_u2f[i] = (float)i * (1.0f / 255.0f);
        g_lut_2m1[i] = g_lut_u2f[i] * 2.0f - 1.0f;
    }
}

#if defined(_WIN32)
static INIT_ONCE g_luts_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK aniterm_init_luts_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    aniterm_init_luts_impl();
    return TRUE;
}
static void aniterm_init_luts(void) {
    InitOnceExecuteOnce(&g_luts_once, aniterm_init_luts_cb, NULL, NULL);
}
#else
static pthread_once_t g_luts_once = PTHREAD_ONCE_INIT;
static void aniterm_init_luts(void) {
    pthread_once(&g_luts_once, aniterm_init_luts_impl);
}
#endif

#if defined(ANITERM_ARCH_X86_64)
static int aniterm_detect_avx2_fma(void) {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    int has_osxsave = (info[2] & (1 << 27)) != 0;
    int has_avx     = (info[2] & (1 << 28)) != 0;
    int has_fma     = (info[2] & (1 << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) return 0;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) return 0;
    int info7[4] = {0, 0, 0, 0};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
#else
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
#endif
}
#endif

static inline void linear_to_oklab3(float r, float g, float b, float *L_out, float *A_out, float *B_out) {
    float l_ = cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
    float m_ = cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
    float s_ = cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
    *L_out = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    *A_out = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    *B_out = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static inline float linear_to_srgb1(float lin) {
    if (lin <= 0.0031308f) return 12.92f * lin;
    return 1.055f * powf(lin, 1.0f / 2.4f) - 0.055f;
}

static inline uint8_t srgb_float_to_u8(float srgb) {
    float c = (srgb < 0.0f) ? 0.0f : ((srgb > 1.0f) ? 1.0f : srgb);
    float v = rintf(c * 255.0f);
    if (v < 0.0f) v = 0.0f;
    if (v > 255.0f) v = 255.0f;
    return (uint8_t)v;
}

static inline void oklab_to_srgb_u8(float L, float a, float b, uint8_t *out) {
    float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    float lr =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float lg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    float lb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    out[0] = srgb_float_to_u8(linear_to_srgb1(lr));
    out[1] = srgb_float_to_u8(linear_to_srgb1(lg));
    out[2] = srgb_float_to_u8(linear_to_srgb1(lb));
}

static inline void render_cell_shown(uint8_t *shown, int W, int row, int col,
                                     const float *mask72, const uint8_t fg[3], const uint8_t bg[3]) {
    float f0 = (float)fg[0], f1 = (float)fg[1], f2 = (float)fg[2];
    float b0 = (float)bg[0], b1 = (float)bg[1], b2 = (float)bg[2];
    for (int pr = 0; pr < 12; pr++) {
        uint8_t *dst = shown + ((size_t)(row * 12 + pr) * (size_t)W + (size_t)col * 6) * 3;
        const float *mr = mask72 + pr * 6;
        for (int pc = 0; pc < 6; pc++) {
            float m = mr[pc], om = 1.0f - m;
            float v0 = rintf(m * f0 + om * b0);
            float v1 = rintf(m * f1 + om * b1);
            float v2 = rintf(m * f2 + om * b2);
            dst[pc * 3 + 0] = (uint8_t)(v0 < 0.0f ? 0.0f : (v0 > 255.0f ? 255.0f : v0));
            dst[pc * 3 + 1] = (uint8_t)(v1 < 0.0f ? 0.0f : (v1 > 255.0f ? 255.0f : v1));
            dst[pc * 3 + 2] = (uint8_t)(v2 < 0.0f ? 0.0f : (v2 > 255.0f ? 255.0f : v2));
        }
    }
}

/* ============================================================================
 * 4. High-performance SGEMM (Accelerate / AVX2+FMA 6x16 / NEON 8x8 / Scalar 4x4)
 *    Computes C[M, N] = A[M, K] @ B[N, K]^T  (with optional bias[N] & SiLU)
 * ============================================================================ */

#if !defined(__APPLE__)

#define SGEMM_KC 256

static void sgemm_scalar_nt(int M, int N, int K,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float *C, int ldc,
                            const float *bias, int apply_silu) {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const float *a0 = A + (size_t)(i + 0) * (size_t)lda;
        const float *a1 = A + (size_t)(i + 1) * (size_t)lda;
        const float *a2 = A + (size_t)(i + 2) * (size_t)lda;
        const float *a3 = A + (size_t)(i + 3) * (size_t)lda;
        float *c0 = C + (size_t)(i + 0) * (size_t)ldc;
        float *c1 = C + (size_t)(i + 1) * (size_t)ldc;
        float *c2 = C + (size_t)(i + 2) * (size_t)ldc;
        float *c3 = C + (size_t)(i + 3) * (size_t)ldc;
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            const float *b0 = B + (size_t)(j + 0) * (size_t)ldb;
            const float *b1 = B + (size_t)(j + 1) * (size_t)ldb;
            const float *b2 = B + (size_t)(j + 2) * (size_t)ldb;
            const float *b3 = B + (size_t)(j + 3) * (size_t)ldb;
            float s00 = 0, s01 = 0, s02 = 0, s03 = 0;
            float s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            float s20 = 0, s21 = 0, s22 = 0, s23 = 0;
            float s30 = 0, s31 = 0, s32 = 0, s33 = 0;
            for (int k = 0; k < K; k++) {
                float av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
                float bv0 = b0[k], bv1 = b1[k], bv2 = b2[k], bv3 = b3[k];
                s00 += av0 * bv0; s01 += av0 * bv1; s02 += av0 * bv2; s03 += av0 * bv3;
                s10 += av1 * bv0; s11 += av1 * bv1; s12 += av1 * bv2; s13 += av1 * bv3;
                s20 += av2 * bv0; s21 += av2 * bv1; s22 += av2 * bv2; s23 += av2 * bv3;
                s30 += av3 * bv0; s31 += av3 * bv1; s32 += av3 * bv2; s33 += av3 * bv3;
            }
            if (bias) {
                float bi0 = bias[j + 0], bi1 = bias[j + 1], bi2 = bias[j + 2], bi3 = bias[j + 3];
                s00 += bi0; s01 += bi1; s02 += bi2; s03 += bi3;
                s10 += bi0; s11 += bi1; s12 += bi2; s13 += bi3;
                s20 += bi0; s21 += bi1; s22 += bi2; s23 += bi3;
                s30 += bi0; s31 += bi1; s32 += bi2; s33 += bi3;
            }
            if (apply_silu) {
                s00 = silu_f(s00); s01 = silu_f(s01); s02 = silu_f(s02); s03 = silu_f(s03);
                s10 = silu_f(s10); s11 = silu_f(s11); s12 = silu_f(s12); s13 = silu_f(s13);
                s20 = silu_f(s20); s21 = silu_f(s21); s22 = silu_f(s22); s23 = silu_f(s23);
                s30 = silu_f(s30); s31 = silu_f(s31); s32 = silu_f(s32); s33 = silu_f(s33);
            }
            c0[j + 0] = s00; c0[j + 1] = s01; c0[j + 2] = s02; c0[j + 3] = s03;
            c1[j + 0] = s10; c1[j + 1] = s11; c1[j + 2] = s12; c1[j + 3] = s13;
            c2[j + 0] = s20; c2[j + 1] = s21; c2[j + 2] = s22; c2[j + 3] = s23;
            c3[j + 0] = s30; c3[j + 1] = s31; c3[j + 2] = s32; c3[j + 3] = s33;
        }
        for (; j < N; j++) {
            const float *bj = B + (size_t)j * (size_t)ldb;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < K; k++) {
                float bv = bj[k];
                s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
            }
            if (bias) { float bi = bias[j]; s0 += bi; s1 += bi; s2 += bi; s3 += bi; }
            if (apply_silu) { s0 = silu_f(s0); s1 = silu_f(s1); s2 = silu_f(s2); s3 = silu_f(s3); }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; i++) {
        const float *ai = A + (size_t)i * (size_t)lda;
        float *ci = C + (size_t)i * (size_t)ldc;
        for (int j = 0; j < N; j++) {
            const float *bj = B + (size_t)j * (size_t)ldb;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += ai[k] * bj[k];
            if (bias) s += bias[j];
            if (apply_silu) s = silu_f(s);
            ci[j] = s;
        }
    }
}

#if defined(ANITERM_ARCH_X86_64)

static inline ANITERM_AVX2_TARGET __m256 cbrtf_avx2(__m256 x) {
    __m256 pos = _mm256_cmp_ps(x, _mm256_set1_ps(1e-30f), _CMP_GT_OQ);
    __m256 xs  = _mm256_blendv_ps(_mm256_set1_ps(1.0f), x, pos);
    __m256i xi = _mm256_castps_si256(xs);
    __m256 fexp = _mm256_cvtepi32_ps(_mm256_sub_epi32(xi, _mm256_set1_epi32(0x3f800000)));
    __m256i yi  = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fexp, _mm256_set1_ps(0.3333333432674408f))),
                                   _mm256_set1_epi32(0x3f800000));
    __m256 y   = _mm256_castsi256_ps(yi);
    __m256 two = _mm256_set1_ps(2.0f);
    __m256 y3  = _mm256_mul_ps(_mm256_mul_ps(y, y), y);
    y = _mm256_div_ps(_mm256_mul_ps(y, _mm256_fmadd_ps(two, xs, y3)), _mm256_fmadd_ps(two, y3, xs));
    y3 = _mm256_mul_ps(_mm256_mul_ps(y, y), y);
    y = _mm256_div_ps(_mm256_mul_ps(y, _mm256_fmadd_ps(two, xs, y3)), _mm256_fmadd_ps(two, y3, xs));
    return _mm256_and_ps(y, pos);
}

static inline ANITERM_AVX2_TARGET __m256 expf_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f)),
                      _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm));
}

static inline ANITERM_AVX2_TARGET __m256 silu_avx2(__m256 x) {
    __m256 neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
    __m256 den = _mm256_add_ps(_mm256_set1_ps(1.0f), expf_avx2(neg));
    return _mm256_div_ps(x, den);
}

static inline ANITERM_AVX2_TARGET float hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static ANITERM_AVX2_TARGET void pack_b_panel_16(const float *B, int ldb, int n0, int nr,
                                                int k0, int kc, float *Bp) {
    for (int k = 0; k < kc; k++) {
        float *dst = Bp + k * 16;
        int j = 0;
        for (; j < nr; j++) {
            dst[j] = B[(size_t)(n0 + j) * (size_t)ldb + (size_t)(k0 + k)];
        }
        for (; j < 16; j++) dst[j] = 0.0f;
    }
}

static ANITERM_AVX2_TARGET void uk_6x16_avx2(int kc, const float *A, int lda,
                                             const float *Bp, float *C, int ldc, int accum) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (accum) {
        c00 = _mm256_loadu_ps(C + (size_t)0 * ldc + 0); c01 = _mm256_loadu_ps(C + (size_t)0 * ldc + 8);
        c10 = _mm256_loadu_ps(C + (size_t)1 * ldc + 0); c11 = _mm256_loadu_ps(C + (size_t)1 * ldc + 8);
        c20 = _mm256_loadu_ps(C + (size_t)2 * ldc + 0); c21 = _mm256_loadu_ps(C + (size_t)2 * ldc + 8);
        c30 = _mm256_loadu_ps(C + (size_t)3 * ldc + 0); c31 = _mm256_loadu_ps(C + (size_t)3 * ldc + 8);
        c40 = _mm256_loadu_ps(C + (size_t)4 * ldc + 0); c41 = _mm256_loadu_ps(C + (size_t)4 * ldc + 8);
        c50 = _mm256_loadu_ps(C + (size_t)5 * ldc + 0); c51 = _mm256_loadu_ps(C + (size_t)5 * ldc + 8);
    } else {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    }
    const float *a0 = A + (size_t)0 * lda;
    const float *a1 = A + (size_t)1 * lda;
    const float *a2 = A + (size_t)2 * lda;
    const float *a3 = A + (size_t)3 * lda;
    const float *a4 = A + (size_t)4 * lda;
    const float *a5 = A + (size_t)5 * lda;
    const float *bp = Bp;
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        for (int u = 0; u < 4; u++) {
            __m256 b0 = _mm256_loadu_ps(bp + 0);
            __m256 b1 = _mm256_loadu_ps(bp + 8);
            __m256 av;
            av = _mm256_broadcast_ss(a0 + k + u); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_broadcast_ss(a1 + k + u); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_broadcast_ss(a2 + k + u); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_broadcast_ss(a3 + k + u); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_broadcast_ss(a4 + k + u); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_broadcast_ss(a5 + k + u); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
            bp += 16;
        }
    }
    for (; k < kc; k++) {
        __m256 b0 = _mm256_loadu_ps(bp + 0);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 av;
        av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        bp += 16;
    }
    _mm256_storeu_ps(C + (size_t)0 * ldc + 0, c00); _mm256_storeu_ps(C + (size_t)0 * ldc + 8, c01);
    _mm256_storeu_ps(C + (size_t)1 * ldc + 0, c10); _mm256_storeu_ps(C + (size_t)1 * ldc + 8, c11);
    _mm256_storeu_ps(C + (size_t)2 * ldc + 0, c20); _mm256_storeu_ps(C + (size_t)2 * ldc + 8, c21);
    _mm256_storeu_ps(C + (size_t)3 * ldc + 0, c30); _mm256_storeu_ps(C + (size_t)3 * ldc + 8, c31);
    _mm256_storeu_ps(C + (size_t)4 * ldc + 0, c40); _mm256_storeu_ps(C + (size_t)4 * ldc + 8, c41);
    _mm256_storeu_ps(C + (size_t)5 * ldc + 0, c50); _mm256_storeu_ps(C + (size_t)5 * ldc + 8, c51);
}

static ANITERM_AVX2_TARGET void uk_edge_6x16_avx2(int mr, int nr, int kc,
                                                  const float *A, int lda,
                                                  const float *Bp, float *C, int ldc, int accum) {
    float tmp[6 * 16];
    memset(tmp, 0, sizeof(tmp));
    if (accum) {
        for (int r = 0; r < mr; r++) {
            for (int c = 0; c < nr; c++) tmp[r * 16 + c] = C[(size_t)r * ldc + c];
        }
    }
    const float *ap[6];
    for (int r = 0; r < mr; r++) ap[r] = A + (size_t)r * lda;
    for (int r = mr; r < 6; r++) ap[r] = A;
    __m256 c00 = _mm256_loadu_ps(tmp + 0 * 16 + 0), c01 = _mm256_loadu_ps(tmp + 0 * 16 + 8);
    __m256 c10 = _mm256_loadu_ps(tmp + 1 * 16 + 0), c11 = _mm256_loadu_ps(tmp + 1 * 16 + 8);
    __m256 c20 = _mm256_loadu_ps(tmp + 2 * 16 + 0), c21 = _mm256_loadu_ps(tmp + 2 * 16 + 8);
    __m256 c30 = _mm256_loadu_ps(tmp + 3 * 16 + 0), c31 = _mm256_loadu_ps(tmp + 3 * 16 + 8);
    __m256 c40 = _mm256_loadu_ps(tmp + 4 * 16 + 0), c41 = _mm256_loadu_ps(tmp + 4 * 16 + 8);
    __m256 c50 = _mm256_loadu_ps(tmp + 5 * 16 + 0), c51 = _mm256_loadu_ps(tmp + 5 * 16 + 8);
    const float *bp = Bp;
    for (int k = 0; k < kc; k++) {
        __m256 b0 = _mm256_loadu_ps(bp + 0);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 av;
        av = _mm256_broadcast_ss(ap[0] + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(ap[1] + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(ap[2] + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(ap[3] + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(ap[4] + k); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(ap[5] + k); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
        bp += 16;
    }
    _mm256_storeu_ps(tmp + 0 * 16 + 0, c00); _mm256_storeu_ps(tmp + 0 * 16 + 8, c01);
    _mm256_storeu_ps(tmp + 1 * 16 + 0, c10); _mm256_storeu_ps(tmp + 1 * 16 + 8, c11);
    _mm256_storeu_ps(tmp + 2 * 16 + 0, c20); _mm256_storeu_ps(tmp + 2 * 16 + 8, c21);
    _mm256_storeu_ps(tmp + 3 * 16 + 0, c30); _mm256_storeu_ps(tmp + 3 * 16 + 8, c31);
    _mm256_storeu_ps(tmp + 4 * 16 + 0, c40); _mm256_storeu_ps(tmp + 4 * 16 + 8, c41);
    _mm256_storeu_ps(tmp + 5 * 16 + 0, c50); _mm256_storeu_ps(tmp + 5 * 16 + 8, c51);
    for (int r = 0; r < mr; r++) {
        for (int c = 0; c < nr; c++) C[(size_t)r * ldc + c] = tmp[r * 16 + c];
    }
}

static ANITERM_AVX2_TARGET void sgemm_avx2_nt(int M, int N, int K,
                                              const float *A, int lda,
                                              const float *B, int ldb,
                                              float *C, int ldc,
                                              const float *bias, int apply_silu) {
    float Bp[SGEMM_KC * 16];
    for (int k0 = 0; k0 < K; k0 += SGEMM_KC) {
        int kc = (k0 + SGEMM_KC <= K) ? SGEMM_KC : (K - k0);
        int accum = (k0 > 0);
        for (int n0 = 0; n0 < N; n0 += 16) {
            int nr = (n0 + 16 <= N) ? 16 : (N - n0);
            pack_b_panel_16(B, ldb, n0, nr, k0, kc, Bp);
            int m0 = 0;
            if (nr == 16) {
                for (; m0 + 6 <= M; m0 += 6) {
                    uk_6x16_avx2(kc, A + (size_t)m0 * lda + k0, lda,
                                 Bp, C + (size_t)m0 * ldc + n0, ldc, accum);
                }
            }
            for (; m0 < M; m0 += 6) {
                int mr = (m0 + 6 <= M) ? 6 : (M - m0);
                uk_edge_6x16_avx2(mr, nr, kc, A + (size_t)m0 * lda + k0, lda,
                                  Bp, C + (size_t)m0 * ldc + n0, ldc, accum);
            }
        }
    }
    if (bias && !apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            int j = 0;
            for (; j + 8 <= N; j += 8) {
                __m256 v = _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bias + j));
                _mm256_storeu_ps(row + j, v);
            }
            for (; j < N; j++) row[j] += bias[j];
        }
    } else if (apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            int j = 0;
            if (bias) {
                for (; j + 8 <= N; j += 8) {
                    __m256 v = _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bias + j));
                    _mm256_storeu_ps(row + j, silu_avx2(v));
                }
                for (; j < N; j++) row[j] = silu_f(row[j] + bias[j]);
            } else {
                for (; j + 8 <= N; j += 8) {
                    __m256 v = _mm256_loadu_ps(row + j);
                    _mm256_storeu_ps(row + j, silu_avx2(v));
                }
                for (; j < N; j++) row[j] = silu_f(row[j]);
            }
        }
    }
}

/* Pre-packed B [ceil(N/16), K, 16] SGEMM for zero-packing Oklab tile solver (K = 72) */
static ANITERM_AVX2_TARGET void sgemm_avx2_packed_b16(int M, int N, int K,
                                                      const float *A, int lda,
                                                      const float *Bp_all,
                                                      float *C, int ldc) {
    int n_panels = (N + 15) / 16;
    for (int p = 0; p < n_panels; p++) {
        int n0 = p * 16;
        int nr = (n0 + 16 <= N) ? 16 : (N - n0);
        const float *Bp = Bp_all + (size_t)p * (size_t)K * 16;
        int m0 = 0;
        if (nr == 16) {
            for (; m0 + 6 <= M; m0 += 6) {
                uk_6x16_avx2(K, A + (size_t)m0 * lda, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, 0);
            }
        }
        for (; m0 < M; m0 += 6) {
            int mr = (m0 + 6 <= M) ? 6 : (M - m0);
            uk_edge_6x16_avx2(mr, nr, K, A + (size_t)m0 * lda, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, 0);
        }
    }
}

#elif defined(ANITERM_ARCH_AARCH64)

static void pack_b_panel_8(const float *B, int ldb, int n0, int nr, int k0, int kc, float *Bp) {
    for (int k = 0; k < kc; k++) {
        float *dst = Bp + k * 8;
        int j = 0;
        for (; j < nr; j++) dst[j] = B[(size_t)(n0 + j) * (size_t)ldb + (size_t)(k0 + k)];
        for (; j < 8; j++) dst[j] = 0.0f;
    }
}

static void uk_8x8_neon(int kc, const float *A, int lda, const float *Bp, float *C, int ldc, int accum) {
    float32x4_t c00, c01, c10, c11, c20, c21, c30, c31;
    float32x4_t c40, c41, c50, c51, c60, c61, c70, c71;
    if (accum) {
        c00 = vld1q_f32(C + (size_t)0 * ldc + 0); c01 = vld1q_f32(C + (size_t)0 * ldc + 4);
        c10 = vld1q_f32(C + (size_t)1 * ldc + 0); c11 = vld1q_f32(C + (size_t)1 * ldc + 4);
        c20 = vld1q_f32(C + (size_t)2 * ldc + 0); c21 = vld1q_f32(C + (size_t)2 * ldc + 4);
        c30 = vld1q_f32(C + (size_t)3 * ldc + 0); c31 = vld1q_f32(C + (size_t)3 * ldc + 4);
        c40 = vld1q_f32(C + (size_t)4 * ldc + 0); c41 = vld1q_f32(C + (size_t)4 * ldc + 4);
        c50 = vld1q_f32(C + (size_t)5 * ldc + 0); c51 = vld1q_f32(C + (size_t)5 * ldc + 4);
        c60 = vld1q_f32(C + (size_t)6 * ldc + 0); c61 = vld1q_f32(C + (size_t)6 * ldc + 4);
        c70 = vld1q_f32(C + (size_t)7 * ldc + 0); c71 = vld1q_f32(C + (size_t)7 * ldc + 4);
    } else {
        float32x4_t z = vdupq_n_f32(0.0f);
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = z;
        c40 = c41 = c50 = c51 = c60 = c61 = c70 = c71 = z;
    }
    const float *a0 = A + (size_t)0 * lda, *a1 = A + (size_t)1 * lda;
    const float *a2 = A + (size_t)2 * lda, *a3 = A + (size_t)3 * lda;
    const float *a4 = A + (size_t)4 * lda, *a5 = A + (size_t)5 * lda;
    const float *a6 = A + (size_t)6 * lda, *a7 = A + (size_t)7 * lda;
    const float *bp = Bp;
    for (int k = 0; k < kc; k++) {
        float32x4_t b0 = vld1q_f32(bp + 0);
        float32x4_t b1 = vld1q_f32(bp + 4);
        c00 = vfmaq_n_f32(c00, b0, a0[k]); c01 = vfmaq_n_f32(c01, b1, a0[k]);
        c10 = vfmaq_n_f32(c10, b0, a1[k]); c11 = vfmaq_n_f32(c11, b1, a1[k]);
        c20 = vfmaq_n_f32(c20, b0, a2[k]); c21 = vfmaq_n_f32(c21, b1, a2[k]);
        c30 = vfmaq_n_f32(c30, b0, a3[k]); c31 = vfmaq_n_f32(c31, b1, a3[k]);
        c40 = vfmaq_n_f32(c40, b0, a4[k]); c41 = vfmaq_n_f32(c41, b1, a4[k]);
        c50 = vfmaq_n_f32(c50, b0, a5[k]); c51 = vfmaq_n_f32(c51, b1, a5[k]);
        c60 = vfmaq_n_f32(c60, b0, a6[k]); c61 = vfmaq_n_f32(c61, b1, a6[k]);
        c70 = vfmaq_n_f32(c70, b0, a7[k]); c71 = vfmaq_n_f32(c71, b1, a7[k]);
        bp += 8;
    }
    vst1q_f32(C + (size_t)0 * ldc + 0, c00); vst1q_f32(C + (size_t)0 * ldc + 4, c01);
    vst1q_f32(C + (size_t)1 * ldc + 0, c10); vst1q_f32(C + (size_t)1 * ldc + 4, c11);
    vst1q_f32(C + (size_t)2 * ldc + 0, c20); vst1q_f32(C + (size_t)2 * ldc + 4, c21);
    vst1q_f32(C + (size_t)3 * ldc + 0, c30); vst1q_f32(C + (size_t)3 * ldc + 4, c31);
    vst1q_f32(C + (size_t)4 * ldc + 0, c40); vst1q_f32(C + (size_t)4 * ldc + 4, c41);
    vst1q_f32(C + (size_t)5 * ldc + 0, c50); vst1q_f32(C + (size_t)5 * ldc + 4, c51);
    vst1q_f32(C + (size_t)6 * ldc + 0, c60); vst1q_f32(C + (size_t)6 * ldc + 4, c61);
    vst1q_f32(C + (size_t)7 * ldc + 0, c70); vst1q_f32(C + (size_t)7 * ldc + 4, c71);
}

static void uk_edge_8x8_neon(int mr, int nr, int kc, const float *A, int lda,
                             const float *Bp, float *C, int ldc, int accum) {
    float tmp[8 * 8];
    memset(tmp, 0, sizeof(tmp));
    if (accum) {
        for (int r = 0; r < mr; r++) {
            for (int c = 0; c < nr; c++) tmp[r * 8 + c] = C[(size_t)r * ldc + c];
        }
    }
    const float *ap[8];
    for (int r = 0; r < mr; r++) ap[r] = A + (size_t)r * lda;
    for (int r = mr; r < 8; r++) ap[r] = A;
    float32x4_t c0[8], c1[8];
    for (int r = 0; r < 8; r++) {
        c0[r] = vld1q_f32(tmp + r * 8 + 0);
        c1[r] = vld1q_f32(tmp + r * 8 + 4);
    }
    const float *bp = Bp;
    for (int k = 0; k < kc; k++) {
        float32x4_t b0 = vld1q_f32(bp + 0);
        float32x4_t b1 = vld1q_f32(bp + 4);
        for (int r = 0; r < 8; r++) {
            c0[r] = vfmaq_n_f32(c0[r], b0, ap[r][k]);
            c1[r] = vfmaq_n_f32(c1[r], b1, ap[r][k]);
        }
        bp += 8;
    }
    for (int r = 0; r < mr; r++) {
        vst1q_f32(tmp + r * 8 + 0, c0[r]);
        vst1q_f32(tmp + r * 8 + 4, c1[r]);
        for (int c = 0; c < nr; c++) C[(size_t)r * ldc + c] = tmp[r * 8 + c];
    }
}

static void sgemm_neon_nt(int M, int N, int K,
                          const float *A, int lda,
                          const float *B, int ldb,
                          float *C, int ldc,
                          const float *bias, int apply_silu) {
    float Bp[SGEMM_KC * 8];
    for (int k0 = 0; k0 < K; k0 += SGEMM_KC) {
        int kc = (k0 + SGEMM_KC <= K) ? SGEMM_KC : (K - k0);
        int accum = (k0 > 0);
        for (int n0 = 0; n0 < N; n0 += 8) {
            int nr = (n0 + 8 <= N) ? 8 : (N - n0);
            pack_b_panel_8(B, ldb, n0, nr, k0, kc, Bp);
            int m0 = 0;
            if (nr == 8) {
                for (; m0 + 8 <= M; m0 += 8) {
                    uk_8x8_neon(kc, A + (size_t)m0 * lda + k0, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, accum);
                }
            }
            for (; m0 < M; m0 += 8) {
                int mr = (m0 + 8 <= M) ? 8 : (M - m0);
                uk_edge_8x8_neon(mr, nr, kc, A + (size_t)m0 * lda + k0, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, accum);
            }
        }
    }
    if (bias && !apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            int j = 0;
            for (; j + 4 <= N; j += 4) vst1q_f32(row + j, vaddq_f32(vld1q_f32(row + j), vld1q_f32(bias + j)));
            for (; j < N; j++) row[j] += bias[j];
        }
    } else if (apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            if (bias) {
                for (int j = 0; j < N; j++) row[j] = silu_f(row[j] + bias[j]);
            } else {
                for (int j = 0; j < N; j++) row[j] = silu_f(row[j]);
            }
        }
    }
}

static void sgemm_neon_packed_b8(int M, int N, int K,
                                 const float *A, int lda,
                                 const float *Bp_all,
                                 float *C, int ldc) {
    int n_panels = (N + 7) / 8;
    for (int p = 0; p < n_panels; p++) {
        int n0 = p * 8;
        int nr = (n0 + 8 <= N) ? 8 : (N - n0);
        const float *Bp = Bp_all + (size_t)p * (size_t)K * 8;
        int m0 = 0;
        if (nr == 8) {
            for (; m0 + 8 <= M; m0 += 8) {
                uk_8x8_neon(K, A + (size_t)m0 * lda, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, 0);
            }
        }
        for (; m0 < M; m0 += 8) {
            int mr = (m0 + 8 <= M) ? 8 : (M - m0);
            uk_edge_8x8_neon(mr, nr, K, A + (size_t)m0 * lda, lda, Bp, C + (size_t)m0 * ldc + n0, ldc, 0);
        }
    }
}

#endif /* arch */
#endif /* !__APPLE__ */

/* ============================================================================
 * 5. Context structure & Unified SGEMM / Depthwise Conv dispatch
 * ============================================================================ */

struct aniterm_cpu_ctx {
    aniterm_v3_weights_t w;
    float lam;
    float keep_bias;
    int   n_threads;
    int   has_avx2;
    char  backend[64];

    /* Pre-packed masks_hat_c for non-Apple SIMD Oklab solver */
    float *masks_hat_c_packed;

    /* FiLM MLP scratch (allocated at create if w.use_film) */
    float *film_h;
    float *film_out;

    /* Grid geometry */
    int    rows;
    int    cols;
    int    fresh;
    size_t frame_bytes;

    /* Double-buffered 64B-aligned RGB input slots & temporal state */
    uint8_t *in_slots[2];
    uint8_t *prev_img;
    uint8_t *shared_shown;
    int64_t *prev_glyph;
    uint8_t *prev_fg;
    uint8_t *prev_bg;
    float   *age;
    float   *state; /* [Rh, Ch, unet_width] */

    /* Pre-allocated per-frame scratch buffers (zero malloc in render!) */
    float    *mu_lab;       /* [N, 3] */
    uint16_t *topk_idx;     /* [N, 32] */
    float    *topk_rel;     /* [N, 32] */
    float    *prev_rel;     /* [N] */

    float    *cell_proj_in; /* [N, width + 6] (also reused as colour_in) */
    float    *feat_x;       /* [N, width] */
    float    *blk_dw;       /* [max(N*width, Nh*unet_width)] */
    float    *blk_pw1;      /* [max(N*2*width, Nh*2*unet_width)] */
    float    *blk_pw2;      /* [max(N*width, Nh*unet_width)] */

    float    *u_in;         /* [Nh, unet_width] */
    float    *u_warped;     /* [Nh, unet_width] */
    float    *u_feat;       /* [Nh, unet_width] */
    float    *u_up_lo;      /* [Nh, width] */
    float    *flow_mid;     /* [Nh, flow_hidden] */
    float    *flow_raw;     /* [Nh, 3] */
    float    *gru_xh;       /* [Nh, 2*unet_width] */
    float    *gru_tmp;      /* [Nh, 2*unet_width] */
    float    *gru_gates;    /* [Nh, 2*unet_width] */
    float    *im2col;       /* tiled im2col buffer for unet_down & Flow2x */
    int       flow_row_chunk;

    float    *head_a;       /* [N, rerank_dim or basis_dim] */
    float    *head_b;       /* [N, rerank_dim] (only if use_rerank) */
    int32_t  *active_idx;   /* [N] */
    uint8_t  *held_flag;    /* [N] */
    float    *fg_lab_buf;   /* [N, 3] */
    float    *bg_lab_buf;   /* [N, 3] */
    float    *colour_h;     /* [N, colour_hidden] */
    float    *colour_out;   /* [N, 6] */

    /* Oklab & pixel_enc tile scratch (per-thread on non-Apple, single main-thread tile on Apple) */
    int       tile_workers;
    float    *oklab_xc;
    float    *oklab_u;
    float    *enc_patch;
    float    *enc0_buf;
};

static void sgemm_nt_st(const aniterm_cpu_ctx_t *ctx, int M, int N, int K,
                        const float *A, int lda, const float *B, int ldb,
                        float *C, int ldc, const float *bias, int apply_silu) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    (void)ctx;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
    if (bias && !apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            for (int j = 0; j < N; j++) row[j] += bias[j];
        }
    } else if (apply_silu) {
        for (int m = 0; m < M; m++) {
            float *row = C + (size_t)m * ldc;
            if (bias) {
                for (int j = 0; j < N; j++) row[j] = silu_f(row[j] + bias[j]);
            } else {
                for (int j = 0; j < N; j++) row[j] = silu_f(row[j]);
            }
        }
    }
#elif defined(ANITERM_ARCH_X86_64)
    if (ctx->has_avx2) {
        sgemm_avx2_nt(M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
    } else {
        sgemm_scalar_nt(M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
    }
#elif defined(ANITERM_ARCH_AARCH64)
    (void)ctx;
    sgemm_neon_nt(M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
#else
    (void)ctx;
    sgemm_scalar_nt(M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
#endif
}

#if !defined(__APPLE__)
typedef struct {
    const aniterm_cpu_ctx_t *ctx;
    int M, N, K, lda, ldb, ldc;
    const float *A, *B, *bias;
    float *C;
    int apply_silu;
} sgemm_mt_args_t;

static void sgemm_mt_worker(void *varg, int tid, int n_threads) {
    const sgemm_mt_args_t *a = (const sgemm_mt_args_t *)varg;
    int mr = 6;
#if defined(ANITERM_ARCH_AARCH64)
    mr = 8;
#endif
    int total_blocks = (a->M + mr - 1) / mr;
    int b0 = (total_blocks * tid) / n_threads;
    int b1 = (total_blocks * (tid + 1)) / n_threads;
    int m0 = b0 * mr;
    int m1 = b1 * mr;
    if (m1 > a->M) m1 = a->M;
    if (m0 >= m1) return;
    sgemm_nt_st(a->ctx, m1 - m0, a->N, a->K,
                a->A + (size_t)m0 * a->lda, a->lda,
                a->B, a->ldb,
                a->C + (size_t)m0 * a->ldc, a->ldc,
                a->bias, a->apply_silu);
}
#endif

static void sgemm_nt_mt(const aniterm_cpu_ctx_t *ctx, int M, int N, int K,
                        const float *A, int lda, const float *B, int ldb,
                        float *C, int ldc, const float *bias, int apply_silu) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    /* Accelerate cblas_sgemm MUST only run on the main inference thread (internally uses AMX + GCD). */
    sgemm_nt_st(ctx, M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
#else
    if (ctx->n_threads <= 1 || M < 16 || (size_t)M * (size_t)N * (size_t)K < 32768u) {
        sgemm_nt_st(ctx, M, N, K, A, lda, B, ldb, C, ldc, bias, apply_silu);
        return;
    }
    sgemm_mt_args_t args = { ctx, M, N, K, lda, ldb, ldc, A, B, bias, C, apply_silu };
    aniterm_pool_run(ctx->n_threads, sgemm_mt_worker, &args);
#endif
}

/* ============================================================================
 * 6. Vectorized Depthwise Convolutions (5x5 & 3x3 zero-pad, HWc weights)
 * ============================================================================ */

#if defined(ANITERM_ARCH_X86_64)
static ANITERM_AVX2_TARGET void dw_conv_worker_avx2(const float *x, const float *dw_w, const float *dw_b,
                                                    float *y, int H, int W, int C, int kh, int r0, int r1) {
    int pad = kh / 2;
    size_t row_stride = (size_t)W * (size_t)C;
    for (int r = r0; r < r1; r++) {
        int r_interior = (r >= pad && r < H - pad);
        for (int c = 0; c < W; c++) {
            float *dst = y + ((size_t)r * (size_t)W + (size_t)c) * (size_t)C;
            if (r_interior && c >= pad && c < W - pad) {
                int ch = 0;
                for (; ch + 32 <= C; ch += 32) {
                    __m256 a0 = _mm256_loadu_ps(dw_b + ch + 0);
                    __m256 a1 = _mm256_loadu_ps(dw_b + ch + 8);
                    __m256 a2 = _mm256_loadu_ps(dw_b + ch + 16);
                    __m256 a3 = _mm256_loadu_ps(dw_b + ch + 24);
                    int tap = 0;
                    for (int dr = -pad; dr <= pad; dr++) {
                        const float *xrow = x + (size_t)(r + dr) * row_stride + (size_t)(c - pad) * (size_t)C + ch;
                        for (int dc = 0; dc < kh; dc++, tap++) {
                            const float *src = xrow + (size_t)dc * (size_t)C;
                            const float *wt  = dw_w + (size_t)tap * (size_t)C + ch;
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 0),  _mm256_loadu_ps(wt + 0),  a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 8),  _mm256_loadu_ps(wt + 8),  a1);
                            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 16), _mm256_loadu_ps(wt + 16), a2);
                            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 24), _mm256_loadu_ps(wt + 24), a3);
                        }
                    }
                    _mm256_storeu_ps(dst + ch + 0,  a0);
                    _mm256_storeu_ps(dst + ch + 8,  a1);
                    _mm256_storeu_ps(dst + ch + 16, a2);
                    _mm256_storeu_ps(dst + ch + 24, a3);
                }
                for (; ch + 8 <= C; ch += 8) {
                    __m256 a0 = _mm256_loadu_ps(dw_b + ch);
                    int tap = 0;
                    for (int dr = -pad; dr <= pad; dr++) {
                        const float *xrow = x + (size_t)(r + dr) * row_stride + (size_t)(c - pad) * (size_t)C + ch;
                        for (int dc = 0; dc < kh; dc++, tap++) {
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xrow + (size_t)dc * (size_t)C),
                                                 _mm256_loadu_ps(dw_w + (size_t)tap * (size_t)C + ch), a0);
                        }
                    }
                    _mm256_storeu_ps(dst + ch, a0);
                }
                for (; ch < C; ch++) {
                    float acc = dw_b[ch];
                    int tap = 0;
                    for (int dr = -pad; dr <= pad; dr++) {
                        const float *xrow = x + (size_t)(r + dr) * row_stride + (size_t)(c - pad) * (size_t)C + ch;
                        for (int dc = 0; dc < kh; dc++, tap++) acc += xrow[(size_t)dc * (size_t)C] * dw_w[(size_t)tap * (size_t)C + ch];
                    }
                    dst[ch] = acc;
                }
            } else {
                memcpy(dst, dw_b, (size_t)C * sizeof(float));
                for (int dr = -pad; dr <= pad; dr++) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= H) continue;
                    int tap_base = (dr + pad) * kh;
                    for (int dc = -pad; dc <= pad; dc++) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= W) continue;
                        const float *src = x + ((size_t)rr * (size_t)W + (size_t)cc) * (size_t)C;
                        const float *wt  = dw_w + (size_t)(tap_base + dc + pad) * (size_t)C;
                        int ch = 0;
                        for (; ch + 8 <= C; ch += 8) {
                            _mm256_storeu_ps(dst + ch, _mm256_fmadd_ps(_mm256_loadu_ps(src + ch),
                                                                       _mm256_loadu_ps(wt + ch),
                                                                       _mm256_loadu_ps(dst + ch)));
                        }
                        for (; ch < C; ch++) dst[ch] += src[ch] * wt[ch];
                    }
                }
            }
        }
    }
}
#endif

static inline void dw_accum_row_scalar(float *dst, const float *src, const float *w, int C) {
#if defined(ANITERM_ARCH_AARCH64)
    int c = 0;
    for (; c + 4 <= C; c += 4) {
        float32x4_t d = vld1q_f32(dst + c);
        float32x4_t s = vld1q_f32(src + c);
        float32x4_t k = vld1q_f32(w + c);
        vst1q_f32(dst + c, vfmaq_f32(d, s, k));
    }
    for (; c < C; c++) dst[c] += src[c] * w[c];
#else
    for (int c = 0; c < C; c++) dst[c] += src[c] * w[c];
#endif
}

typedef struct {
    const float *x;
    const float *dw_w;
    const float *dw_b;
    float       *y;
    int          H, W, C, kh; /* kh = 3 or 5 */
    int          has_avx2;
} dw_conv_args_t;

static void dw_conv_worker(void *varg, int tid, int n_threads) {
    const dw_conv_args_t *a = (const dw_conv_args_t *)varg;
    int H = a->H, W = a->W, C = a->C, kh = a->kh;
    int r0 = (H * tid) / n_threads;
    int r1 = (H * (tid + 1)) / n_threads;
#if defined(ANITERM_ARCH_X86_64)
    if (a->has_avx2) {
        dw_conv_worker_avx2(a->x, a->dw_w, a->dw_b, a->y, H, W, C, kh, r0, r1);
        return;
    }
#endif
    int pad = kh / 2;
    size_t row_stride = (size_t)W * (size_t)C;
    for (int r = r0; r < r1; r++) {
        int r_interior = (r >= pad && r < H - pad);
        for (int c = 0; c < W; c++) {
            float *dst = a->y + ((size_t)r * (size_t)W + (size_t)c) * (size_t)C;
            memcpy(dst, a->dw_b, (size_t)C * sizeof(float));
            if (r_interior && c >= pad && c < W - pad) {
                int tap = 0;
                for (int dr = -pad; dr <= pad; dr++) {
                    const float *xrow = a->x + (size_t)(r + dr) * row_stride + (size_t)(c - pad) * (size_t)C;
                    for (int dc = 0; dc < kh; dc++, tap++) {
                        dw_accum_row_scalar(dst, xrow + (size_t)dc * (size_t)C, a->dw_w + (size_t)tap * (size_t)C, C);
                    }
                }
            } else {
                for (int dr = -pad; dr <= pad; dr++) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= H) continue;
                    int tap_base = (dr + pad) * kh;
                    for (int dc = -pad; dc <= pad; dc++) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= W) continue;
                        dw_accum_row_scalar(dst, a->x + ((size_t)rr * (size_t)W + (size_t)cc) * (size_t)C,
                                            a->dw_w + (size_t)(tap_base + dc + pad) * (size_t)C, C);
                    }
                }
            }
        }
    }
}

static void run_dw_conv(const aniterm_cpu_ctx_t *ctx, const float *x, const float *dw_w, const float *dw_b,
                        float *y, int H, int W, int C, int kh) {
    dw_conv_args_t args = { x, dw_w, dw_b, y, H, W, C, kh, ctx->has_avx2 };
    if (ctx->n_threads <= 1 || H < 4 || (size_t)H * (size_t)W * (size_t)C < 8192u) {
        dw_conv_worker(&args, 0, 1);
    } else {
        aniterm_pool_run(ctx->n_threads, dw_conv_worker, &args);
    }
}

/* ============================================================================
 * 7. Stage 1: Zero-DRAM Tile-Local Oklab Solver
 * ============================================================================ */

#if defined(ANITERM_ARCH_X86_64)
static ANITERM_AVX2_TARGET void oklab_extract_cell_avx2(const uint8_t *cur, int W, int row, int col,
                                                        float *xcL, float *xcA, float *xcB,
                                                        float mu_out[3], float *energy_out) {
    float lr[72], lg[72], lb[72];
    for (int pr = 0; pr < 12; pr++) {
        const uint8_t *src = cur + ((size_t)(row * 12 + pr) * (size_t)W + (size_t)col * 6) * 3;
        int base = pr * 6;
        for (int pc = 0; pc < 6; pc++) {
            lr[base + pc] = g_lut_lin[src[pc * 3 + 0]];
            lg[base + pc] = g_lut_lin[src[pc * 3 + 1]];
            lb[base + pc] = g_lut_lin[src[pc * 3 + 2]];
        }
    }
    float pL[72], pA[72], pB[72];
    __m256 sL = _mm256_setzero_ps(), sA = _mm256_setzero_ps(), sB = _mm256_setzero_ps();
    for (int p = 0; p < 72; p += 8) {
        __m256 r = _mm256_loadu_ps(lr + p);
        __m256 g = _mm256_loadu_ps(lg + p);
        __m256 b = _mm256_loadu_ps(lb + p);
        __m256 l_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.4122214708f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.5363325363f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.0514459929f), b))));
        __m256 m_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.2119034982f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.6806995451f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.1073969566f), b))));
        __m256 s_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.0883024619f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.2817188376f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.6299787005f), b))));
        __m256 vL = _mm256_fmadd_ps(_mm256_set1_ps(0.2104542553f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(0.7936177850f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(-0.0040720468f), s_)));
        __m256 vA = _mm256_fmadd_ps(_mm256_set1_ps(1.9779984951f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(-2.4285922050f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(0.4505937099f), s_)));
        __m256 vB = _mm256_fmadd_ps(_mm256_set1_ps(0.0259040371f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(0.7827717662f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(-0.8086757660f), s_)));
        _mm256_storeu_ps(pL + p, vL);
        _mm256_storeu_ps(pA + p, vA);
        _mm256_storeu_ps(pB + p, vB);
        sL = _mm256_add_ps(sL, vL);
        sA = _mm256_add_ps(sA, vA);
        sB = _mm256_add_ps(sB, vB);
    }
    float muL = hsum_avx2(sL) * (1.0f / 72.0f);
    float muA = hsum_avx2(sA) * (1.0f / 72.0f);
    float muB = hsum_avx2(sB) * (1.0f / 72.0f);
    mu_out[0] = muL; mu_out[1] = muA; mu_out[2] = muB;

    __m256 vmuL = _mm256_set1_ps(muL), vmuA = _mm256_set1_ps(muA), vmuB = _mm256_set1_ps(muB);
    __m256 ven = _mm256_setzero_ps();
    for (int p = 0; p < 72; p += 8) {
        __m256 dL = _mm256_sub_ps(_mm256_loadu_ps(pL + p), vmuL);
        __m256 dA = _mm256_sub_ps(_mm256_loadu_ps(pA + p), vmuA);
        __m256 dB = _mm256_sub_ps(_mm256_loadu_ps(pB + p), vmuB);
        _mm256_storeu_ps(xcL + p, dL);
        _mm256_storeu_ps(xcA + p, dA);
        _mm256_storeu_ps(xcB + p, dB);
        ven = _mm256_fmadd_ps(dL, dL, _mm256_fmadd_ps(dA, dA, _mm256_fmadd_ps(dB, dB, ven)));
    }
    *energy_out = hsum_avx2(ven);
}

static ANITERM_AVX2_TARGET void oklab_reduce_cell_avx2(aniterm_cpu_ctx_t *ctx, int cell, float energy,
                                                       const float *uL, const float *uA, const float *uB,
                                                       float u_lam) {
    int G = ctx->w.n_glyphs;
    int k_eff = (G < ANITERM_TOPK_MAX) ? G : ANITERM_TOPK_MAX;
    int64_t pg = ctx->fresh ? -1 : ctx->prev_glyph[cell];
    float prev_rmse = 0.0f;

    float top_rmse[ANITERM_TOPK_MAX];
    uint16_t top_idx[ANITERM_TOPK_MAX];
    __m256d vsum = _mm256_setzero_pd();
    __m256d vsumsq = _mm256_setzero_pd();
    double sum = 0.0, sumsq = 0.0;

    float worst_val = -1.0f;
    uint16_t worst_g = 0;
    int worst_pos = 0;

    __m256 ven = _mm256_set1_ps(energy);
    __m256 vinv72 = _mm256_set1_ps(1.0f / 72.0f);
    __m256 vzero = _mm256_setzero_ps();

    int g = 0;
    for (; g < k_eff; g++) {
        float exp_e = uL[g] * uL[g] + uA[g] * uA[g] + uB[g] * uB[g];
        float sq = energy - exp_e;
        float rmse = sqrtf((sq > 0.0f ? sq : 0.0f) * (1.0f / 72.0f));
        sum += (double)rmse;
        sumsq += (double)rmse * (double)rmse;
        if (g == pg) prev_rmse = rmse;
        top_rmse[g] = rmse;
        top_idx[g] = (uint16_t)g;
        if (rmse > worst_val || (rmse == worst_val && (uint16_t)g > worst_g)) {
            worst_val = rmse; worst_g = (uint16_t)g; worst_pos = g;
        }
    }

    __m256 vworst = _mm256_set1_ps(worst_val);
    for (; g + 8 <= G; g += 8) {
        __m256 a = _mm256_loadu_ps(uL + g);
        __m256 b = _mm256_loadu_ps(uA + g);
        __m256 c = _mm256_loadu_ps(uB + g);
        __m256 ee = _mm256_fmadd_ps(a, a, _mm256_fmadd_ps(b, b, _mm256_mul_ps(c, c)));
        __m256 sq = _mm256_max_ps(_mm256_sub_ps(ven, ee), vzero);
        __m256 rm = _mm256_sqrt_ps(_mm256_mul_ps(sq, vinv72));

        __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(rm));
        __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(rm, 1));
        vsum   = _mm256_add_pd(vsum, _mm256_add_pd(dlo, dhi));
        vsumsq = _mm256_fmadd_pd(dlo, dlo, _mm256_fmadd_pd(dhi, dhi, vsumsq));

        int mask = _mm256_movemask_ps(_mm256_cmp_ps(rm, vworst, _CMP_LT_OQ));
        int has_pg = (pg >= g && pg < g + 8);
        if (mask || has_pg) {
            float rbuf[8];
            _mm256_storeu_ps(rbuf, rm);
            if (has_pg) prev_rmse = rbuf[pg - g];
            if (mask) {
                for (int i = 0; i < 8; i++) {
                    float rmse = rbuf[i];
                    if (rmse < worst_val) {
                        top_rmse[worst_pos] = rmse;
                        top_idx[worst_pos] = (uint16_t)(g + i);
                        float nv = top_rmse[0];
                        uint16_t ng = top_idx[0];
                        int np = 0;
                        for (int k = 1; k < k_eff; k++) {
                            if (top_rmse[k] > nv || (top_rmse[k] == nv && top_idx[k] > ng)) {
                                nv = top_rmse[k]; ng = top_idx[k]; np = k;
                            }
                        }
                        worst_val = nv; worst_g = ng; worst_pos = np;
                        vworst = _mm256_set1_ps(worst_val);
                    }
                }
            }
        }
    }
    double sd[4], sqd[4];
    _mm256_storeu_pd(sd, vsum);
    _mm256_storeu_pd(sqd, vsumsq);
    sum   += sd[0] + sd[1] + sd[2] + sd[3];
    sumsq += sqd[0] + sqd[1] + sqd[2] + sqd[3];

    for (; g < G; g++) {
        float exp_e = uL[g] * uL[g] + uA[g] * uA[g] + uB[g] * uB[g];
        float sq = energy - exp_e;
        float rmse = sqrtf((sq > 0.0f ? sq : 0.0f) * (1.0f / 72.0f));
        sum += (double)rmse;
        sumsq += (double)rmse * (double)rmse;
        if (g == pg) prev_rmse = rmse;
        if (rmse < worst_val) {
            top_rmse[worst_pos] = rmse;
            top_idx[worst_pos] = (uint16_t)g;
            float nv = top_rmse[0];
            uint16_t ng = top_idx[0];
            int np = 0;
            for (int k = 1; k < k_eff; k++) {
                if (top_rmse[k] > nv || (top_rmse[k] == nv && top_idx[k] > ng)) {
                    nv = top_rmse[k]; ng = top_idx[k]; np = k;
                }
            }
            worst_val = nv; worst_g = ng; worst_pos = np;
        }
    }

    double var = (sumsq - (sum * sum) / (double)G) / (double)(G - 1);
    float std_rmse = (float)sqrt(var > 0.0 ? var : 0.0);
    float min1 = FLT_MAX, min2 = FLT_MAX;
    for (int k = 0; k < k_eff; k++) {
        float v = top_rmse[k];
        if (v < min1) { min2 = min1; min1 = v; }
        else if (v < min2) { min2 = v; }
    }
    float inv_denom = 1.0f / (std_rmse + 1e-3f);
    uint16_t *dst_i = ctx->topk_idx + (size_t)cell * ANITERM_TOPK_MAX;
    float    *dst_r = ctx->topk_rel + (size_t)cell * ANITERM_TOPK_MAX;
    for (int k = 0; k < k_eff; k++) {
        dst_i[k] = top_idx[k];
        float r = (top_rmse[k] - min1) * inv_denom;
        dst_r[k] = (r > 0.0f) ? r : 0.0f;
    }
    float prev_rel = (pg >= 0 && pg < G) ? fmaxf((prev_rmse - min1) * inv_denom, 0.0f) : 0.0f;
    ctx->prev_rel[cell] = prev_rel;

    int stride = ctx->w.width + 6;
    float *sum_dst = ctx->cell_proj_in + (size_t)cell * (size_t)stride + (size_t)ctx->w.width;
    float age_c = ctx->fresh ? 0.0f : ctx->age[cell];
    sum_dst[0] = min1 * 10.0f;
    sum_dst[1] = std_rmse * 10.0f;
    sum_dst[2] = (min2 - min1) * 10.0f;
    sum_dst[3] = fminf(prev_rel, 10.0f) * (1.0f / 5.0f);
    sum_dst[4] = log1pf(fmaxf(age_c, 0.0f)) * (1.0f / 3.0f);
    sum_dst[5] = u_lam;
}
#endif

static void oklab_extract_cell(const uint8_t *cur, int W, int row, int col,
                               float *xcL, float *xcA, float *xcB,
                               float mu_out[3], float *energy_out) {
    float pL[72], pA[72], pB[72];
    float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;
    for (int pr = 0; pr < 12; pr++) {
        const uint8_t *src = cur + ((size_t)(row * 12 + pr) * (size_t)W + (size_t)col * 6) * 3;
        int base = pr * 6;
        for (int pc = 0; pc < 6; pc++) {
            float L, A, B;
            linear_to_oklab3(g_lut_lin[src[pc * 3 + 0]], g_lut_lin[src[pc * 3 + 1]], g_lut_lin[src[pc * 3 + 2]],
                             &L, &A, &B);
            pL[base + pc] = L;
            pA[base + pc] = A;
            pB[base + pc] = B;
            sumL += L;
            sumA += A;
            sumB += B;
        }
    }
    float muL = sumL * (1.0f / 72.0f);
    float muA = sumA * (1.0f / 72.0f);
    float muB = sumB * (1.0f / 72.0f);
    mu_out[0] = muL;
    mu_out[1] = muA;
    mu_out[2] = muB;

    float energy = 0.0f;
    for (int p = 0; p < 72; p++) {
        float dL = pL[p] - muL;
        float dA = pA[p] - muA;
        float dB = pB[p] - muB;
        xcL[p] = dL;
        xcA[p] = dA;
        xcB[p] = dB;
        energy += dL * dL + dA * dA + dB * dB;
    }
    *energy_out = energy;
}

static void oklab_reduce_cell(aniterm_cpu_ctx_t *ctx, int cell, float energy,
                              const float *uL, const float *uA, const float *uB,
                              float u_lam) {
    int G = ctx->w.n_glyphs;
    int k_eff = (G < ANITERM_TOPK_MAX) ? G : ANITERM_TOPK_MAX;
    int64_t pg = ctx->fresh ? -1 : ctx->prev_glyph[cell];
    float prev_rmse = 0.0f;

    float top_rmse[ANITERM_TOPK_MAX];
    uint16_t top_idx[ANITERM_TOPK_MAX];
    double sum = 0.0;
    double sumsq = 0.0;

    float worst_val = -1.0f;
    uint16_t worst_g = 0;
    int worst_pos = 0;

    for (int g = 0; g < k_eff; g++) {
        float exp_e = uL[g] * uL[g] + uA[g] * uA[g] + uB[g] * uB[g];
        float sq = energy - exp_e;
        float rmse = sqrtf((sq > 0.0f ? sq : 0.0f) * (1.0f / 72.0f));
        sum += (double)rmse;
        sumsq += (double)rmse * (double)rmse;
        if (g == pg) prev_rmse = rmse;
        top_rmse[g] = rmse;
        top_idx[g] = (uint16_t)g;
        if (rmse > worst_val || (rmse == worst_val && (uint16_t)g > worst_g)) {
            worst_val = rmse;
            worst_g = (uint16_t)g;
            worst_pos = g;
        }
    }
    for (int g = k_eff; g < G; g++) {
        float exp_e = uL[g] * uL[g] + uA[g] * uA[g] + uB[g] * uB[g];
        float sq = energy - exp_e;
        float rmse = sqrtf((sq > 0.0f ? sq : 0.0f) * (1.0f / 72.0f));
        sum += (double)rmse;
        sumsq += (double)rmse * (double)rmse;
        if (g == pg) prev_rmse = rmse;
        /* Monotonically increasing g: ties always favour smaller existing index, so strict < only. */
        if (rmse < worst_val) {
            top_rmse[worst_pos] = rmse;
            top_idx[worst_pos] = (uint16_t)g;
            float nv = top_rmse[0];
            uint16_t ng = top_idx[0];
            int np = 0;
            for (int k = 1; k < k_eff; k++) {
                if (top_rmse[k] > nv || (top_rmse[k] == nv && top_idx[k] > ng)) {
                    nv = top_rmse[k];
                    ng = top_idx[k];
                    np = k;
                }
            }
            worst_val = nv;
            worst_g = ng;
            worst_pos = np;
        }
    }

    double var = (sumsq - (sum * sum) / (double)G) / (double)(G - 1);
    float std_rmse = (float)sqrt(var > 0.0 ? var : 0.0);

    float min1 = FLT_MAX, min2 = FLT_MAX;
    for (int k = 0; k < k_eff; k++) {
        float v = top_rmse[k];
        if (v < min1) { min2 = min1; min1 = v; }
        else if (v < min2) { min2 = v; }
    }
    float inv_denom = 1.0f / (std_rmse + 1e-3f);

    uint16_t *dst_i = ctx->topk_idx + (size_t)cell * ANITERM_TOPK_MAX;
    float    *dst_r = ctx->topk_rel + (size_t)cell * ANITERM_TOPK_MAX;
    for (int k = 0; k < k_eff; k++) {
        dst_i[k] = top_idx[k];
        float r = (top_rmse[k] - min1) * inv_denom;
        dst_r[k] = (r > 0.0f) ? r : 0.0f;
    }

    float prev_rel = (pg >= 0 && pg < G) ? fmaxf((prev_rmse - min1) * inv_denom, 0.0f) : 0.0f;
    ctx->prev_rel[cell] = prev_rel;

    int stride = ctx->w.width + 6;
    float *sum_dst = ctx->cell_proj_in + (size_t)cell * (size_t)stride + (size_t)ctx->w.width;
    float age_c = ctx->fresh ? 0.0f : ctx->age[cell];
    sum_dst[0] = min1 * 10.0f;
    sum_dst[1] = std_rmse * 10.0f;
    sum_dst[2] = (min2 - min1) * 10.0f;
    sum_dst[3] = fminf(prev_rel, 10.0f) * (1.0f / 5.0f);
    sum_dst[4] = log1pf(fmaxf(age_c, 0.0f)) * (1.0f / 3.0f);
    sum_dst[5] = u_lam;
}

#if defined(__APPLE__)

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const uint8_t     *cur;
    float             *xc;
    float             *u;
    float             *energies;
    int                c0;
    int                cnt;
    float              u_lam;
} oklab_mac_args_t;

static void oklab_mac_extract_worker(void *varg, int tid, int n_threads) {
    oklab_mac_args_t *a = (oklab_mac_args_t *)varg;
    int W = a->ctx->cols * 6;
    int cols = a->ctx->cols;
    int t0 = (a->cnt * tid) / n_threads;
    int t1 = (a->cnt * (tid + 1)) / n_threads;
    for (int t = t0; t < t1; t++) {
        int cell = a->c0 + t;
        int r = cell / cols, c = cell % cols;
        float *xc = a->xc + (size_t)(t * 3) * 72;
        oklab_extract_cell(a->cur, W, r, c, xc, xc + 72, xc + 144,
                           a->ctx->mu_lab + (size_t)cell * 3, &a->energies[t]);
    }
}

static void oklab_mac_reduce_worker(void *varg, int tid, int n_threads) {
    oklab_mac_args_t *a = (oklab_mac_args_t *)varg;
    int G = a->ctx->w.n_glyphs;
    int t0 = (a->cnt * tid) / n_threads;
    int t1 = (a->cnt * (tid + 1)) / n_threads;
    for (int t = t0; t < t1; t++) {
        int cell = a->c0 + t;
        const float *u = a->u + (size_t)(t * 3) * (size_t)G;
        oklab_reduce_cell(a->ctx, cell, a->energies[t], u, u + G, u + 2 * G, a->u_lam);
    }
}

static void run_oklab_solver(aniterm_cpu_ctx_t *ctx, const uint8_t *cur, float u_lam) {
    int N = ctx->rows * ctx->cols;
    int G = ctx->w.n_glyphs;
    float energies[ANITERM_OKLAB_TILE_MAC];
    for (int c0 = 0; c0 < N; c0 += ANITERM_OKLAB_TILE_MAC) {
        int cnt = (c0 + ANITERM_OKLAB_TILE_MAC <= N) ? ANITERM_OKLAB_TILE_MAC : (N - c0);
        oklab_mac_args_t args = { ctx, cur, ctx->oklab_xc, ctx->oklab_u, energies, c0, cnt, u_lam };
        if (ctx->n_threads > 1 && cnt >= 32) {
            aniterm_pool_run(ctx->n_threads, oklab_mac_extract_worker, &args);
        } else {
            oklab_mac_extract_worker(&args, 0, 1);
        }
        /* Main inference thread ONLY for Apple Accelerate cblas_sgemm */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    cnt * 3, G, 72, 1.0f, ctx->oklab_xc, 72, ctx->w.masks_hat_c, 72, 0.0f, ctx->oklab_u, G);
        if (ctx->n_threads > 1 && cnt >= 32) {
            aniterm_pool_run(ctx->n_threads, oklab_mac_reduce_worker, &args);
        } else {
            oklab_mac_reduce_worker(&args, 0, 1);
        }
    }
}

#else

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const uint8_t     *cur;
    float              u_lam;
} oklab_cpu_args_t;

static void oklab_cpu_worker(void *varg, int tid, int n_threads) {
    oklab_cpu_args_t *a = (oklab_cpu_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    int N = ctx->rows * ctx->cols;
    int cols = ctx->cols;
    int W = cols * 6;
    int G = ctx->w.n_glyphs;
    int c_start = (N * tid) / n_threads;
    int c_end   = (N * (tid + 1)) / n_threads;

    size_t xc_stride = (size_t)(3 * ANITERM_OKLAB_TILE_CPU) * 72;
    size_t u_stride  = (size_t)(3 * ANITERM_OKLAB_TILE_CPU) * (size_t)G;
    float *xc = ctx->oklab_xc + (size_t)tid * xc_stride;
    float *u  = ctx->oklab_u  + (size_t)tid * u_stride;
    float energies[ANITERM_OKLAB_TILE_CPU];

    for (int c0 = c_start; c0 < c_end; c0 += ANITERM_OKLAB_TILE_CPU) {
        int cnt = (c0 + ANITERM_OKLAB_TILE_CPU <= c_end) ? ANITERM_OKLAB_TILE_CPU : (c_end - c0);
        for (int t = 0; t < cnt; t++) {
            int cell = c0 + t;
            int r = cell / cols, c = cell % cols;
            float *xct = xc + (size_t)(t * 3) * 72;
#if defined(ANITERM_ARCH_X86_64)
            if (ctx->has_avx2) {
                oklab_extract_cell_avx2(a->cur, W, r, c, xct, xct + 72, xct + 144,
                                        ctx->mu_lab + (size_t)cell * 3, &energies[t]);
            } else {
                oklab_extract_cell(a->cur, W, r, c, xct, xct + 72, xct + 144,
                                   ctx->mu_lab + (size_t)cell * 3, &energies[t]);
            }
#else
            oklab_extract_cell(a->cur, W, r, c, xct, xct + 72, xct + 144,
                               ctx->mu_lab + (size_t)cell * 3, &energies[t]);
#endif
        }
#if defined(ANITERM_ARCH_X86_64)
        if (ctx->has_avx2 && ctx->masks_hat_c_packed) {
            sgemm_avx2_packed_b16(cnt * 3, G, 72, xc, 72, ctx->masks_hat_c_packed, u, G);
        } else {
            sgemm_scalar_nt(cnt * 3, G, 72, xc, 72, ctx->w.masks_hat_c, 72, u, G, NULL, 0);
        }
#elif defined(ANITERM_ARCH_AARCH64)
        if (ctx->masks_hat_c_packed) {
            sgemm_neon_packed_b8(cnt * 3, G, 72, xc, 72, ctx->masks_hat_c_packed, u, G);
        } else {
            sgemm_neon_nt(cnt * 3, G, 72, xc, 72, ctx->w.masks_hat_c, 72, u, G, NULL, 0);
        }
#else
        sgemm_scalar_nt(cnt * 3, G, 72, xc, 72, ctx->w.masks_hat_c, 72, u, G, NULL, 0);
#endif
        for (int t = 0; t < cnt; t++) {
            const float *ut = u + (size_t)(t * 3) * (size_t)G;
#if defined(ANITERM_ARCH_X86_64)
            if (ctx->has_avx2) {
                oklab_reduce_cell_avx2(ctx, c0 + t, energies[t], ut, ut + G, ut + 2 * G, a->u_lam);
            } else {
                oklab_reduce_cell(ctx, c0 + t, energies[t], ut, ut + G, ut + 2 * G, a->u_lam);
            }
#else
            oklab_reduce_cell(ctx, c0 + t, energies[t], ut, ut + G, ut + 2 * G, a->u_lam);
#endif
        }
    }
}

static void run_oklab_solver(aniterm_cpu_ctx_t *ctx, const uint8_t *cur, float u_lam) {
    oklab_cpu_args_t args = { ctx, cur, u_lam };
    if (ctx->n_threads <= 1 || ctx->rows * ctx->cols < 16) {
        oklab_cpu_worker(&args, 0, 1);
    } else {
        aniterm_pool_run(ctx->n_threads, oklab_cpu_worker, &args);
    }
}

#endif

/* ============================================================================
 * 8. Stage 2: Tiled pixel_enc.0 (3x3 s3 + SiLU) + pixel_enc.2 (4x2 s4x2)
 *    Writes directly into cell_proj_in[cell, 0..width-1] (stride = width + 6)
 * ============================================================================ */

static void pack_enc0_cell_patches(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown,
                                   int W, int row, int col, float *dst8x81) {
    int y0 = row * 12;
    int x0 = col * 6;
    for (int kr = 0; kr < 4; kr++) {
        for (int kc = 0; kc < 2; kc++) {
            float *p = dst8x81 + (size_t)(kr * 2 + kc) * 81;
            int py = y0 + kr * 3;
            int px = x0 + kc * 3;
            for (int tr = 0; tr < 3; tr++) {
                size_t row_off = ((size_t)(py + tr) * (size_t)W + (size_t)px) * 3;
                const uint8_t *crp = cur   + row_off;
                const uint8_t *prp = prev  + row_off;
                const uint8_t *srp = shown + row_off;
                for (int tc = 0; tc < 3; tc++) {
                    float *d = p + (tr * 3 + tc) * 9;
                    uint8_t cr = crp[tc * 3 + 0], cg = crp[tc * 3 + 1], cb = crp[tc * 3 + 2];
                    uint8_t pr = prp[tc * 3 + 0], pg = prp[tc * 3 + 1], pb = prp[tc * 3 + 2];
                    uint8_t sr = srp[tc * 3 + 0], sg = srp[tc * 3 + 1], sb = srp[tc * 3 + 2];
                    d[0] = g_lut_2m1[cr];
                    d[1] = g_lut_2m1[cg];
                    d[2] = g_lut_2m1[cb];
                    d[3] = g_lut_u2f[cr] - g_lut_u2f[pr];
                    d[4] = g_lut_u2f[cg] - g_lut_u2f[pg];
                    d[5] = g_lut_u2f[cb] - g_lut_u2f[pb];
                    d[6] = g_lut_u2f[cr] - g_lut_u2f[sr];
                    d[7] = g_lut_u2f[cg] - g_lut_u2f[sg];
                    d[8] = g_lut_u2f[cb] - g_lut_u2f[sb];
                }
            }
        }
    }
}

#if defined(__APPLE__)

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const uint8_t     *cur, *prev, *shown;
    int                c0, cnt;
} enc_mac_pack_args_t;

static void enc_mac_pack_worker(void *varg, int tid, int n_threads) {
    enc_mac_pack_args_t *a = (enc_mac_pack_args_t *)varg;
    int cols = a->ctx->cols;
    int W = cols * 6;
    int t0 = (a->cnt * tid) / n_threads;
    int t1 = (a->cnt * (tid + 1)) / n_threads;
    for (int t = t0; t < t1; t++) {
        int cell = a->c0 + t;
        pack_enc0_cell_patches(a->cur, a->prev, a->shown, W, cell / cols, cell % cols,
                               a->ctx->enc_patch + (size_t)t * (8 * 81));
    }
}

static void run_pixel_enc(aniterm_cpu_ctx_t *ctx, const uint8_t *cur, const uint8_t *prev, const uint8_t *shown) {
    int N = ctx->rows * ctx->cols;
    int enc0_co = ctx->w.enc0_co;
    int width = ctx->w.width;
    int ldc = width + 6;
    for (int c0 = 0; c0 < N; c0 += ANITERM_ENC_TILE_MAC) {
        int cnt = (c0 + ANITERM_ENC_TILE_MAC <= N) ? ANITERM_ENC_TILE_MAC : (N - c0);
        enc_mac_pack_args_t pargs = { ctx, cur, prev, shown, c0, cnt };
        if (ctx->n_threads > 1 && cnt >= 32) {
            aniterm_pool_run(ctx->n_threads, enc_mac_pack_worker, &pargs);
        } else {
            enc_mac_pack_worker(&pargs, 0, 1);
        }
        /* Main thread ONLY for Accelerate cblas_sgemm */
        sgemm_nt_st(ctx, cnt * 8, enc0_co, 81, ctx->enc_patch, 81,
                    ctx->w.enc0_w, 81, ctx->enc0_buf, enc0_co, ctx->w.enc0_b, 1);
        sgemm_nt_st(ctx, cnt, width, 8 * enc0_co, ctx->enc0_buf, 8 * enc0_co,
                    ctx->w.enc2_w, 8 * enc0_co, ctx->cell_proj_in + (size_t)c0 * (size_t)ldc, ldc,
                    ctx->w.enc2_b, 0);
    }
}

#else

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const uint8_t     *cur, *prev, *shown;
} enc_cpu_args_t;

static void enc_cpu_worker(void *varg, int tid, int n_threads) {
    enc_cpu_args_t *a = (enc_cpu_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    int N = ctx->rows * ctx->cols;
    int cols = ctx->cols;
    int W = cols * 6;
    int enc0_co = ctx->w.enc0_co;
    int width = ctx->w.width;
    int ldc = width + 6;
    int c_start = (N * tid) / n_threads;
    int c_end   = (N * (tid + 1)) / n_threads;

    float *patch = ctx->enc_patch + (size_t)tid * (size_t)(ANITERM_ENC_TILE_CPU * 8 * 81);
    float *e0buf = ctx->enc0_buf  + (size_t)tid * (size_t)(ANITERM_ENC_TILE_CPU * 8 * enc0_co);

    for (int c0 = c_start; c0 < c_end; c0 += ANITERM_ENC_TILE_CPU) {
        int cnt = (c0 + ANITERM_ENC_TILE_CPU <= c_end) ? ANITERM_ENC_TILE_CPU : (c_end - c0);
        for (int t = 0; t < cnt; t++) {
            int cell = c0 + t;
            pack_enc0_cell_patches(a->cur, a->prev, a->shown, W, cell / cols, cell % cols,
                                   patch + (size_t)t * (8 * 81));
        }
        sgemm_nt_st(ctx, cnt * 8, enc0_co, 81, patch, 81,
                    ctx->w.enc0_w, 81, e0buf, enc0_co, ctx->w.enc0_b, 1);
        sgemm_nt_st(ctx, cnt, width, 8 * enc0_co, e0buf, 8 * enc0_co,
                    ctx->w.enc2_w, 8 * enc0_co, ctx->cell_proj_in + (size_t)c0 * (size_t)ldc, ldc,
                    ctx->w.enc2_b, 0);
    }
}

static void run_pixel_enc(aniterm_cpu_ctx_t *ctx, const uint8_t *cur, const uint8_t *prev, const uint8_t *shown) {
    enc_cpu_args_t args = { ctx, cur, prev, shown };
    if (ctx->n_threads <= 1 || ctx->rows * ctx->cols < 16) {
        enc_cpu_worker(&args, 0, 1);
    } else {
        aniterm_pool_run(ctx->n_threads, enc_cpu_worker, &args);
    }
}

#endif

/* ============================================================================
 * 9. ConvNeXtV2Block, FiLM, U-Net Down/Up, Flow2x, DWConvGRUCell
 * ============================================================================ */

static void run_film_mlp(aniterm_cpu_ctx_t *ctx, float u_lam) {
    const aniterm_v3_weights_t *w = &ctx->w;
    if (!w->use_film) return;
    int fh = w->film_hidden;
    int fo = w->film_out_dim;
    for (int i = 0; i < fh; i++) {
        ctx->film_h[i] = silu_f(w->film0_w[i] * u_lam + w->film0_b[i]);
    }
    for (int o = 0; o < fo; o++) {
        const float *row = w->film2_w + (size_t)o * (size_t)fh;
        float acc = w->film2_b[o];
        for (int i = 0; i < fh; i++) acc += row[i] * ctx->film_h[i];
        ctx->film_out[o] = acc;
    }
}

typedef struct {
    float       *x;
    const float *y;
    const float *gamma;
    const float *film_scale;
    const float *film_shift;
    int          N, C;
} block_res_args_t;

static void block_res_worker(void *varg, int tid, int n_threads) {
    const block_res_args_t *a = (const block_res_args_t *)varg;
    int p0 = (a->N * tid) / n_threads;
    int p1 = (a->N * (tid + 1)) / n_threads;
    int C = a->C;
    if (a->film_scale) {
        for (int p = p0; p < p1; p++) {
            float *xp = a->x + (size_t)p * (size_t)C;
            const float *yp = a->y + (size_t)p * (size_t)C;
            for (int c = 0; c < C; c++) {
                float fy = yp[c] * (1.0f + a->film_scale[c]) + a->film_shift[c];
                xp[c] += a->gamma[c] * fy;
            }
        }
    } else {
        for (int p = p0; p < p1; p++) {
            float *xp = a->x + (size_t)p * (size_t)C;
            const float *yp = a->y + (size_t)p * (size_t)C;
            for (int c = 0; c < C; c++) {
                xp[c] += a->gamma[c] * yp[c];
            }
        }
    }
}

static void run_convnext_block(aniterm_cpu_ctx_t *ctx, const aniterm_v3_block_t *blk,
                               float *x, int H, int W,
                               const float *film_scale, const float *film_shift) {
    int N = H * W;
    int C = blk->c;
    run_dw_conv(ctx, x, blk->dw_w, blk->dw_b, ctx->blk_dw, H, W, C, 5);
    sgemm_nt_mt(ctx, N, 2 * C, C, ctx->blk_dw, C, blk->pw1_w, C, ctx->blk_pw1, 2 * C, blk->pw1_b, 1);
    sgemm_nt_mt(ctx, N, C, 2 * C, ctx->blk_pw1, 2 * C, blk->pw2_w, 2 * C, ctx->blk_pw2, C, blk->pw2_b, 0);
    block_res_args_t rargs = { x, ctx->blk_pw2, blk->gamma, film_scale, film_shift, N, C };
    if (ctx->n_threads <= 1 || N < 64) block_res_worker(&rargs, 0, 1);
    else aniterm_pool_run(ctx->n_threads, block_res_worker, &rargs);
}

static void run_unet_down(aniterm_cpu_ctx_t *ctx) {
    int R = ctx->rows, C = ctx->cols;
    int Rh = (R + 1) / 2, Ch = (C + 1) / 2;
    int W_net = ctx->w.width, Cu = ctx->w.unet_width;
    int K = 4 * W_net;
    int rchunk = ctx->flow_row_chunk;
    for (int rh0 = 0; rh0 < Rh; rh0 += rchunk) {
        int rh1 = (rh0 + rchunk <= Rh) ? (rh0 + rchunk) : Rh;
        int m_rows = (rh1 - rh0) * Ch;
        for (int rh = rh0; rh < rh1; rh++) {
            for (int ch = 0; ch < Ch; ch++) {
                float *dst = ctx->im2col + ((size_t)(rh - rh0) * (size_t)Ch + (size_t)ch) * (size_t)K;
                for (int kr = 0; kr < 2; kr++) {
                    int sr = rh * 2 + kr;
                    for (int kc = 0; kc < 2; kc++) {
                        int sc = ch * 2 + kc;
                        float *d = dst + (size_t)(kr * 2 + kc) * (size_t)W_net;
                        if (sr < R && sc < C) {
                            memcpy(d, ctx->feat_x + ((size_t)sr * (size_t)C + (size_t)sc) * (size_t)W_net,
                                   (size_t)W_net * sizeof(float));
                        } else {
                            memset(d, 0, (size_t)W_net * sizeof(float));
                        }
                    }
                }
            }
        }
        sgemm_nt_mt(ctx, m_rows, Cu, K, ctx->im2col, K, ctx->w.unet_down_w, K,
                    ctx->u_in + (size_t)rh0 * (size_t)Ch * (size_t)Cu, Cu, ctx->w.unet_down_b, 0);
    }
}

static void run_conv3x3_pad1(aniterm_cpu_ctx_t *ctx, const float *in, int H, int W, int Ci,
                             const float *weight, const float *bias, int Co,
                             float *out, int apply_silu) {
    int K = 9 * Ci;
    int rchunk = ctx->flow_row_chunk;
    for (int r0 = 0; r0 < H; r0 += rchunk) {
        int r1 = (r0 + rchunk <= H) ? (r0 + rchunk) : H;
        int m_rows = (r1 - r0) * W;
        for (int r = r0; r < r1; r++) {
            for (int c = 0; c < W; c++) {
                float *dst = ctx->im2col + ((size_t)(r - r0) * (size_t)W + (size_t)c) * (size_t)K;
                for (int dr = -1; dr <= 1; dr++) {
                    int rr = r + dr;
                    for (int dc = -1; dc <= 1; dc++) {
                        int cc = c + dc;
                        float *d = dst + (size_t)((dr + 1) * 3 + (dc + 1)) * (size_t)Ci;
                        if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
                            memcpy(d, in + ((size_t)rr * (size_t)W + (size_t)cc) * (size_t)Ci,
                                   (size_t)Ci * sizeof(float));
                        } else {
                            memset(d, 0, (size_t)Ci * sizeof(float));
                        }
                    }
                }
            }
        }
        sgemm_nt_mt(ctx, m_rows, Co, K, ctx->im2col, K, weight, K,
                    out + (size_t)r0 * (size_t)W * (size_t)Co, Co, bias, apply_silu);
    }
}

typedef struct {
    const float *state;
    const float *flow_raw;
    float       *warped;
    int          Rh, Ch, Cu;
} flow_warp_args_t;

static void flow_warp_worker(void *varg, int tid, int n_threads) {
    const flow_warp_args_t *a = (const flow_warp_args_t *)varg;
    int Rh = a->Rh, Ch = a->Ch, Cu = a->Cu;
    int r0 = (Rh * tid) / n_threads;
    int r1 = (Rh * (tid + 1)) / n_threads;
    float scale_x = 6.0f / (float)(Ch > 1 ? Ch : 1);
    float scale_y = 6.0f / (float)(Rh > 1 ? Rh : 1);
    float lim_x   = 1.0f - 1.0f / (float)(Ch > 1 ? Ch : 1);
    float lim_y   = 1.0f - 1.0f / (float)(Rh > 1 ? Rh : 1);
    float inv_Ch2 = 2.0f / (float)Ch;
    float inv_Rh2 = 2.0f / (float)Rh;

    for (int rh = r0; rh < r1; rh++) {
        float ys = ((float)rh + 0.5f) * inv_Rh2 - 1.0f;
        for (int ch = 0; ch < Ch; ch++) {
            size_t pos = (size_t)rh * (size_t)Ch + (size_t)ch;
            const float *fr = a->flow_raw + pos * 3;
            float dx = tanhf(fr[0]) * scale_x;
            float dy = tanhf(fr[1]) * scale_y;
            float conf = sigmoid_f(fr[2]);

            float xs = ((float)ch + 0.5f) * inv_Ch2 - 1.0f;
            float gx = xs + dx;
            if (gx < -lim_x) gx = -lim_x; else if (gx > lim_x) gx = lim_x;
            float gy = ys + dy;
            if (gy < -lim_y) gy = -lim_y; else if (gy > lim_y) gy = lim_y;

            /* Exact PyTorch grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False) */
            float ix = ((gx + 1.0f) * (float)Ch - 1.0f) * 0.5f;
            float iy = ((gy + 1.0f) * (float)Rh - 1.0f) * 0.5f;
            int ix_nw = (int)floorf(ix);
            int iy_nw = (int)floorf(iy);
            int ix_ne = ix_nw + 1;
            int iy_sw = iy_nw + 1;
            float fx = ix - (float)ix_nw;
            float fy = iy - (float)iy_nw;

            float w_nw = (1.0f - fx) * (1.0f - fy);
            float w_ne = fx * (1.0f - fy);
            float w_sw = (1.0f - fx) * fy;
            float w_se = fx * fy;

            const float *p_nw = (iy_nw >= 0 && iy_nw < Rh && ix_nw >= 0 && ix_nw < Ch)
                                ? a->state + ((size_t)iy_nw * (size_t)Ch + (size_t)ix_nw) * (size_t)Cu : NULL;
            const float *p_ne = (iy_nw >= 0 && iy_nw < Rh && ix_ne >= 0 && ix_ne < Ch)
                                ? a->state + ((size_t)iy_nw * (size_t)Ch + (size_t)ix_ne) * (size_t)Cu : NULL;
            const float *p_sw = (iy_sw >= 0 && iy_sw < Rh && ix_nw >= 0 && ix_nw < Ch)
                                ? a->state + ((size_t)iy_sw * (size_t)Ch + (size_t)ix_nw) * (size_t)Cu : NULL;
            const float *p_se = (iy_sw >= 0 && iy_sw < Rh && ix_ne >= 0 && ix_ne < Ch)
                                ? a->state + ((size_t)iy_sw * (size_t)Ch + (size_t)ix_ne) * (size_t)Cu : NULL;

            float *dst = a->warped + pos * (size_t)Cu;
            if (p_nw && p_ne && p_sw && p_se) {
                for (int c = 0; c < Cu; c++) {
                    dst[c] = (w_nw * p_nw[c] + w_ne * p_ne[c] + w_sw * p_sw[c] + w_se * p_se[c]) * conf;
                }
            } else {
                for (int c = 0; c < Cu; c++) {
                    float v = 0.0f;
                    if (p_nw) v += w_nw * p_nw[c];
                    if (p_ne) v += w_ne * p_ne[c];
                    if (p_sw) v += w_sw * p_sw[c];
                    if (p_se) v += w_se * p_se[c];
                    dst[c] = v * conf;
                }
            }
        }
    }
}

static void run_flow2x(aniterm_cpu_ctx_t *ctx) {
    int Rh = (ctx->rows + 1) / 2, Ch = (ctx->cols + 1) / 2;
    int Cu = ctx->w.unet_width;
    if (ctx->fresh) {
        memset(ctx->u_warped, 0, (size_t)Rh * (size_t)Ch * (size_t)Cu * sizeof(float));
        return;
    }
    run_conv3x3_pad1(ctx, ctx->u_in, Rh, Ch, Cu,
                     ctx->w.flow0_w, ctx->w.flow0_b, ctx->w.flow_hidden, ctx->flow_mid, 1);
    run_conv3x3_pad1(ctx, ctx->flow_mid, Rh, Ch, ctx->w.flow_hidden,
                     ctx->w.flow2_w, ctx->w.flow2_b, 3, ctx->flow_raw, 0);
    flow_warp_args_t wargs = { ctx->state, ctx->flow_raw, ctx->u_warped, Rh, Ch, Cu };
    if (ctx->n_threads <= 1 || Rh < 4) flow_warp_worker(&wargs, 0, 1);
    else aniterm_pool_run(ctx->n_threads, flow_warp_worker, &wargs);
}

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    int Nh, Cu;
} gru_elem_args_t;

static void gru_gates_sig_worker(void *varg, int tid, int n_threads) {
    const gru_elem_args_t *a = (const gru_elem_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    int Nh = a->Nh, Cu = a->Cu, Cu2 = 2 * Cu;
    int p0 = (Nh * tid) / n_threads;
    int p1 = (Nh * (tid + 1)) / n_threads;
    for (int p = p0; p < p1; p++) {
        float *gp = ctx->gru_gates + (size_t)p * (size_t)Cu2;
        float *xhp = ctx->gru_xh + (size_t)p * (size_t)Cu2;
        const float *wp = ctx->u_warped + (size_t)p * (size_t)Cu;
        for (int c = 0; c < Cu; c++) {
            gp[c] = sigmoid_f(gp[c]);           /* z */
            float rv = sigmoid_f(gp[Cu + c]);   /* r */
            xhp[Cu + c] = rv * wp[c];           /* r * warped */
        }
    }
}

static void gru_update_worker(void *varg, int tid, int n_threads) {
    const gru_elem_args_t *a = (const gru_elem_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    int Nh = a->Nh, Cu = a->Cu, Cu2 = 2 * Cu;
    int p0 = (Nh * tid) / n_threads;
    int p1 = (Nh * (tid + 1)) / n_threads;
    for (int p = p0; p < p1; p++) {
        const float *zp = ctx->gru_gates + (size_t)p * (size_t)Cu2;
        const float *wp = ctx->u_warped + (size_t)p * (size_t)Cu;
        float *fp = ctx->u_feat + (size_t)p * (size_t)Cu;
        float *sp = ctx->state + (size_t)p * (size_t)Cu;
        for (int c = 0; c < Cu; c++) {
            float z = zp[c];
            float n = tanhf(fp[c]);
            float ns = (1.0f - z) * wp[c] + z * n;
            fp[c] = ns;
            sp[c] = ns;
        }
    }
}

static void run_dw_conv_gru(aniterm_cpu_ctx_t *ctx) {
    int Rh = (ctx->rows + 1) / 2, Ch = (ctx->cols + 1) / 2;
    int Nh = Rh * Ch;
    int Cu = ctx->w.unet_width;
    int Cu2 = 2 * Cu;

    /* 1. Pack xh = [u_in, warped] */
    for (int p = 0; p < Nh; p++) {
        float *dst = ctx->gru_xh + (size_t)p * (size_t)Cu2;
        memcpy(dst, ctx->u_in + (size_t)p * (size_t)Cu, (size_t)Cu * sizeof(float));
        memcpy(dst + Cu, ctx->u_warped + (size_t)p * (size_t)Cu, (size_t)Cu * sizeof(float));
    }

    /* 2. Gates: dw_gates 3x3 zero-pad -> pw_gates -> sigmoid(z, r) */
    run_dw_conv(ctx, ctx->gru_xh, ctx->w.gru_dw_gates_w, ctx->w.gru_dw_gates_b, ctx->gru_tmp, Rh, Ch, Cu2, 3);
    sgemm_nt_mt(ctx, Nh, Cu2, Cu2, ctx->gru_tmp, Cu2, ctx->w.gru_pw_gates_w, Cu2,
                ctx->gru_gates, Cu2, ctx->w.gru_pw_gates_b, 0);

    /* 3. Compute z, r = sigmoid(...) and build xrh = [u_in, r * warped] in-place in gru_xh */
    gru_elem_args_t gargs = { ctx, Nh, Cu };
    if (ctx->n_threads <= 1 || Nh < 64) gru_gates_sig_worker(&gargs, 0, 1);
    else aniterm_pool_run(ctx->n_threads, gru_gates_sig_worker, &gargs);

    /* 4. Candidate: dw_cand 3x3 zero-pad on [u_in, r * warped] -> pw_cand -> tanh */
    run_dw_conv(ctx, ctx->gru_xh, ctx->w.gru_dw_cand_w, ctx->w.gru_dw_cand_b, ctx->gru_tmp, Rh, Ch, Cu2, 3);
    sgemm_nt_mt(ctx, Nh, Cu, Cu2, ctx->gru_tmp, Cu2, ctx->w.gru_pw_cand_w, Cu2,
                ctx->u_feat, Cu, ctx->w.gru_pw_cand_b, 0);

    /* 5. next_state = (1 - z) * warped + z * tanh(cand); store to both u_feat and ctx->state */
    if (ctx->n_threads <= 1 || Nh < 64) gru_update_worker(&gargs, 0, 1);
    else aniterm_pool_run(ctx->n_threads, gru_update_worker, &gargs);
}

typedef struct {
    const float *src; /* [Rh, Ch, W_net] */
    float       *dst; /* [R, C, W_net] (skip-add in place!) */
    int          Rh, Ch, R, C, W_net;
} upsample_add_args_t;

static void upsample_add_worker(void *varg, int tid, int n_threads) {
    const upsample_add_args_t *a = (const upsample_add_args_t *)varg;
    int Rh = a->Rh, Ch = a->Ch, R = a->R, C = a->C, W_net = a->W_net;
    int r0 = (R * tid) / n_threads;
    int r1 = (R * (tid + 1)) / n_threads;
    float scale_y = (float)Rh / (float)R;
    float scale_x = (float)Ch / (float)C;
    float max_y = (float)(Rh - 1);
    float max_x = (float)(Ch - 1);

    for (int r = r0; r < r1; r++) {
        float sy = ((float)r + 0.5f) * scale_y - 0.5f;
        if (sy < 0.0f) sy = 0.0f; else if (sy > max_y) sy = max_y;
        int y0 = (int)sy;
        int y1 = (y0 + 1 < Rh) ? (y0 + 1) : (Rh - 1);
        float fy = sy - (float)y0;
        float omy = 1.0f - fy;

        for (int c = 0; c < C; c++) {
            float sx = ((float)c + 0.5f) * scale_x - 0.5f;
            if (sx < 0.0f) sx = 0.0f; else if (sx > max_x) sx = max_x;
            int x0 = (int)sx;
            int x1 = (x0 + 1 < Ch) ? (x0 + 1) : (Ch - 1);
            float fx = sx - (float)x0;
            float omx = 1.0f - fx;

            float w00 = omy * omx, w01 = omy * fx, w10 = fy * omx, w11 = fy * fx;
            const float *p00 = a->src + ((size_t)y0 * (size_t)Ch + (size_t)x0) * (size_t)W_net;
            const float *p01 = a->src + ((size_t)y0 * (size_t)Ch + (size_t)x1) * (size_t)W_net;
            const float *p10 = a->src + ((size_t)y1 * (size_t)Ch + (size_t)x0) * (size_t)W_net;
            const float *p11 = a->src + ((size_t)y1 * (size_t)Ch + (size_t)x1) * (size_t)W_net;
            float *out = a->dst + ((size_t)r * (size_t)C + (size_t)c) * (size_t)W_net;
            for (int k = 0; k < W_net; k++) {
                out[k] += w00 * p00[k] + w01 * p01[k] + w10 * p10[k] + w11 * p11[k];
            }
        }
    }
}

/* ============================================================================
 * 10. Stage 7 & 8: Candidate Scoring, Hold Gating, Colour MLP & Shown Render
 * ============================================================================ */

static inline int cand_beats(float logit, int g, float best_logit, int best_g, int G) {
    return (best_g == G) || (logit > best_logit) || (logit == best_logit && g < best_g);
}

#if defined(ANITERM_ARCH_X86_64)
static ANITERM_AVX2_TARGET float eval_rerank_score_avx2(const aniterm_v3_weights_t *w,
                                                        const float *cell_h, const float *cell_out,
                                                        int g, float rel, int is_prev,
                                                        float e0, float e1, float keep_val) {
    int rr = w->rerank_dim;
    float r_pos = (rel > 0.0f) ? rel : 0.0f;
    float rc    = (r_pos < 10.0f) ? r_pos : 10.0f;
    float inv_r = 1.0f / (1.0f + r_pos);
    const float *ch_g   = w->cand_h + (size_t)g * (size_t)rr;
    const float *w_rel  = w->w_rel;
    const float *w_inv  = w->w_inv;
    const float *w_prev = w->w_prev;
    __m256 vrc = _mm256_set1_ps(rc);
    __m256 vir = _mm256_set1_ps(inv_r);
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    if (is_prev) {
        for (; d + 8 <= rr; d += 8) {
            __m256 z = _mm256_add_ps(_mm256_loadu_ps(cell_h + d), _mm256_loadu_ps(ch_g + d));
            z = _mm256_fmadd_ps(_mm256_loadu_ps(w_rel + d), vrc, z);
            z = _mm256_fmadd_ps(_mm256_loadu_ps(w_inv + d), vir, z);
            z = _mm256_add_ps(z, _mm256_loadu_ps(w_prev + d));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(cell_out + d), silu_avx2(z), acc);
        }
    } else {
        for (; d + 8 <= rr; d += 8) {
            __m256 z = _mm256_add_ps(_mm256_loadu_ps(cell_h + d), _mm256_loadu_ps(ch_g + d));
            z = _mm256_fmadd_ps(_mm256_loadu_ps(w_rel + d), vrc, z);
            z = _mm256_fmadd_ps(_mm256_loadu_ps(w_inv + d), vir, z);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(cell_out + d), silu_avx2(z), acc);
        }
    }
    float nl = hsum_avx2(acc);
    for (; d < rr; d++) {
        float z = cell_h[d] + ch_g[d] + w_rel[d] * rc + w_inv[d] * inv_r + (is_prev ? w_prev[d] : 0.0f);
        nl += cell_out[d] * silu_f(z);
    }
    return -w->prior_scale * rel + e0 * rel + e1 * inv_r + nl + (is_prev ? keep_val : 0.0f);
}

static ANITERM_AVX2_TARGET void oklab_recover_fg_bg_avx2(const uint8_t *cur, int W, int row, int col,
                                                         const float *gm, float muL, float muA, float muB,
                                                         float wfg, float wbg,
                                                         float *fg_dst, float *bg_dst) {
    float lr[72], lg[72], lb[72];
    for (int pr = 0; pr < 12; pr++) {
        const uint8_t *src = cur + ((size_t)(row * 12 + pr) * (size_t)W + (size_t)col * 6) * 3;
        int base = pr * 6;
        for (int pc = 0; pc < 6; pc++) {
            lr[base + pc] = g_lut_lin[src[pc * 3 + 0]];
            lg[base + pc] = g_lut_lin[src[pc * 3 + 1]];
            lb[base + pc] = g_lut_lin[src[pc * 3 + 2]];
        }
    }
    __m256 vmuL = _mm256_set1_ps(muL), vmuA = _mm256_set1_ps(muA), vmuB = _mm256_set1_ps(muB);
    __m256 sL = _mm256_setzero_ps(), sA = _mm256_setzero_ps(), sB = _mm256_setzero_ps();
    for (int p = 0; p < 72; p += 8) {
        __m256 r = _mm256_loadu_ps(lr + p);
        __m256 g = _mm256_loadu_ps(lg + p);
        __m256 b = _mm256_loadu_ps(lb + p);
        __m256 l_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.4122214708f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.5363325363f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.0514459929f), b))));
        __m256 m_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.2119034982f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.6806995451f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.1073969566f), b))));
        __m256 s_ = cbrtf_avx2(_mm256_fmadd_ps(_mm256_set1_ps(0.0883024619f), r,
                               _mm256_fmadd_ps(_mm256_set1_ps(0.2817188376f), g,
                                               _mm256_mul_ps(_mm256_set1_ps(0.6299787005f), b))));
        __m256 vL = _mm256_fmadd_ps(_mm256_set1_ps(0.2104542553f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(0.7936177850f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(-0.0040720468f), s_)));
        __m256 vA = _mm256_fmadd_ps(_mm256_set1_ps(1.9779984951f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(-2.4285922050f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(0.4505937099f), s_)));
        __m256 vB = _mm256_fmadd_ps(_mm256_set1_ps(0.0259040371f), l_,
                    _mm256_fmadd_ps(_mm256_set1_ps(0.7827717662f), m_,
                                    _mm256_mul_ps(_mm256_set1_ps(-0.8086757660f), s_)));
        __m256 vm = _mm256_loadu_ps(gm + p);
        sL = _mm256_fmadd_ps(_mm256_sub_ps(vL, vmuL), vm, sL);
        sA = _mm256_fmadd_ps(_mm256_sub_ps(vA, vmuA), vm, sA);
        sB = _mm256_fmadd_ps(_mm256_sub_ps(vB, vmuB), vm, sB);
    }
    float s1L = hsum_avx2(sL), s1A = hsum_avx2(sA), s1B = hsum_avx2(sB);
    fg_dst[0] = muL + wfg * s1L; fg_dst[1] = muA + wfg * s1A; fg_dst[2] = muB + wfg * s1B;
    bg_dst[0] = muL + wbg * s1L; bg_dst[1] = muA + wbg * s1A; bg_dst[2] = muB + wbg * s1B;
}
#endif

static inline float eval_rerank_score(const aniterm_v3_weights_t *w,
                                      const float *cell_h, const float *cell_out,
                                      int g, float rel, int is_prev,
                                      float e0, float e1, float keep_val) {
    int rr = w->rerank_dim;
    float r_pos = (rel > 0.0f) ? rel : 0.0f;
    float rc    = (r_pos < 10.0f) ? r_pos : 10.0f;
    float inv_r = 1.0f / (1.0f + r_pos);
    const float *ch_g = w->cand_h + (size_t)g * (size_t)rr;
    const float *w_rel = w->w_rel;
    const float *w_inv = w->w_inv;
    const float *w_prev = w->w_prev;
    float nl = 0.0f;
    if (is_prev) {
        for (int d = 0; d < rr; d++) {
            float z = cell_h[d] + ch_g[d] + w_rel[d] * rc + w_inv[d] * inv_r + w_prev[d];
            nl += cell_out[d] * silu_f(z);
        }
    } else {
        for (int d = 0; d < rr; d++) {
            float z = cell_h[d] + ch_g[d] + w_rel[d] * rc + w_inv[d] * inv_r;
            nl += cell_out[d] * silu_f(z);
        }
    }
    return -w->prior_scale * rel + e0 * rel + e1 * inv_r + nl + (is_prev ? keep_val : 0.0f);
}

static inline float eval_spatial_score(const aniterm_v3_weights_t *w,
                                       const float *sp_emb,
                                       int g, float rel, int is_prev,
                                       float e0, float e1, float keep_val) {
    int bd = w->basis_dim;
    float r_pos = (rel > 0.0f) ? rel : 0.0f;
    float inv_r = 1.0f / (1.0f + r_pos);
    const float *mb_g = w->mask_basis_t + (size_t)g * (size_t)bd;
    float sdot = 0.0f;
    for (int d = 0; d < bd; d++) sdot += sp_emb[d] * mb_g[d];
    return -w->prior_scale * rel + e0 * rel + e1 * inv_r + sdot + (is_prev ? keep_val : 0.0f);
}

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const uint8_t     *cur;
    int64_t           *out_glyph;
    uint8_t           *out_fg;
    uint8_t           *out_bg;
} pick_args_t;

static void pick_score_worker(void *varg, int tid, int n_threads) {
    pick_args_t *a = (pick_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    const aniterm_v3_weights_t *w = &ctx->w;
    int N = ctx->rows * ctx->cols;
    int cols = ctx->cols;
    int W = cols * 6;
    int W_net = w->width;
    int G = w->n_glyphs;
    int k_eff = (G < ANITERM_TOPK_MAX) ? G : ANITERM_TOPK_MAX;

    int c0 = (N * tid) / n_threads;
    int c1 = (N * (tid + 1)) / n_threads;

    const float *ew0 = w->err_mod_w;
    const float *ew1 = w->err_mod_w + W_net;
    const float *kw  = w->keep_w;
    const float *hw  = w->hold_w;
    float eb0 = w->err_mod_b[0], eb1 = w->err_mod_b[1];
    float kb  = w->keep_b[0], hb = w->hold_b[0];

    for (int cell = c0; cell < c1; cell++) {
        const float *hid = ctx->feat_x + (size_t)cell * (size_t)W_net;

        /* Compute hold first; if held, skip candidate scoring & Oklab recovery completely! */
        float hold_val = hb;
        for (int k = 0; k < W_net; k++) hold_val += hid[k] * hw[k];

        int64_t pg = ctx->fresh ? -1 : ctx->prev_glyph[cell];
        int held = (pg >= 0 && pg < G && hold_val > 0.0f);
        ctx->held_flag[cell] = (uint8_t)held;

        if (held) {
            a->out_glyph[cell] = pg;
            a->out_fg[(size_t)cell * 3 + 0] = ctx->prev_fg[(size_t)cell * 3 + 0];
            a->out_fg[(size_t)cell * 3 + 1] = ctx->prev_fg[(size_t)cell * 3 + 1];
            a->out_fg[(size_t)cell * 3 + 2] = ctx->prev_fg[(size_t)cell * 3 + 2];
            a->out_bg[(size_t)cell * 3 + 0] = ctx->prev_bg[(size_t)cell * 3 + 0];
            a->out_bg[(size_t)cell * 3 + 1] = ctx->prev_bg[(size_t)cell * 3 + 1];
            a->out_bg[(size_t)cell * 3 + 2] = ctx->prev_bg[(size_t)cell * 3 + 2];
            ctx->age[cell] += 1.0f;
            continue;
        }

        float e0 = eb0, e1 = eb1, keep_raw = kb;
        for (int k = 0; k < W_net; k++) {
            float hk = hid[k];
            e0 += hk * ew0[k];
            e1 += hk * ew1[k];
            keep_raw += hk * kw[k];
        }
        float keep_val = ANITERM_V3_KEEP_MAX * sigmoid_f(keep_raw) + ctx->keep_bias;

        const uint16_t *idx_row = ctx->topk_idx + (size_t)cell * ANITERM_TOPK_MAX;
        const float    *rel_row = ctx->topk_rel + (size_t)cell * ANITERM_TOPK_MAX;
        float best_logit = -FLT_MAX;
        int best_g = G;
        int saw_prev = 0;

        if (w->use_rerank) {
            const float *ch = ctx->head_a + (size_t)cell * (size_t)w->rerank_dim;
            const float *co = ctx->head_b + (size_t)cell * (size_t)w->rerank_dim;
            for (int k = 0; k < k_eff; k++) {
                int g = (int)idx_row[k];
                int is_prev = (g == pg);
                if (is_prev) saw_prev = 1;
#if defined(ANITERM_ARCH_X86_64)
                float logit = ctx->has_avx2
                    ? eval_rerank_score_avx2(w, ch, co, g, rel_row[k], is_prev, e0, e1, keep_val)
                    : eval_rerank_score(w, ch, co, g, rel_row[k], is_prev, e0, e1, keep_val);
#else
                float logit = eval_rerank_score(w, ch, co, g, rel_row[k], is_prev, e0, e1, keep_val);
#endif
                if (cand_beats(logit, g, best_logit, best_g, G)) {
                    best_logit = logit;
                    best_g = g;
                }
            }
            if (!saw_prev && pg >= 0 && pg < G) {
                int g = (int)pg;
#if defined(ANITERM_ARCH_X86_64)
                float logit = ctx->has_avx2
                    ? eval_rerank_score_avx2(w, ch, co, g, ctx->prev_rel[cell], 1, e0, e1, keep_val)
                    : eval_rerank_score(w, ch, co, g, ctx->prev_rel[cell], 1, e0, e1, keep_val);
#else
                float logit = eval_rerank_score(w, ch, co, g, ctx->prev_rel[cell], 1, e0, e1, keep_val);
#endif
                if (cand_beats(logit, g, best_logit, best_g, G)) {
                    best_logit = logit;
                    best_g = g;
                }
            }
        } else {
            const float *sp = ctx->head_a + (size_t)cell * (size_t)w->basis_dim;
            for (int k = 0; k < k_eff; k++) {
                int g = (int)idx_row[k];
                int is_prev = (g == pg);
                if (is_prev) saw_prev = 1;
                float logit = eval_spatial_score(w, sp, g, rel_row[k], is_prev, e0, e1, keep_val);
                if (cand_beats(logit, g, best_logit, best_g, G)) {
                    best_logit = logit;
                    best_g = g;
                }
            }
            if (!saw_prev && pg >= 0 && pg < G) {
                int g = (int)pg;
                float logit = eval_spatial_score(w, sp, g, ctx->prev_rel[cell], 1, e0, e1, keep_val);
                if (cand_beats(logit, g, best_logit, best_g, G)) {
                    best_logit = logit;
                    best_g = g;
                }
            }
        }

        if (best_g >= G) best_g = 0;
        a->out_glyph[cell] = (int64_t)best_g;

        /* Recover exact (fg_lab, bg_lab) for chosen glyph */
        const float *mu = ctx->mu_lab + (size_t)cell * 3;
        float muL = mu[0], muA = mu[1], muB = mu[2];
        float *fg_dst = ctx->fg_lab_buf + (size_t)cell * 3;
        float *bg_dst = ctx->bg_lab_buf + (size_t)cell * 3;

        if (w->ok_inv_det[best_g] == 0.0f) {
            fg_dst[0] = muL; fg_dst[1] = muA; fg_dst[2] = muB;
            bg_dst[0] = muL; bg_dst[1] = muA; bg_dst[2] = muB;
        } else {
            int row = cell / cols, col = cell % cols;
            const float *gm = w->masks + (size_t)best_g * 72;
            float wfg = w->w_fg[best_g];
            float wbg = w->w_bg[best_g];
#if defined(ANITERM_ARCH_X86_64)
            if (ctx->has_avx2) {
                oklab_recover_fg_bg_avx2(a->cur, W, row, col, gm, muL, muA, muB, wfg, wbg, fg_dst, bg_dst);
            } else
#endif
            {
                float s1L = 0.0f, s1A = 0.0f, s1B = 0.0f;
                for (int pr = 0; pr < 12; pr++) {
                    const uint8_t *src = a->cur + ((size_t)(row * 12 + pr) * (size_t)W + (size_t)col * 6) * 3;
                    const float *mr = gm + pr * 6;
                    for (int pc = 0; pc < 6; pc++) {
                        float L, A, B;
                        linear_to_oklab3(g_lut_lin[src[pc * 3 + 0]], g_lut_lin[src[pc * 3 + 1]],
                                         g_lut_lin[src[pc * 3 + 2]], &L, &A, &B);
                        float m = mr[pc];
                        s1L += (L - muL) * m;
                        s1A += (A - muA) * m;
                        s1B += (B - muB) * m;
                    }
                }
                fg_dst[0] = muL + wfg * s1L;
                fg_dst[1] = muA + wfg * s1A;
                fg_dst[2] = muB + wfg * s1B;
                bg_dst[0] = muL + wbg * s1L;
                bg_dst[1] = muA + wbg * s1A;
                bg_dst[2] = muB + wbg * s1B;
            }
        }
    }
}

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    int                n_active;
    const int64_t     *out_glyph;
    uint8_t           *out_fg;
    uint8_t           *out_bg;
} apply_colour_args_t;

static void apply_colour_render_worker(void *varg, int tid, int n_threads) {
    apply_colour_args_t *a = (apply_colour_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    const aniterm_v3_weights_t *w = &ctx->w;
    int cols = ctx->cols;
    int W = cols * 6;
    int i0 = (a->n_active * tid) / n_threads;
    int i1 = (a->n_active * (tid + 1)) / n_threads;
    const float *cs = w->colour_scale;

    for (int i = i0; i < i1; i++) {
        int cell = ctx->active_idx[i];
        const float *raw = ctx->colour_out + (size_t)i * 6;
        const float *fg_l = ctx->fg_lab_buf + (size_t)cell * 3;
        const float *bg_l = ctx->bg_lab_buf + (size_t)cell * 3;
        float df0 = tanhf(raw[0]) * cs[0];
        float df1 = tanhf(raw[1]) * cs[1];
        float df2 = tanhf(raw[2]) * cs[2];
        float db0 = tanhf(raw[3]) * cs[3];
        float db1 = tanhf(raw[4]) * cs[4];
        float db2 = tanhf(raw[5]) * cs[5];

        uint8_t fg_u8[3], bg_u8[3];
        oklab_to_srgb_u8(fg_l[0] + df0, fg_l[1] + df1, fg_l[2] + df2, fg_u8);
        oklab_to_srgb_u8(bg_l[0] + db0, bg_l[1] + db1, bg_l[2] + db2, bg_u8);

        int chosen = (int)a->out_glyph[cell];
        a->out_fg[(size_t)cell * 3 + 0] = fg_u8[0];
        a->out_fg[(size_t)cell * 3 + 1] = fg_u8[1];
        a->out_fg[(size_t)cell * 3 + 2] = fg_u8[2];
        a->out_bg[(size_t)cell * 3 + 0] = bg_u8[0];
        a->out_bg[(size_t)cell * 3 + 1] = bg_u8[1];
        a->out_bg[(size_t)cell * 3 + 2] = bg_u8[2];

        ctx->prev_glyph[cell] = (int64_t)chosen;
        ctx->prev_fg[(size_t)cell * 3 + 0] = fg_u8[0];
        ctx->prev_fg[(size_t)cell * 3 + 1] = fg_u8[1];
        ctx->prev_fg[(size_t)cell * 3 + 2] = fg_u8[2];
        ctx->prev_bg[(size_t)cell * 3 + 0] = bg_u8[0];
        ctx->prev_bg[(size_t)cell * 3 + 1] = bg_u8[1];
        ctx->prev_bg[(size_t)cell * 3 + 2] = bg_u8[2];
        ctx->age[cell] = 0.0f;

        render_cell_shown(ctx->shared_shown, W, cell / cols, cell % cols,
                          w->masks + (size_t)chosen * 72, fg_u8, bg_u8);
    }
}

/* ============================================================================
 * 11. Core Single-Frame Forward Pass
 * ============================================================================ */

static int aniterm_cpu_render_impl(aniterm_cpu_ctx_t *ctx, const uint8_t *cur,
                                   int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg) {
    if (!ctx || !cur || !out_glyph || !out_fg || !out_bg) return ANITERM_ERR_INVALID;
    if (ctx->rows <= 0 || ctx->cols <= 0 || !ctx->feat_x) return ANITERM_ERR_INVALID;

    const aniterm_v3_weights_t *w = &ctx->w;
    int R = ctx->rows, C = ctx->cols, N = R * C;
    int Rh = (R + 1) / 2, Ch = (C + 1) / 2, Nh = Rh * Ch;
    int W_net = w->width, Cu = w->unet_width;

    const uint8_t *prev  = ctx->fresh ? cur : ctx->prev_img;
    const uint8_t *shown = ctx->fresh ? cur : ctx->shared_shown;
    float u_lam = log1pf(fmaxf(ctx->lam, 0.0f) / 0.05f);

    /* Stage 1: Zero-DRAM tile-local Oklab solver -> topk_idx, topk_rel, prev_rel, mu_lab, summary+u */
    run_oklab_solver(ctx, cur, u_lam);

    /* Stage 2: Tiled pixel_enc.0 (3x3 s3 + SiLU) + pixel_enc.2 (4x2 s4x2) -> cell_proj_in[:, 0..width-1] */
    run_pixel_enc(ctx, cur, prev, shown);

    /* Stage 3: Optional FiLM MLP */
    run_film_mlp(ctx, u_lam);
    int film_off = 0;

    /* Stage 4: cell_proj -> pre_blocks */
    sgemm_nt_mt(ctx, N, W_net, W_net + 6, ctx->cell_proj_in, W_net + 6,
                w->cell_proj_w, W_net + 6, ctx->feat_x, W_net, w->cell_proj_b, 0);

    for (int i = 0; i < w->pre_depth; i++) {
        const float *fs = w->use_film ? (ctx->film_out + film_off) : NULL;
        const float *fb = w->use_film ? (ctx->film_out + film_off + W_net) : NULL;
        if (w->use_film) film_off += 2 * W_net;
        run_convnext_block(ctx, &w->pre[i], ctx->feat_x, R, C, fs, fb);
    }

    /* Stage 5: unet_down -> Flow2x -> DWConvGRUCell */
    run_unet_down(ctx);
    run_flow2x(ctx);
    run_dw_conv_gru(ctx);

    /* Stage 6: unet_blocks -> unet_up -> bilinear upsample skip-add -> post_blocks */
    for (int i = 0; i < w->unet_depth; i++) {
        const float *fs = w->use_film ? (ctx->film_out + film_off) : NULL;
        const float *fb = w->use_film ? (ctx->film_out + film_off + Cu) : NULL;
        if (w->use_film) film_off += 2 * Cu;
        run_convnext_block(ctx, &w->unet[i], ctx->u_feat, Rh, Ch, fs, fb);
    }

    sgemm_nt_mt(ctx, Nh, W_net, Cu, ctx->u_feat, Cu, w->unet_up_w, Cu, ctx->u_up_lo, W_net, w->unet_up_b, 0);

    {
        upsample_add_args_t uargs = { ctx->u_up_lo, ctx->feat_x, Rh, Ch, R, C, W_net };
        if (ctx->n_threads <= 1 || R < 4) upsample_add_worker(&uargs, 0, 1);
        else aniterm_pool_run(ctx->n_threads, upsample_add_worker, &uargs);
    }

    for (int i = 0; i < w->post_depth; i++) {
        const float *fs = w->use_film ? (ctx->film_out + film_off) : NULL;
        const float *fb = w->use_film ? (ctx->film_out + film_off + W_net) : NULL;
        if (w->use_film) film_off += 2 * W_net;
        run_convnext_block(ctx, &w->post[i], ctx->feat_x, R, C, fs, fb);
    }

    /* Stage 7: Sparse glyph head projections + candidate scoring + hold gating + Oklab colour recovery */
    if (w->use_rerank) {
        sgemm_nt_mt(ctx, N, w->rerank_dim, W_net, ctx->feat_x, W_net,
                    w->rerank_cell_w, W_net, ctx->head_a, w->rerank_dim, w->rerank_cell_b, 0);
        sgemm_nt_mt(ctx, N, w->rerank_dim, W_net, ctx->feat_x, W_net,
                    w->rerank_out_w, W_net, ctx->head_b, w->rerank_dim, w->rerank_out_b, 0);
    } else {
        sgemm_nt_mt(ctx, N, w->basis_dim, W_net, ctx->feat_x, W_net,
                    w->spatial_head_w, W_net, ctx->head_a, w->basis_dim, w->spatial_head_b, 0);
    }

    {
        pick_args_t pargs = { ctx, cur, out_glyph, out_fg, out_bg };
        if (ctx->n_threads <= 1 || N < 32) pick_score_worker(&pargs, 0, 1);
        else aniterm_pool_run(ctx->n_threads, pick_score_worker, &pargs);
    }

    /* Stage 8: Compacted active-cell colour_mlp -> oklab_to_srgb_u8 -> alpha-blended shown */
    int n_active = 0;
    int col_in_dim = W_net + 6;
    for (int cell = 0; cell < N; cell++) {
        if (ctx->held_flag[cell]) continue;
        ctx->active_idx[n_active] = cell;
        float *dst = ctx->cell_proj_in + (size_t)n_active * (size_t)col_in_dim;
        memcpy(dst, ctx->feat_x + (size_t)cell * (size_t)W_net, (size_t)W_net * sizeof(float));
        memcpy(dst + W_net,     ctx->fg_lab_buf + (size_t)cell * 3, 3 * sizeof(float));
        memcpy(dst + W_net + 3, ctx->bg_lab_buf + (size_t)cell * 3, 3 * sizeof(float));
        n_active++;
    }

    if (n_active > 0) {
        sgemm_nt_mt(ctx, n_active, w->colour_hidden, col_in_dim,
                    ctx->cell_proj_in, col_in_dim,
                    w->colour0_w, col_in_dim,
                    ctx->colour_h, w->colour_hidden, w->colour0_b, 1);
        sgemm_nt_mt(ctx, n_active, 6, w->colour_hidden,
                    ctx->colour_h, w->colour_hidden,
                    w->colour2_w, w->colour_hidden,
                    ctx->colour_out, 6, w->colour2_b, 0);

        apply_colour_args_t cargs = { ctx, n_active, out_glyph, out_fg, out_bg };
        if (ctx->n_threads <= 1 || n_active < 32) apply_colour_render_worker(&cargs, 0, 1);
        else aniterm_pool_run(ctx->n_threads, apply_colour_render_worker, &cargs);
    }

    memcpy(ctx->prev_img, cur, ctx->frame_bytes);
    ctx->fresh = 0;
    return ANITERM_OK;
}

/* ============================================================================
 * 12. Buffer Management & Public C ABI (aniterm_cpu_*)
 * ============================================================================ */

static void free_dynamic_buffers(aniterm_cpu_ctx_t *ctx) {
    aniterm_aligned_free(ctx->in_slots[0]); ctx->in_slots[0] = NULL;
    aniterm_aligned_free(ctx->in_slots[1]); ctx->in_slots[1] = NULL;
    aniterm_aligned_free(ctx->prev_img);    ctx->prev_img = NULL;
    aniterm_aligned_free(ctx->shared_shown); ctx->shared_shown = NULL;
    aniterm_aligned_free(ctx->prev_glyph);  ctx->prev_glyph = NULL;
    aniterm_aligned_free(ctx->prev_fg);     ctx->prev_fg = NULL;
    aniterm_aligned_free(ctx->prev_bg);     ctx->prev_bg = NULL;
    aniterm_aligned_free(ctx->age);         ctx->age = NULL;
    aniterm_aligned_free(ctx->state);       ctx->state = NULL;

    aniterm_aligned_free(ctx->mu_lab);      ctx->mu_lab = NULL;
    aniterm_aligned_free(ctx->topk_idx);    ctx->topk_idx = NULL;
    aniterm_aligned_free(ctx->topk_rel);    ctx->topk_rel = NULL;
    aniterm_aligned_free(ctx->prev_rel);    ctx->prev_rel = NULL;

    aniterm_aligned_free(ctx->cell_proj_in); ctx->cell_proj_in = NULL;
    aniterm_aligned_free(ctx->feat_x);      ctx->feat_x = NULL;
    aniterm_aligned_free(ctx->blk_dw);      ctx->blk_dw = NULL;
    aniterm_aligned_free(ctx->blk_pw1);     ctx->blk_pw1 = NULL;
    aniterm_aligned_free(ctx->blk_pw2);     ctx->blk_pw2 = NULL;

    aniterm_aligned_free(ctx->u_in);        ctx->u_in = NULL;
    aniterm_aligned_free(ctx->u_warped);    ctx->u_warped = NULL;
    aniterm_aligned_free(ctx->u_feat);      ctx->u_feat = NULL;
    aniterm_aligned_free(ctx->u_up_lo);     ctx->u_up_lo = NULL;
    aniterm_aligned_free(ctx->flow_mid);    ctx->flow_mid = NULL;
    aniterm_aligned_free(ctx->flow_raw);    ctx->flow_raw = NULL;
    aniterm_aligned_free(ctx->gru_xh);      ctx->gru_xh = NULL;
    aniterm_aligned_free(ctx->gru_tmp);     ctx->gru_tmp = NULL;
    aniterm_aligned_free(ctx->gru_gates);   ctx->gru_gates = NULL;
    aniterm_aligned_free(ctx->im2col);      ctx->im2col = NULL;

    aniterm_aligned_free(ctx->head_a);      ctx->head_a = NULL;
    aniterm_aligned_free(ctx->head_b);      ctx->head_b = NULL;
    aniterm_aligned_free(ctx->active_idx);  ctx->active_idx = NULL;
    aniterm_aligned_free(ctx->held_flag);   ctx->held_flag = NULL;
    aniterm_aligned_free(ctx->fg_lab_buf);  ctx->fg_lab_buf = NULL;
    aniterm_aligned_free(ctx->bg_lab_buf);  ctx->bg_lab_buf = NULL;
    aniterm_aligned_free(ctx->colour_h);    ctx->colour_h = NULL;
    aniterm_aligned_free(ctx->colour_out);  ctx->colour_out = NULL;

    aniterm_aligned_free(ctx->oklab_xc);    ctx->oklab_xc = NULL;
    aniterm_aligned_free(ctx->oklab_u);     ctx->oklab_u = NULL;
    aniterm_aligned_free(ctx->enc_patch);   ctx->enc_patch = NULL;
    aniterm_aligned_free(ctx->enc0_buf);    ctx->enc0_buf = NULL;

    ctx->rows = 0;
    ctx->cols = 0;
    ctx->frame_bytes = 0;
    ctx->fresh = 1;
}

ANITERM_EXPORT aniterm_cpu_ctx_t *aniterm_cpu_create(
    const char *safetensors_path,
    const int32_t *glyph_subset, int n_subset,
    float lam, float keep_bias,
    int n_threads, int *out_err) {
    if (out_err) *out_err = ANITERM_OK;
    if (!safetensors_path || !safetensors_path[0]) {
        if (out_err) *out_err = ANITERM_ERR_INVALID;
        return NULL;
    }

    aniterm_init_luts();

    aniterm_cpu_ctx_t *ctx = (aniterm_cpu_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        if (out_err) *out_err = ANITERM_ERR_OOM;
        return NULL;
    }

    int rc = aniterm_v3_weights_load(safetensors_path, glyph_subset, n_subset, &ctx->w);
    if (rc != 0) {
        free(ctx);
        if (out_err) *out_err = rc;
        return NULL;
    }

    /* Validate FiLM output dimension against actual block widths */
    if (ctx->w.use_film) {
        int expected_film = 2 * (ctx->w.pre_depth * ctx->w.width +
                                 ctx->w.unet_depth * ctx->w.unet_width +
                                 ctx->w.post_depth * ctx->w.width);
        if (ctx->w.film_out_dim != expected_film || ctx->w.film_hidden < 1) {
            aniterm_v3_weights_free(&ctx->w);
            free(ctx);
            if (out_err) *out_err = ANITERM_ERR_FORMAT;
            return NULL;
        }
        ctx->film_h   = (float *)aniterm_aligned_alloc((size_t)ctx->w.film_hidden * sizeof(float));
        ctx->film_out = (float *)aniterm_aligned_alloc((size_t)ctx->w.film_out_dim * sizeof(float));
        if (!ctx->film_h || !ctx->film_out) {
            aniterm_aligned_free(ctx->film_h);
            aniterm_aligned_free(ctx->film_out);
            aniterm_v3_weights_free(&ctx->w);
            free(ctx);
            if (out_err) *out_err = ANITERM_ERR_OOM;
            return NULL;
        }
    }

    ctx->lam = lam;
    ctx->keep_bias = keep_bias;
    int nt = (n_threads > 0) ? n_threads : aniterm_detect_cpus();
    if (nt > ANITERM_MAX_THREADS) nt = ANITERM_MAX_THREADS;
    ctx->n_threads = nt;
    ctx->fresh = 1;

#if defined(__APPLE__)
    ctx->has_avx2 = 0;
    snprintf(ctx->backend, sizeof(ctx->backend), "cpu-accelerate");
#elif defined(ANITERM_ARCH_X86_64)
    ctx->has_avx2 = aniterm_detect_avx2_fma();
    snprintf(ctx->backend, sizeof(ctx->backend), "%s", ctx->has_avx2 ? "cpu-avx2" : "cpu-scalar");
    if (ctx->has_avx2) {
        int G = ctx->w.n_glyphs;
        int n_panels = (G + 15) / 16;
        ctx->masks_hat_c_packed = (float *)aniterm_aligned_alloc((size_t)n_panels * 72 * 16 * sizeof(float));
        if (!ctx->masks_hat_c_packed) {
            aniterm_aligned_free(ctx->film_h);
            aniterm_aligned_free(ctx->film_out);
            aniterm_v3_weights_free(&ctx->w);
            free(ctx);
            if (out_err) *out_err = ANITERM_ERR_OOM;
            return NULL;
        }
        for (int p = 0; p < n_panels; p++) {
            int n0 = p * 16;
            int nr = (n0 + 16 <= G) ? 16 : (G - n0);
            pack_b_panel_16(ctx->w.masks_hat_c, 72, n0, nr, 0, 72,
                            ctx->masks_hat_c_packed + (size_t)p * 72 * 16);
        }
    }
#elif defined(ANITERM_ARCH_AARCH64)
    ctx->has_avx2 = 0;
    snprintf(ctx->backend, sizeof(ctx->backend), "cpu-neon");
    {
        int G = ctx->w.n_glyphs;
        int n_panels = (G + 7) / 8;
        ctx->masks_hat_c_packed = (float *)aniterm_aligned_alloc((size_t)n_panels * 72 * 8 * sizeof(float));
        if (!ctx->masks_hat_c_packed) {
            aniterm_aligned_free(ctx->film_h);
            aniterm_aligned_free(ctx->film_out);
            aniterm_v3_weights_free(&ctx->w);
            free(ctx);
            if (out_err) *out_err = ANITERM_ERR_OOM;
            return NULL;
        }
        for (int p = 0; p < n_panels; p++) {
            int n0 = p * 8;
            int nr = (n0 + 8 <= G) ? 8 : (G - n0);
            pack_b_panel_8(ctx->w.masks_hat_c, 72, n0, nr, 0, 72,
                           ctx->masks_hat_c_packed + (size_t)p * 72 * 8);
        }
    }
#else
    ctx->has_avx2 = 0;
    snprintf(ctx->backend, sizeof(ctx->backend), "cpu-scalar");
#endif

    if (ctx->n_threads > 1) {
        aniterm_pool_ensure(ctx->n_threads);
    }

    return ctx;
}

ANITERM_EXPORT void aniterm_cpu_destroy(aniterm_cpu_ctx_t *ctx) {
    if (!ctx) return;
    free_dynamic_buffers(ctx);
    aniterm_aligned_free(ctx->masks_hat_c_packed);
    aniterm_aligned_free(ctx->film_h);
    aniterm_aligned_free(ctx->film_out);
    aniterm_v3_weights_free(&ctx->w);
    free(ctx);
}

ANITERM_EXPORT void aniterm_cpu_reset(aniterm_cpu_ctx_t *ctx) {
    if (!ctx) return;
    ctx->fresh = 1;
    if (ctx->rows > 0 && ctx->cols > 0) {
        size_t N = (size_t)ctx->rows * (size_t)ctx->cols;
        size_t Nh = (size_t)((ctx->rows + 1) / 2) * (size_t)((ctx->cols + 1) / 2);
        if (ctx->prev_glyph) {
            for (size_t i = 0; i < N; i++) ctx->prev_glyph[i] = -1;
        }
        if (ctx->age)          memset(ctx->age, 0, N * sizeof(float));
        if (ctx->state)        memset(ctx->state, 0, Nh * (size_t)ctx->w.unet_width * sizeof(float));
        if (ctx->prev_fg)      memset(ctx->prev_fg, 0, N * 3);
        if (ctx->prev_bg)      memset(ctx->prev_bg, 0, N * 3);
        if (ctx->prev_img)     memset(ctx->prev_img, 0, ctx->frame_bytes);
        if (ctx->shared_shown) memset(ctx->shared_shown, 0, ctx->frame_bytes);
    }
}

ANITERM_EXPORT int aniterm_cpu_resize(aniterm_cpu_ctx_t *ctx, int rows, int cols) {
    if (!ctx || rows < 1 || cols < 1) return ANITERM_ERR_INVALID;
    if ((uint64_t)rows > 8192u || (uint64_t)cols > 8192u) return ANITERM_ERR_INVALID;
    uint64_t H64 = (uint64_t)rows * 12u;
    uint64_t W64 = (uint64_t)cols * 6u;
    uint64_t fb64 = H64 * W64 * 3u;
    if (fb64 > (uint64_t)INT32_MAX) return ANITERM_ERR_INVALID;

    if (ctx->rows == rows && ctx->cols == cols && ctx->in_slots[0] && ctx->in_slots[1]) {
        aniterm_cpu_reset(ctx);
        return ANITERM_OK;
    }

    free_dynamic_buffers(ctx);

    size_t N  = (size_t)rows * (size_t)cols;
    int Rh = (rows + 1) / 2, Ch = (cols + 1) / 2;
    size_t Nh = (size_t)Rh * (size_t)Ch;
    size_t frame_bytes = (size_t)fb64;

    const aniterm_v3_weights_t *w = &ctx->w;
    size_t W_net = (size_t)w->width;
    size_t Cu    = (size_t)w->unet_width;
    size_t FH    = (size_t)w->flow_hidden;
    size_t G     = (size_t)w->n_glyphs;

    size_t blk_c_max = (N * W_net > Nh * Cu) ? (N * W_net) : (Nh * Cu);
    int rchunk = (512 + Ch - 1) / Ch;
    if (rchunk < 16) rchunk = 16;
    if (rchunk > Rh) rchunk = Rh;
    size_t k_im2col = 4 * W_net;
    if (9 * Cu > k_im2col) k_im2col = 9 * Cu;
    if (9 * FH > k_im2col) k_im2col = 9 * FH;
    size_t im2col_elems = (size_t)rchunk * (size_t)Ch * k_im2col;

    size_t head_dim = w->use_rerank ? (size_t)w->rerank_dim : (size_t)w->basis_dim;

    ctx->in_slots[0]  = (uint8_t *)aniterm_aligned_alloc(frame_bytes);
    ctx->in_slots[1]  = (uint8_t *)aniterm_aligned_alloc(frame_bytes);
    ctx->prev_img     = (uint8_t *)aniterm_aligned_alloc(frame_bytes);
    ctx->shared_shown = (uint8_t *)aniterm_aligned_alloc(frame_bytes);
    ctx->prev_glyph   = (int64_t *)aniterm_aligned_alloc(N * sizeof(int64_t));
    ctx->prev_fg      = (uint8_t *)aniterm_aligned_alloc(N * 3);
    ctx->prev_bg      = (uint8_t *)aniterm_aligned_alloc(N * 3);
    ctx->age          = (float   *)aniterm_aligned_alloc(N * sizeof(float));
    ctx->state        = (float   *)aniterm_aligned_alloc(Nh * Cu * sizeof(float));

    ctx->mu_lab       = (float    *)aniterm_aligned_alloc(N * 3 * sizeof(float));
    ctx->topk_idx     = (uint16_t *)aniterm_aligned_alloc(N * ANITERM_TOPK_MAX * sizeof(uint16_t));
    ctx->topk_rel     = (float    *)aniterm_aligned_alloc(N * ANITERM_TOPK_MAX * sizeof(float));
    ctx->prev_rel     = (float    *)aniterm_aligned_alloc(N * sizeof(float));

    ctx->cell_proj_in = (float *)aniterm_aligned_alloc(N * (W_net + 6) * sizeof(float));
    ctx->feat_x       = (float *)aniterm_aligned_alloc(N * W_net * sizeof(float));
    ctx->blk_dw       = (float *)aniterm_aligned_alloc(blk_c_max * sizeof(float));
    ctx->blk_pw1      = (float *)aniterm_aligned_alloc(blk_c_max * 2 * sizeof(float));
    ctx->blk_pw2      = (float *)aniterm_aligned_alloc(blk_c_max * sizeof(float));

    ctx->u_in         = (float *)aniterm_aligned_alloc(Nh * Cu * sizeof(float));
    ctx->u_warped     = (float *)aniterm_aligned_alloc(Nh * Cu * sizeof(float));
    ctx->u_feat       = (float *)aniterm_aligned_alloc(Nh * Cu * sizeof(float));
    ctx->u_up_lo      = (float *)aniterm_aligned_alloc(Nh * W_net * sizeof(float));
    ctx->flow_mid     = (float *)aniterm_aligned_alloc(Nh * FH * sizeof(float));
    ctx->flow_raw     = (float *)aniterm_aligned_alloc(Nh * 3 * sizeof(float));
    ctx->gru_xh       = (float *)aniterm_aligned_alloc(Nh * 2 * Cu * sizeof(float));
    ctx->gru_tmp      = (float *)aniterm_aligned_alloc(Nh * 2 * Cu * sizeof(float));
    ctx->gru_gates    = (float *)aniterm_aligned_alloc(Nh * 2 * Cu * sizeof(float));
    ctx->im2col       = (float *)aniterm_aligned_alloc(im2col_elems * sizeof(float));
    ctx->flow_row_chunk = rchunk;

    ctx->head_a       = (float   *)aniterm_aligned_alloc(N * head_dim * sizeof(float));
    ctx->head_b       = w->use_rerank ? (float *)aniterm_aligned_alloc(N * head_dim * sizeof(float)) : NULL;
    ctx->active_idx   = (int32_t *)aniterm_aligned_alloc(N * sizeof(int32_t));
    ctx->held_flag    = (uint8_t *)aniterm_aligned_alloc(N);
    ctx->fg_lab_buf   = (float   *)aniterm_aligned_alloc(N * 3 * sizeof(float));
    ctx->bg_lab_buf   = (float   *)aniterm_aligned_alloc(N * 3 * sizeof(float));
    ctx->colour_h     = (float   *)aniterm_aligned_alloc(N * (size_t)w->colour_hidden * sizeof(float));
    ctx->colour_out   = (float   *)aniterm_aligned_alloc(N * 6 * sizeof(float));

#if defined(__APPLE__)
    ctx->tile_workers = 1;
    ctx->oklab_xc  = (float *)aniterm_aligned_alloc((size_t)(3 * ANITERM_OKLAB_TILE_MAC) * 72 * sizeof(float));
    ctx->oklab_u   = (float *)aniterm_aligned_alloc((size_t)(3 * ANITERM_OKLAB_TILE_MAC) * G * sizeof(float));
    ctx->enc_patch = (float *)aniterm_aligned_alloc((size_t)(ANITERM_ENC_TILE_MAC * 8) * 81 * sizeof(float));
    ctx->enc0_buf  = (float *)aniterm_aligned_alloc((size_t)(ANITERM_ENC_TILE_MAC * 8) * (size_t)w->enc0_co * sizeof(float));
#else
    ctx->tile_workers = ctx->n_threads > 0 ? ctx->n_threads : 1;
    ctx->oklab_xc  = (float *)aniterm_aligned_alloc((size_t)ctx->tile_workers * (size_t)(3 * ANITERM_OKLAB_TILE_CPU) * 72 * sizeof(float));
    ctx->oklab_u   = (float *)aniterm_aligned_alloc((size_t)ctx->tile_workers * (size_t)(3 * ANITERM_OKLAB_TILE_CPU) * G * sizeof(float));
    ctx->enc_patch = (float *)aniterm_aligned_alloc((size_t)ctx->tile_workers * (size_t)(ANITERM_ENC_TILE_CPU * 8) * 81 * sizeof(float));
    ctx->enc0_buf  = (float *)aniterm_aligned_alloc((size_t)ctx->tile_workers * (size_t)(ANITERM_ENC_TILE_CPU * 8) * (size_t)w->enc0_co * sizeof(float));
#endif

    if (!ctx->in_slots[0] || !ctx->in_slots[1] || !ctx->prev_img || !ctx->shared_shown ||
        !ctx->prev_glyph || !ctx->prev_fg || !ctx->prev_bg || !ctx->age || !ctx->state ||
        !ctx->mu_lab || !ctx->topk_idx || !ctx->topk_rel || !ctx->prev_rel ||
        !ctx->cell_proj_in || !ctx->feat_x || !ctx->blk_dw || !ctx->blk_pw1 || !ctx->blk_pw2 ||
        !ctx->u_in || !ctx->u_warped || !ctx->u_feat || !ctx->u_up_lo ||
        !ctx->flow_mid || !ctx->flow_raw || !ctx->gru_xh || !ctx->gru_tmp || !ctx->gru_gates ||
        !ctx->im2col || !ctx->head_a || (w->use_rerank && !ctx->head_b) ||
        !ctx->active_idx || !ctx->held_flag || !ctx->fg_lab_buf || !ctx->bg_lab_buf ||
        !ctx->colour_h || !ctx->colour_out ||
        !ctx->oklab_xc || !ctx->oklab_u || !ctx->enc_patch || !ctx->enc0_buf) {
        free_dynamic_buffers(ctx);
        return ANITERM_ERR_OOM;
    }

    ctx->rows = rows;
    ctx->cols = cols;
    ctx->frame_bytes = frame_bytes;
    aniterm_cpu_reset(ctx);
    return ANITERM_OK;
}

ANITERM_EXPORT int aniterm_cpu_get_input_slots(aniterm_cpu_ctx_t *ctx, void **slot0, void **slot1, size_t *frame_bytes) {
    if (!ctx || ctx->rows <= 0 || ctx->cols <= 0 || !ctx->in_slots[0] || !ctx->in_slots[1]) {
        return ANITERM_ERR_INVALID;
    }
    if (slot0) *slot0 = ctx->in_slots[0];
    if (slot1) *slot1 = ctx->in_slots[1];
    if (frame_bytes) *frame_bytes = ctx->frame_bytes;
    return ANITERM_OK;
}

ANITERM_EXPORT void aniterm_cpu_set_params(aniterm_cpu_ctx_t *ctx, float lam, float keep_bias) {
    if (!ctx) return;
    ctx->lam = lam;
    ctx->keep_bias = keep_bias;
}

ANITERM_EXPORT int aniterm_cpu_render_slot(aniterm_cpu_ctx_t *ctx, int slot,
                                           int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg) {
    if (!ctx || (slot != 0 && slot != 1) || !ctx->in_slots[slot]) return ANITERM_ERR_INVALID;
    return aniterm_cpu_render_impl(ctx, ctx->in_slots[slot], out_glyph, out_fg, out_bg);
}

ANITERM_EXPORT int aniterm_cpu_render_host(aniterm_cpu_ctx_t *ctx, const uint8_t *rgb,
                                           int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg) {
    if (!ctx || !rgb) return ANITERM_ERR_INVALID;
    return aniterm_cpu_render_impl(ctx, rgb, out_glyph, out_fg, out_bg);
}

typedef struct {
    aniterm_cpu_ctx_t *ctx;
    const int64_t     *glyph;
    const uint8_t     *fg;
    const uint8_t     *bg;
} sync_shown_args_t;

static void sync_shown_worker(void *varg, int tid, int n_threads) {
    sync_shown_args_t *a = (sync_shown_args_t *)varg;
    aniterm_cpu_ctx_t *ctx = a->ctx;
    int R = ctx->rows, C = ctx->cols, W = C * 6, G = ctx->w.n_glyphs;
    int r0 = (R * tid) / n_threads;
    int r1 = (R * (tid + 1)) / n_threads;

    for (int r = r0; r < r1; r++) {
        for (int c = 0; c < C; c++) {
            int cell = r * C + c;
            int64_t g = a->glyph[cell];
            ctx->prev_glyph[cell] = g;
            int mg = (g < 0) ? 0 : ((g >= G) ? (G - 1) : (int)g);
            const uint8_t *f = a->fg + (size_t)cell * 3;
            const uint8_t *b = a->bg + (size_t)cell * 3;
            ctx->prev_fg[(size_t)cell * 3 + 0] = f[0];
            ctx->prev_fg[(size_t)cell * 3 + 1] = f[1];
            ctx->prev_fg[(size_t)cell * 3 + 2] = f[2];
            ctx->prev_bg[(size_t)cell * 3 + 0] = b[0];
            ctx->prev_bg[(size_t)cell * 3 + 1] = b[1];
            ctx->prev_bg[(size_t)cell * 3 + 2] = b[2];
            render_cell_shown(ctx->shared_shown, W, r, c, ctx->w.masks + (size_t)mg * 72, f, b);
        }
    }
}

ANITERM_EXPORT int aniterm_cpu_sync_shown(aniterm_cpu_ctx_t *ctx,
                                          const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                          int rows, int cols) {
    if (!ctx || !glyph || !fg || !bg) return ANITERM_ERR_INVALID;
    if (ctx->fresh || rows != ctx->rows || cols != ctx->cols) return ANITERM_OK;
    sync_shown_args_t args = { ctx, glyph, fg, bg };
    if (ctx->n_threads <= 1 || rows < 4) sync_shown_worker(&args, 0, 1);
    else aniterm_pool_run(ctx->n_threads, sync_shown_worker, &args);
    return ANITERM_OK;
}

ANITERM_EXPORT int aniterm_cpu_get_info(const aniterm_cpu_ctx_t *ctx, aniterm_infer_info_t *out_info) {
    if (!ctx || !out_info) return ANITERM_ERR_INVALID;
    memset(out_info, 0, sizeof(*out_info));
    out_info->version    = 3;
    out_info->width      = ctx->w.width;
    out_info->unet_width = ctx->w.unet_width;
    out_info->depth      = ctx->w.pre_depth + ctx->w.post_depth;
    out_info->n_glyphs   = ctx->w.n_glyphs;
    out_info->use_rerank = ctx->w.use_rerank;
    out_info->use_film   = ctx->w.use_film;
    out_info->has_tc     = 0;
    out_info->rows       = ctx->rows;
    out_info->cols       = ctx->cols;
    out_info->vram_bytes = 0;
    snprintf(out_info->backend, sizeof(out_info->backend), "%s", ctx->backend);
    return ANITERM_OK;
}

ANITERM_EXPORT int aniterm_cpu_get_masks(const aniterm_cpu_ctx_t *ctx, float *out_masks_f32) {
    if (!ctx || !out_masks_f32 || !ctx->w.masks) return ANITERM_ERR_INVALID;
    memcpy(out_masks_f32, ctx->w.masks, (size_t)ctx->w.n_glyphs * 72 * sizeof(float));
    return ANITERM_OK;
}
