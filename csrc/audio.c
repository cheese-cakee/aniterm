/* Closed-loop C audio playback engine using single-header miniaudio.h + lock-free SPSC PCM ring buffer.
 *
 * Reads 48 kHz stereo f32le PCM from a non-blocking ffmpeg pipe on a dedicated reader thread and feeds
 * miniaudio's real-time callback with click-free 3 ms gain ramping, wake_pipe instant shutdown,
 * and seqlock sub-period CLOCK_MONOTONIC A/V clock interpolation.
 */

#if !defined(__APPLE__) && !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#endif

#define MINIAUDIO_IMPLEMENTATION
#define MA_API static
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_NULL
#define MA_NO_JACK
#define MA_NO_CUSTOM
#define MA_NO_OSS
#define MA_NO_SNDIO
#define MA_NO_AUDIO4
#define MA_NO_WAV
#define MA_NO_FLAC
#define MA_NO_MP3
#include "third_party/miniaudio.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define ANITERM_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define ANITERM_EXPORT __attribute__((visibility("default")))
#else
#define ANITERM_EXPORT
#endif

#define AUDIO_SAMPLE_RATE 48000
#define AUDIO_CHANNELS    2
/* Power-of-two ring capacity in stereo frames: 131072 frames = ~2.73 seconds @ 48 kHz. */
#define RING_FRAMES       131072
#define RING_MASK         (RING_FRAMES - 1)
/* 3 ms click-free gain ramp at 48 kHz = 144 frames. */
#define RAMP_FRAMES       144

typedef struct aniterm_audio {
    ma_device device;
    int device_init;

    float *ring;  /* RING_FRAMES * AUDIO_CHANNELS floats */
    _Atomic uint64_t write_pos;
    _Atomic uint64_t read_pos;

    _Atomic uint64_t frames_played;
    /* Seqlock-protected sub-period A/V clock snapshot updated on every audio callback. */
    _Atomic uint32_t clk_seq;
    _Atomic uint64_t clk_frames;
    _Atomic int64_t  clk_ts_ns;
    _Atomic int      clk_underrun;
    double           period_s;

    float cur_gain; /* Owned exclusively by audio_data_callback thread. */

    _Atomic uint32_t volume_pct;   /* 0..150 */
    _Atomic int muted;
    _Atomic int paused;
    _Atomic int stop;
    _Atomic int eof;
    _Atomic int pipe_fd;

#ifdef _WIN32
    HANDLE wake_event;
    HANDLE reader;
    int reader_started;
#else
    int wake_pipe[2];
    pthread_t reader;
    int reader_started;
#endif
} aniterm_audio;

static int64_t audio_monotonic_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    if (freq.QuadPart <= 0) return 0;
    int64_t sec = ctr.QuadPart / freq.QuadPart;
    int64_t rem = ctr.QuadPart % freq.QuadPart;
    return sec * 1000000000LL + (rem * 1000000000LL) / freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

#ifndef _WIN32
static void audio_set_nonblock(int fd) {
    if (fd < 0) return;
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void audio_wake_signal(int write_fd) {
    if (write_fd < 0) return;
    uint8_t b = 1;
    for (;;) {
        ssize_t r = write(write_fd, &b, 1);
        if (r < 0 && errno == EINTR) continue;
        break;
    }
}

static void audio_wake_drain(int read_fd) {
    if (read_fd < 0) return;
    uint8_t buf[64];
    for (;;) {
        ssize_t r = read(read_fd, buf, sizeof buf);
        if (r > 0) continue;
        if (r < 0 && errno == EINTR) continue;
        break;
    }
}
#endif

static void audio_data_callback(ma_device *pDevice, void *pOutput, const void *pInput, ma_uint32 frameCount) {
    (void)pInput;
    aniterm_audio *a = (aniterm_audio *)pDevice->pUserData;
    float *out = (float *)pOutput;
    size_t total_samples = (size_t)frameCount * AUDIO_CHANNELS;

    if (!a || atomic_load_explicit(&a->paused, memory_order_acquire) ||
        atomic_load_explicit(&a->stop, memory_order_acquire)) {
        if (a) a->cur_gain = 0.0f;
        memset(out, 0, total_samples * sizeof(float));
        return;
    }

    uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_relaxed);
    uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_acquire);
    uint64_t avail = w - r;
    uint64_t take = avail < frameCount ? avail : frameCount;

    int is_muted = atomic_load_explicit(&a->muted, memory_order_relaxed);
    uint32_t vpct = atomic_load_explicit(&a->volume_pct, memory_order_relaxed);
    if (vpct > 150) vpct = 150;
    float target_gain = is_muted ? 0.0f : ((float)vpct / 100.0f);
    /* Smooth perceptual loudness curve below 100%, gentle boost above 100%. */
    if (!is_muted && vpct != 100) {
        target_gain = target_gain * target_gain;
        if (target_gain > 2.25f) target_gain = 2.25f;
    }

    float g = a->cur_gain;
    float dg = (target_gain - g) / (float)RAMP_FRAMES;
    int ramping = fabsf(target_gain - g) > 1e-5f;

    if (!ramping && take > 0) {
        size_t pos = (size_t)(r & RING_MASK);
        size_t first = (size_t)take;
        if (pos + first > RING_FRAMES) first = RING_FRAMES - pos;
        size_t second = (size_t)take - first;
        const float *src1 = a->ring + pos * AUDIO_CHANNELS;
        for (size_t i = 0; i < first * AUDIO_CHANNELS; i++) {
            out[i] = src1[i] * target_gain;
        }
        if (second > 0) {
            float *dst2 = out + first * AUDIO_CHANNELS;
            const float *src2 = a->ring;
            for (size_t i = 0; i < second * AUDIO_CHANNELS; i++) {
                dst2[i] = src2[i] * target_gain;
            }
        }
    } else {
        for (uint64_t i = 0; i < take; i++) {
            if (ramping) {
                g += dg;
                if ((dg > 0.0f && g >= target_gain) || (dg < 0.0f && g <= target_gain)) {
                    g = target_gain;
                    ramping = 0;
                }
            }
            size_t idx = (size_t)((r + i) & RING_MASK) * AUDIO_CHANNELS;
            out[i * 2 + 0] = a->ring[idx + 0] * g;
            out[i * 2 + 1] = a->ring[idx + 1] * g;
        }
        a->cur_gain = g;
    }

    if (take < frameCount) {
        memset(out + take * AUDIO_CHANNELS, 0, (size_t)(frameCount - take) * AUDIO_CHANNELS * sizeof(float));
    }

    int underrun = (take < frameCount) ? 1 : 0;
    if (take > 0) {
        atomic_store_explicit(&a->read_pos, r + take, memory_order_release);
        uint64_t new_played = atomic_fetch_add_explicit(&a->frames_played, take, memory_order_relaxed) + take;
        int64_t now_ns = audio_monotonic_ns();
        uint32_t seq = atomic_load_explicit(&a->clk_seq, memory_order_relaxed);
        atomic_store_explicit(&a->clk_seq, seq + 1, memory_order_relaxed);
        atomic_thread_fence(memory_order_release);
        atomic_store_explicit(&a->clk_frames, new_played, memory_order_relaxed);
        atomic_store_explicit(&a->clk_ts_ns, now_ns, memory_order_relaxed);
        atomic_store_explicit(&a->clk_underrun, underrun, memory_order_relaxed);
        atomic_store_explicit(&a->clk_seq, seq + 2, memory_order_release);
    } else {
        atomic_store_explicit(&a->clk_underrun, 1, memory_order_release);
    }
}

#ifdef _WIN32
static DWORD WINAPI audio_reader_thread(LPVOID arg) {
    aniterm_audio *a = (aniterm_audio *)arg;
    float chunk[4096 * AUDIO_CHANNELS];
    size_t carry = 0;
    uint8_t carry_bytes[8];
    const size_t frame_sz = AUDIO_CHANNELS * sizeof(float);

    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        int fd = atomic_load_explicit(&a->pipe_fd, memory_order_acquire);
        if (fd < 0) {
            WaitForSingleObject(a->wake_event, 50);
            continue;
        }
        intptr_t osfh = _get_osfhandle(fd);
        if (osfh == -1) {
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        HANDLE hPipe = (HANDLE)osfh;

        uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_relaxed);
        uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_acquire);
        uint64_t space = RING_FRAMES - (w - r);
        /* Wait until ring has >= 25% headroom (~680 ms) or wake_event signals stop. */
        if (space < (RING_FRAMES / 4) && space < 4096) {
            WaitForSingleObject(a->wake_event, 40);
            continue;
        }
        uint64_t want_frames = space < 4096 ? space : 4096;
        size_t want_bytes = (size_t)want_frames * frame_sz;
        if (want_bytes > sizeof(chunk)) want_bytes = sizeof(chunk);
        if (carry >= want_bytes) carry = 0;
        uint8_t *dst = (uint8_t *)chunk;
        if (carry > 0) {
            memcpy(dst, carry_bytes, carry);
        }
        DWORD to_read = (DWORD)(want_bytes - carry);
        DWORD n_read = 0;
        BOOL ok = ReadFile(hPipe, dst + carry, to_read, &n_read, NULL);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_OPERATION_ABORTED && atomic_load_explicit(&a->stop, memory_order_acquire)) {
                break;
            }
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        if (n_read == 0) {
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        size_t total = carry + (size_t)n_read;
        size_t got_frames = total / frame_sz;
        carry = total % frame_sz;
        if (carry > 0) {
            memcpy(carry_bytes, dst + got_frames * frame_sz, carry);
        }
        if (got_frames > 0) {
            size_t pos = (size_t)(w & RING_MASK);
            size_t first = got_frames;
            if (pos + first > RING_FRAMES) first = RING_FRAMES - pos;
            size_t second = got_frames - first;
            memcpy(a->ring + pos * AUDIO_CHANNELS, chunk, first * frame_sz);
            if (second > 0) {
                memcpy(a->ring, chunk + first * AUDIO_CHANNELS, second * frame_sz);
            }
            atomic_store_explicit(&a->write_pos, w + got_frames, memory_order_release);
        }
    }
    return 0;
}
#else
static void *audio_reader_thread(void *arg) {
    aniterm_audio *a = (aniterm_audio *)arg;
    float chunk[4096 * AUDIO_CHANNELS];
    size_t carry = 0;
    uint8_t carry_bytes[8];
    const size_t frame_sz = AUDIO_CHANNELS * sizeof(float);

    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        int fd = atomic_load_explicit(&a->pipe_fd, memory_order_acquire);
        if (fd < 0) {
            struct pollfd wfd = { .fd = a->wake_pipe[0], .events = POLLIN, .revents = 0 };
            (void)poll(&wfd, 1, 50);
            if (wfd.revents & POLLIN) audio_wake_drain(a->wake_pipe[0]);
            continue;
        }
        uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_relaxed);
        uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_acquire);
        uint64_t space = RING_FRAMES - (w - r);
        /* Wait until ring has >= 25% headroom (~680 ms) or wake_pipe signals stop -> cuts wakeups ~25x. */
        if (space < (RING_FRAMES / 4) && space < 4096) {
            struct pollfd wfd = { .fd = a->wake_pipe[0], .events = POLLIN, .revents = 0 };
            (void)poll(&wfd, 1, 40);
            if (wfd.revents & POLLIN) audio_wake_drain(a->wake_pipe[0]);
            continue;
        }
        uint64_t want_frames = space < 4096 ? space : 4096;
        size_t want_bytes = (size_t)want_frames * frame_sz;
        if (want_bytes > sizeof(chunk)) want_bytes = sizeof(chunk);
        if (carry >= want_bytes) carry = 0;
        uint8_t *dst = (uint8_t *)chunk;
        if (carry > 0) {
            memcpy(dst, carry_bytes, carry);
        }
        size_t to_read = want_bytes - carry;

        ssize_t n = read(fd, dst + carry, to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct pollfd pfds[2];
                pfds[0].fd = fd;
                pfds[0].events = POLLIN;
                pfds[0].revents = 0;
                pfds[1].fd = a->wake_pipe[0];
                pfds[1].events = POLLIN;
                pfds[1].revents = 0;
                int pr = poll(pfds, 2, -1);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    atomic_store_explicit(&a->eof, 1, memory_order_release);
                    break;
                }
                if (pfds[1].revents & POLLIN) {
                    audio_wake_drain(a->wake_pipe[0]);
                    if (atomic_load_explicit(&a->stop, memory_order_acquire)) break;
                }
                continue;
            }
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        if (n == 0) {
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        size_t total = carry + (size_t)n;
        size_t got_frames = total / frame_sz;
        carry = total % frame_sz;
        if (carry > 0) {
            memcpy(carry_bytes, dst + got_frames * frame_sz, carry);
        }
        if (got_frames > 0) {
            size_t pos = (size_t)(w & RING_MASK);
            size_t first = got_frames;
            if (pos + first > RING_FRAMES) first = RING_FRAMES - pos;
            size_t second = got_frames - first;
            memcpy(a->ring + pos * AUDIO_CHANNELS, chunk, first * frame_sz);
            if (second > 0) {
                memcpy(a->ring, chunk + first * AUDIO_CHANNELS, second * frame_sz);
            }
            atomic_store_explicit(&a->write_pos, w + got_frames, memory_order_release);
        }
    }
    return NULL;
}
#endif

ANITERM_EXPORT aniterm_audio *aniterm_audio_create(int pipe_fd, int period_ms, int volume_pct, int muted) {
    aniterm_audio *a = (aniterm_audio *)calloc(1, sizeof(aniterm_audio));
    if (!a) return NULL;
#ifndef _WIN32
    a->wake_pipe[0] = -1;
    a->wake_pipe[1] = -1;
#endif
    a->ring = (float *)calloc((size_t)RING_FRAMES * AUDIO_CHANNELS, sizeof(float));
    if (!a->ring) {
        free(a);
        return NULL;
    }
#ifdef _WIN32
    a->wake_event = CreateEvent(NULL, TRUE, FALSE, NULL);
    if (!a->wake_event) {
        free(a->ring);
        free(a);
        return NULL;
    }
#else
    if (pipe(a->wake_pipe) != 0) {
        free(a->ring);
        free(a);
        return NULL;
    }
    audio_set_nonblock(a->wake_pipe[0]);
    audio_set_nonblock(a->wake_pipe[1]);
    audio_set_nonblock(pipe_fd);
#endif

    atomic_init(&a->write_pos, 0);
    atomic_init(&a->read_pos, 0);
    atomic_init(&a->frames_played, 0);
    atomic_init(&a->clk_seq, 0);
    atomic_init(&a->clk_frames, 0);
    atomic_init(&a->clk_ts_ns, 0);
    atomic_init(&a->clk_underrun, 1);
    atomic_init(&a->volume_pct, (uint32_t)(volume_pct < 0 ? 0 : (volume_pct > 150 ? 150 : volume_pct)));
    atomic_init(&a->muted, muted ? 1 : 0);
    atomic_init(&a->paused, 0);
    atomic_init(&a->stop, 0);
    atomic_init(&a->eof, 0);
    atomic_init(&a->pipe_fd, pipe_fd);
    a->period_s = (period_ms > 0 ? (double)period_ms : 20.0) * 1e-3;
    a->cur_gain = 0.0f;

    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32;
    cfg.playback.channels = AUDIO_CHANNELS;
    cfg.sampleRate = AUDIO_SAMPLE_RATE;
    cfg.dataCallback = audio_data_callback;
    cfg.pUserData = a;
    cfg.noPreSilencedOutputBuffer = MA_TRUE;
    cfg.noFixedSizedCallback = MA_TRUE;
    cfg.pulse.pStreamNamePlayback = "aniterm";
    if (period_ms > 0) {
        cfg.periodSizeInMilliseconds = (ma_uint32)period_ms;
    }

    if (ma_device_init(NULL, &cfg, &a->device) != MA_SUCCESS) {
#ifdef _WIN32
        CloseHandle(a->wake_event);
#else
        close(a->wake_pipe[0]);
        close(a->wake_pipe[1]);
#endif
        free(a->ring);
        free(a);
        return NULL;
    }
    a->device_init = 1;
    if (a->device.playback.internalPeriodSizeInFrames > 0) {
        a->period_s = (double)a->device.playback.internalPeriodSizeInFrames / (double)AUDIO_SAMPLE_RATE;
    }

    /* Spawn reader BEFORE starting device so the ring begins filling immediately. */
#ifdef _WIN32
    a->reader = CreateThread(NULL, 0, audio_reader_thread, a, 0, NULL);
    if (!a->reader) {
        ma_device_uninit(&a->device);
        CloseHandle(a->wake_event);
        free(a->ring);
        free(a);
        return NULL;
    }
#else
    if (pthread_create(&a->reader, NULL, audio_reader_thread, a) != 0) {
        ma_device_uninit(&a->device);
        close(a->wake_pipe[0]);
        close(a->wake_pipe[1]);
        free(a->ring);
        free(a);
        return NULL;
    }
#endif
    a->reader_started = 1;

    if (ma_device_start(&a->device) != MA_SUCCESS) {
        atomic_store_explicit(&a->stop, 1, memory_order_release);
#ifdef _WIN32
        SetEvent(a->wake_event);
        while (WaitForSingleObject(a->reader, 10) == WAIT_TIMEOUT) {
            CancelSynchronousIo(a->reader);
        }
        CloseHandle(a->reader);
        a->reader = NULL;
        a->reader_started = 0;
        ma_device_uninit(&a->device);
        CloseHandle(a->wake_event);
#else
        audio_wake_signal(a->wake_pipe[1]);
        pthread_join(a->reader, NULL);
        ma_device_uninit(&a->device);
        close(a->wake_pipe[0]);
        close(a->wake_pipe[1]);
#endif
        free(a->ring);
        free(a);
        return NULL;
    }
    return a;
}

ANITERM_EXPORT void aniterm_audio_set_paused(aniterm_audio *a, int paused) {
    if (a) atomic_store_explicit(&a->paused, paused ? 1 : 0, memory_order_release);
}

ANITERM_EXPORT void aniterm_audio_set_muted(aniterm_audio *a, int muted) {
    if (a) atomic_store_explicit(&a->muted, muted ? 1 : 0, memory_order_release);
}

ANITERM_EXPORT void aniterm_audio_set_volume(aniterm_audio *a, int volume_pct) {
    if (!a) return;
    if (volume_pct < 0) volume_pct = 0;
    if (volume_pct > 150) volume_pct = 150;
    atomic_store_explicit(&a->volume_pct, (uint32_t)volume_pct, memory_order_release);
}

ANITERM_EXPORT int aniterm_audio_is_eof(aniterm_audio *a) {
    if (!a) return 1;
    if (!atomic_load_explicit(&a->eof, memory_order_acquire)) return 0;
    uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_acquire);
    uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_acquire);
    return r >= w ? 1 : 0;
}

ANITERM_EXPORT double aniterm_audio_played_seconds(aniterm_audio *a) {
    if (!a) return 0.0;
    uint64_t frames = 0;
    int64_t ts_ns = 0;
    int underrun = 1;
    for (int tries = 0; tries < 8; tries++) {
        uint32_t s1 = atomic_load_explicit(&a->clk_seq, memory_order_acquire);
        if (s1 & 1u) continue;
        frames = atomic_load_explicit(&a->clk_frames, memory_order_relaxed);
        ts_ns = atomic_load_explicit(&a->clk_ts_ns, memory_order_relaxed);
        underrun = atomic_load_explicit(&a->clk_underrun, memory_order_relaxed);
        atomic_thread_fence(memory_order_acquire);
        uint32_t s2 = atomic_load_explicit(&a->clk_seq, memory_order_relaxed);
        if (s1 == s2) break;
    }
    double base = (double)frames / (double)AUDIO_SAMPLE_RATE;
    if (frames == 0 || ts_ns == 0 || underrun ||
        atomic_load_explicit(&a->paused, memory_order_acquire) ||
        aniterm_audio_is_eof(a)) {
        return base;
    }
    int64_t dt_ns = audio_monotonic_ns() - ts_ns;
    if (dt_ns <= 0) return base;
    double dt_s = (double)dt_ns * 1e-9;
    double cap = a->period_s > 0.0 ? a->period_s : 0.065;
    if (dt_s > cap) dt_s = cap;
    return base + dt_s;
}

ANITERM_EXPORT void aniterm_audio_close(aniterm_audio *a) {
    if (!a) return;
    atomic_store_explicit(&a->stop, 1, memory_order_release);
#ifdef _WIN32
    if (a->wake_event) SetEvent(a->wake_event);
#else
    audio_wake_signal(a->wake_pipe[1]);
#endif
    if (a->device_init) {
        ma_device_uninit(&a->device);
        a->device_init = 0;
    }
    if (a->reader_started) {
#ifdef _WIN32
        if (a->reader) {
            while (WaitForSingleObject(a->reader, 10) == WAIT_TIMEOUT) {
                CancelSynchronousIo(a->reader);
            }
            CloseHandle(a->reader);
            a->reader = NULL;
        }
#else
        pthread_join(a->reader, NULL);
#endif
        a->reader_started = 0;
    }
#ifdef _WIN32
    if (a->wake_event) {
        CloseHandle(a->wake_event);
        a->wake_event = NULL;
    }
#else
    if (a->wake_pipe[0] >= 0) close(a->wake_pipe[0]);
    if (a->wake_pipe[1] >= 0) close(a->wake_pipe[1]);
#endif
    free(a->ring);
    free(a);
}
