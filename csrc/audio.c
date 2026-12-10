/* Closed-loop C audio playback engine using single-header miniaudio.h + lock-free SPSC PCM ring buffer.
 *
 * Reads 48 kHz stereo f32le PCM from an ffmpeg pipe on a dedicated reader thread and feeds miniaudio's
 * real-time callback with atomic volume (0..150%), mute, pause (zero-fill without closing PulseAudio/WSLg),
 * and an exact hardware frames_played counter for closed-loop A/V sync.
 */

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#include "third_party/miniaudio.h"

#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define AUDIO_SAMPLE_RATE 48000
#define AUDIO_CHANNELS    2
/* Power-of-two ring capacity in stereo frames: 131072 frames = ~2.73 seconds @ 48 kHz. */
#define RING_FRAMES       131072
#define RING_MASK         (RING_FRAMES - 1)

typedef struct aniterm_audio {
    ma_device device;
    int device_init;

    float *ring;  /* RING_FRAMES * AUDIO_CHANNELS floats */
    _Atomic uint64_t write_pos;
    _Atomic uint64_t read_pos;

    _Atomic uint64_t frames_played;
    _Atomic uint32_t volume_pct;   /* 0..150 */
    _Atomic int muted;
    _Atomic int paused;
    _Atomic int stop;
    _Atomic int eof;
    _Atomic int pipe_fd;

    pthread_t reader;
    int reader_started;
} aniterm_audio;

static void audio_data_callback(ma_device *pDevice, void *pOutput, const void *pInput, ma_uint32 frameCount) {
    (void)pInput;
    aniterm_audio *a = (aniterm_audio *)pDevice->pUserData;
    float *out = (float *)pOutput;
    size_t total_samples = (size_t)frameCount * AUDIO_CHANNELS;

    if (!a || atomic_load_explicit(&a->paused, memory_order_acquire) ||
        atomic_load_explicit(&a->stop, memory_order_acquire)) {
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
    float gain = is_muted ? 0.0f : ((float)vpct / 100.0f);
    /* Smooth perceptual loudness curve below 100%, gentle boost above 100%. */
    if (!is_muted && vpct != 100) {
        gain = gain * gain;
        if (gain > 2.25f) gain = 2.25f;
    }

    for (uint64_t i = 0; i < take; i++) {
        size_t idx = (size_t)((r + i) & RING_MASK) * AUDIO_CHANNELS;
        out[i * 2 + 0] = a->ring[idx + 0] * gain;
        out[i * 2 + 1] = a->ring[idx + 1] * gain;
    }
    if (take < frameCount) {
        memset(out + take * AUDIO_CHANNELS, 0, (size_t)(frameCount - take) * AUDIO_CHANNELS * sizeof(float));
    }

    if (take > 0) {
        atomic_store_explicit(&a->read_pos, r + take, memory_order_release);
        atomic_fetch_add_explicit(&a->frames_played, take, memory_order_relaxed);
    }
}

static void *audio_reader_thread(void *arg) {
    aniterm_audio *a = (aniterm_audio *)arg;
    float chunk[2048 * AUDIO_CHANNELS];
    size_t carry = 0;
    uint8_t carry_bytes[8];

    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        int fd = atomic_load_explicit(&a->pipe_fd, memory_order_acquire);
        if (fd < 0) {
            usleep(5000);
            continue;
        }
        uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_relaxed);
        uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_acquire);
        uint64_t space = RING_FRAMES - (w - r);
        if (space < 1024) {
            usleep(4000);
            continue;
        }
        uint64_t want_frames = space < 2048 ? space : 2048;
        size_t want_bytes = (size_t)want_frames * AUDIO_CHANNELS * sizeof(float);
        if (want_bytes > sizeof(chunk)) want_bytes = sizeof(chunk);
        if (carry >= want_bytes) carry = 0;
        uint8_t *dst = (uint8_t *)chunk;
        if (carry > 0) {
            memcpy(dst, carry_bytes, carry);
        }
        size_t to_read = want_bytes - carry;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 25);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        if (atomic_load_explicit(&a->stop, memory_order_acquire)) break;
        ssize_t n = read(fd, dst + carry, to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        if (n == 0) {
            atomic_store_explicit(&a->eof, 1, memory_order_release);
            break;
        }
        size_t total = carry + (size_t)n;
        size_t frame_sz = AUDIO_CHANNELS * sizeof(float);
        size_t got_frames = total / frame_sz;
        carry = total % frame_sz;
        if (carry > 0) {
            memcpy(carry_bytes, dst + got_frames * frame_sz, carry);
        }
        for (size_t i = 0; i < got_frames; i++) {
            size_t idx = (size_t)((w + i) & RING_MASK) * AUDIO_CHANNELS;
            a->ring[idx + 0] = chunk[i * 2 + 0];
            a->ring[idx + 1] = chunk[i * 2 + 1];
        }
        atomic_store_explicit(&a->write_pos, w + got_frames, memory_order_release);
    }
    return NULL;
}

aniterm_audio *aniterm_audio_create(int pipe_fd, int period_ms, int volume_pct, int muted) {
    aniterm_audio *a = (aniterm_audio *)calloc(1, sizeof(aniterm_audio));
    if (!a) return NULL;
    a->ring = (float *)calloc((size_t)RING_FRAMES * AUDIO_CHANNELS, sizeof(float));
    if (!a->ring) {
        free(a);
        return NULL;
    }

    atomic_init(&a->write_pos, 0);
    atomic_init(&a->read_pos, 0);
    atomic_init(&a->frames_played, 0);
    atomic_init(&a->volume_pct, (uint32_t)(volume_pct < 0 ? 0 : (volume_pct > 150 ? 150 : volume_pct)));
    atomic_init(&a->muted, muted ? 1 : 0);
    atomic_init(&a->paused, 0);
    atomic_init(&a->stop, 0);
    atomic_init(&a->eof, 0);
    atomic_init(&a->pipe_fd, pipe_fd);

    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32;
    cfg.playback.channels = AUDIO_CHANNELS;
    cfg.sampleRate = AUDIO_SAMPLE_RATE;
    cfg.dataCallback = audio_data_callback;
    cfg.pUserData = a;
    if (period_ms > 0) {
        cfg.periodSizeInMilliseconds = (ma_uint32)period_ms;
    }

    if (ma_device_init(NULL, &cfg, &a->device) != MA_SUCCESS) {
        free(a->ring);
        free(a);
        return NULL;
    }
    a->device_init = 1;

    if (ma_device_start(&a->device) != MA_SUCCESS) {
        ma_device_uninit(&a->device);
        free(a->ring);
        free(a);
        return NULL;
    }

    if (pthread_create(&a->reader, NULL, audio_reader_thread, a) != 0) {
        ma_device_uninit(&a->device);
        free(a->ring);
        free(a);
        return NULL;
    }
    a->reader_started = 1;
    return a;
}

void aniterm_audio_set_paused(aniterm_audio *a, int paused) {
    if (a) atomic_store_explicit(&a->paused, paused ? 1 : 0, memory_order_release);
}

void aniterm_audio_set_muted(aniterm_audio *a, int muted) {
    if (a) atomic_store_explicit(&a->muted, muted ? 1 : 0, memory_order_release);
}

void aniterm_audio_set_volume(aniterm_audio *a, int volume_pct) {
    if (!a) return;
    if (volume_pct < 0) volume_pct = 0;
    if (volume_pct > 150) volume_pct = 150;
    atomic_store_explicit(&a->volume_pct, (uint32_t)volume_pct, memory_order_release);
}

double aniterm_audio_played_seconds(aniterm_audio *a) {
    if (!a) return 0.0;
    uint64_t frames = atomic_load_explicit(&a->frames_played, memory_order_relaxed);
    return (double)frames / (double)AUDIO_SAMPLE_RATE;
}

int aniterm_audio_is_eof(aniterm_audio *a) {
    if (!a) return 1;
    if (!atomic_load_explicit(&a->eof, memory_order_acquire)) return 0;
    uint64_t r = atomic_load_explicit(&a->read_pos, memory_order_acquire);
    uint64_t w = atomic_load_explicit(&a->write_pos, memory_order_acquire);
    return r >= w ? 1 : 0;
}

void aniterm_audio_close(aniterm_audio *a) {
    if (!a) return;
    atomic_store_explicit(&a->stop, 1, memory_order_release);
    if (a->device_init) {
        ma_device_uninit(&a->device);
        a->device_init = 0;
    }
    if (a->reader_started) {
        pthread_join(a->reader, NULL);
        a->reader_started = 0;
    }
    free(a->ring);
    free(a);
}
