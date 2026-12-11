/* Hot-path playback reader: double-buffered POSIX pthread frame reader with non-blocking latest-frame drop. */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#define ANITERM_EXPORT __attribute__((visibility("default")))
#else
#define ANITERM_EXPORT
#endif

typedef struct {
    uint64_t frames_read;
    uint64_t frames_delivered;
    uint64_t frames_dropped;
    uint64_t last_frame_index;
    int64_t  last_arrival_ns;
    int      eof;
    int      error_errno;
} aniterm_reader_stats_t;

typedef struct aniterm_decoder_reader {
    int fd;
    size_t frame_bytes;
    int drop_old;
    uint8_t *slots[2];
    int owns_slot[2];
    int wake_pipe[2];

    pthread_t thread;
    int thread_started;
    pthread_mutex_t mutex;
    int mutex_init;
    pthread_cond_t cond;
    int cond_init;

    int held_slot;
    int ready_slot;
    uint64_t ready_index;
    int64_t ready_ts_ns;

    uint64_t next_index;
    uint64_t frames_read;
    uint64_t frames_delivered;
    uint64_t frames_dropped;
    uint64_t last_delivered_index;
    int64_t last_delivered_ts_ns;

    int eof;
    int error_errno;
    int stop;
    int in_idle_poll;
} aniterm_decoder_reader;

static int64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void wake_signal(int write_fd) {
    uint8_t byte = 1;
    for (;;) {
        ssize_t r = write(write_fd, &byte, 1);
        if (r < 0 && errno == EINTR) continue;
        break;
    }
}

static void wake_drain(int read_fd) {
    uint8_t buf[64];
    for (;;) {
        ssize_t r = read(read_fd, buf, sizeof buf);
        if (r > 0) continue;
        if (r < 0 && errno == EINTR) continue;
        break;
    }
}

static int set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

/* Reads up to len bytes starting from got using O_NONBLOCK drain before poll();
 * returns 1 on success, 0 on clean/truncated EOF, -2 if stop was signalled, -1 on error. */
static int read_exact_or_stop(aniterm_decoder_reader *r, uint8_t *buf, size_t got, size_t len) {
    while (got < len) {
        ssize_t n = read(r->fd, buf + got, len - got);
        if (n > 0) {
            got += (size_t)n;
            continue;
        }
        if (n == 0) {
            if (got == 0) return 0;
            errno = EIO;
            return -1;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return -1;

        struct pollfd pfds[2];
        pfds[0].fd = r->fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = r->wake_pipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;

        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pfds[1].revents & POLLIN) {
            wake_drain(r->wake_pipe[0]);
            pthread_mutex_lock(&r->mutex);
            int stopped = r->stop;
            pthread_mutex_unlock(&r->mutex);
            if (stopped) return -2;
        }
        if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) {
            ssize_t n2 = read(r->fd, buf + got, len - got);
            if (n2 < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return -1;
            }
            if (n2 == 0) {
                if (got == 0) return 0;
                errno = EIO;
                return -1;
            }
            got += (size_t)n2;
        }
    }
    return 1;
}

static void *reader_thread(void *arg) {
    aniterm_decoder_reader *r = (aniterm_decoder_reader *)arg;
    for (;;) {
        int write_slot = -1;
        size_t initial_got = 0;

        pthread_mutex_lock(&r->mutex);
        while (!r->stop) {
            if (!r->drop_old && r->ready_slot >= 0) {
                pthread_cond_wait(&r->cond, &r->mutex);
                continue;
            }
            for (int s = 0; s < 2; s++) {
                if (s != r->held_slot && s != r->ready_slot) {
                    write_slot = s;
                    break;
                }
            }
            if (write_slot >= 0 || r->drop_old) {
                break;
            }
            pthread_cond_wait(&r->cond, &r->mutex);
        }
        if (r->stop) {
            pthread_mutex_unlock(&r->mutex);
            break;
        }
        pthread_mutex_unlock(&r->mutex);

        if (write_slot < 0) {
            pthread_mutex_lock(&r->mutex);
            r->in_idle_poll = 1;
            pthread_mutex_unlock(&r->mutex);
            /* Both slots are occupied (consumer holds held_slot; ready_slot has latest unread frame).
             * Wait until either consumer claims ready_slot or new bytes arrive on fd. */
            struct pollfd pfds[2];
            pfds[0].fd = r->fd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = r->wake_pipe[0];
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;

            int pr = poll(pfds, 2, -1);
            pthread_mutex_lock(&r->mutex);
            r->in_idle_poll = 0;
            pthread_mutex_unlock(&r->mutex);
            if (pr < 0) {
                if (errno == EINTR) continue;
                int saved = errno ? errno : EIO;
                pthread_mutex_lock(&r->mutex);
                r->error_errno = saved;
                pthread_cond_broadcast(&r->cond);
                pthread_mutex_unlock(&r->mutex);
                break;
            }
            if (pfds[1].revents & POLLIN) {
                wake_drain(r->wake_pipe[0]);
                continue;
            }
            if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) {
                /* Probe 1 byte before discarding ready_slot so EOF preserves the last complete frame. */
                uint8_t first_byte = 0;
                ssize_t nr = read(r->fd, &first_byte, 1);
                if (nr < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    int saved = errno ? errno : EIO;
                    pthread_mutex_lock(&r->mutex);
                    r->error_errno = saved;
                    pthread_cond_broadcast(&r->cond);
                    pthread_mutex_unlock(&r->mutex);
                    break;
                }
                if (nr == 0) {
                    pthread_mutex_lock(&r->mutex);
                    r->eof = 1;
                    pthread_cond_broadcast(&r->cond);
                    pthread_mutex_unlock(&r->mutex);
                    break;
                }
                pthread_mutex_lock(&r->mutex);
                if (r->stop) {
                    pthread_mutex_unlock(&r->mutex);
                    break;
                }
                if (r->held_slot >= 0 && r->ready_slot >= 0) {
                    write_slot = r->ready_slot;
                    r->ready_slot = -1;
                    r->frames_dropped++;
                } else {
                    for (int s = 0; s < 2; s++) {
                        if (s != r->held_slot && s != r->ready_slot) {
                            write_slot = s;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&r->mutex);
                r->slots[write_slot][0] = first_byte;
                initial_got = 1;
            } else {
                continue;
            }
        }

        int rc = read_exact_or_stop(r, r->slots[write_slot], initial_got, r->frame_bytes);
        if (rc == -2) break;
        if (rc == 0) {
            pthread_mutex_lock(&r->mutex);
            r->eof = 1;
            pthread_cond_broadcast(&r->cond);
            pthread_mutex_unlock(&r->mutex);
            break;
        }
        if (rc < 0) {
            int saved = errno ? errno : EIO;
            pthread_mutex_lock(&r->mutex);
            r->error_errno = saved;
            pthread_cond_broadcast(&r->cond);
            pthread_mutex_unlock(&r->mutex);
            break;
        }

        int64_t ts = monotonic_ns();
        pthread_mutex_lock(&r->mutex);
        if (r->ready_slot >= 0) {
            r->frames_dropped++;
        }
        r->ready_slot = write_slot;
        r->ready_index = r->next_index++;
        r->ready_ts_ns = ts;
        r->frames_read++;
        pthread_cond_broadcast(&r->cond);
        pthread_mutex_unlock(&r->mutex);
    }
    return NULL;
}

static void free_reader_resources(aniterm_decoder_reader *r) {
    if (!r) return;
    if (r->wake_pipe[0] >= 0) close(r->wake_pipe[0]);
    if (r->wake_pipe[1] >= 0) close(r->wake_pipe[1]);
    if (r->owns_slot[0]) free(r->slots[0]);
    if (r->owns_slot[1]) free(r->slots[1]);
    if (r->cond_init) pthread_cond_destroy(&r->cond);
    if (r->mutex_init) pthread_mutex_destroy(&r->mutex);
    free(r);
}

ANITERM_EXPORT aniterm_decoder_reader *aniterm_reader_create_ex(int fd, size_t frame_bytes, void *staging_a, void *staging_b,
                                                 int drop_old) {
    if (fd < 0 || frame_bytes == 0) {
        errno = EINVAL;
        return NULL;
    }

    /* Switch decoder pipe to non-blocking + 1 MiB kernel buffer (best-effort) to slash syscalls. */
    (void)set_nonblock(fd);
#if defined(__linux__) && defined(F_SETPIPE_SZ)
    (void)fcntl(fd, F_SETPIPE_SZ, 1024 * 1024);
#endif

    aniterm_decoder_reader *r = (aniterm_decoder_reader *)calloc(1, sizeof *r);
    if (!r) return NULL;
    r->fd = fd;
    r->frame_bytes = frame_bytes;
    r->drop_old = drop_old ? 1 : 0;
    r->wake_pipe[0] = -1;
    r->wake_pipe[1] = -1;
    r->held_slot = -1;
    r->ready_slot = -1;

    void *ext[2] = {staging_a, staging_b};
    for (int s = 0; s < 2; s++) {
        if (ext[s] != NULL) {
            r->slots[s] = (uint8_t *)ext[s];
            r->owns_slot[s] = 0;
        } else {
            void *ptr = NULL;
            int err = posix_memalign(&ptr, 64, frame_bytes);
            if (err != 0) {
                free_reader_resources(r);
                errno = err;
                return NULL;
            }
            r->slots[s] = (uint8_t *)ptr;
            r->owns_slot[s] = 1;
        }
    }

    if (pipe(r->wake_pipe) != 0) {
        int saved = errno;
        free_reader_resources(r);
        errno = saved;
        return NULL;
    }
    if (set_nonblock(r->wake_pipe[0]) != 0 || set_nonblock(r->wake_pipe[1]) != 0) {
        int saved = errno;
        free_reader_resources(r);
        errno = saved;
        return NULL;
    }

    if (pthread_mutex_init(&r->mutex, NULL) != 0) {
        int saved = errno;
        free_reader_resources(r);
        errno = saved;
        return NULL;
    }
    r->mutex_init = 1;

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        int saved = errno;
        free_reader_resources(r);
        errno = saved;
        return NULL;
    }
#if !defined(__APPLE__)
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
#endif
    int cerr = pthread_cond_init(&r->cond, &cattr);
    pthread_condattr_destroy(&cattr);
    if (cerr != 0) {
        free_reader_resources(r);
        errno = cerr;
        return NULL;
    }
    r->cond_init = 1;

    int terr = pthread_create(&r->thread, NULL, reader_thread, r);
    if (terr != 0) {
        free_reader_resources(r);
        errno = terr;
        return NULL;
    }
    r->thread_started = 1;
    return r;
}

ANITERM_EXPORT aniterm_decoder_reader *aniterm_reader_create(int fd, size_t frame_bytes, void *staging_a, void *staging_b) {
    return aniterm_reader_create_ex(fd, frame_bytes, staging_a, staging_b, 1);
}

/* Grabs the latest ready frame without blocking on stale ones.
 * Returns 1 with frame info, 0 on EOF, -2 on timeout (when timeout_ms >= 0), or -1 on error (errno set). */
ANITERM_EXPORT int aniterm_reader_next(aniterm_decoder_reader *r, int timeout_ms, int *out_slot, void **out_ptr,
                        uint64_t *out_frame_index, int64_t *out_arrival_ns) {
    if (!r) {
        errno = EINVAL;
        return -1;
    }

    struct timespec deadline;
    if (timeout_ms > 0) {
#if defined(__APPLE__)
        clock_gettime(CLOCK_REALTIME, &deadline);
#else
        clock_gettime(CLOCK_MONOTONIC, &deadline);
#endif
        deadline.tv_sec += timeout_ms / 1000;
        deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec += 1;
            deadline.tv_nsec -= 1000000000L;
        }
    }

    pthread_mutex_lock(&r->mutex);
    while (r->ready_slot < 0 && !r->eof && r->error_errno == 0 && !r->stop) {
        if (timeout_ms == 0) {
            pthread_mutex_unlock(&r->mutex);
            return -2;
        }
        if (timeout_ms < 0) {
            pthread_cond_wait(&r->cond, &r->mutex);
        } else {
            int wr = pthread_cond_timedwait(&r->cond, &r->mutex, &deadline);
            if (wr == ETIMEDOUT) {
                if (r->ready_slot >= 0 || r->eof || r->error_errno != 0 || r->stop) break;
                pthread_mutex_unlock(&r->mutex);
                return -2;
            }
        }
    }

    if (r->ready_slot >= 0) {
        int slot = r->ready_slot;
        uint64_t fidx = r->ready_index;
        int64_t ts = r->ready_ts_ns;
        r->held_slot = slot;
        r->ready_slot = -1;
        r->frames_delivered++;
        r->last_delivered_index = fidx;
        r->last_delivered_ts_ns = ts;
        int need_wake = r->in_idle_poll;
        pthread_cond_broadcast(&r->cond);
        pthread_mutex_unlock(&r->mutex);

        if (need_wake && r->wake_pipe[1] >= 0) wake_signal(r->wake_pipe[1]);
        if (out_slot) *out_slot = slot;
        if (out_ptr) *out_ptr = r->slots[slot];
        if (out_frame_index) *out_frame_index = fidx;
        if (out_arrival_ns) *out_arrival_ns = ts;
        return 1;
    }

    if (r->error_errno != 0) {
        int err = r->error_errno;
        pthread_mutex_unlock(&r->mutex);
        errno = err;
        return -1;
    }

    pthread_mutex_unlock(&r->mutex);
    return 0;
}

ANITERM_EXPORT void aniterm_reader_stats(aniterm_decoder_reader *r, aniterm_reader_stats_t *out) {
    if (!r || !out) return;
    pthread_mutex_lock(&r->mutex);
    out->frames_read = r->frames_read;
    out->frames_delivered = r->frames_delivered;
    out->frames_dropped = r->frames_dropped;
    out->last_frame_index = r->last_delivered_index;
    out->last_arrival_ns = r->last_delivered_ts_ns;
    out->eof = r->eof;
    out->error_errno = r->error_errno;
    pthread_mutex_unlock(&r->mutex);
}

ANITERM_EXPORT void aniterm_reader_close(aniterm_decoder_reader *r) {
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    r->stop = 1;
    pthread_cond_broadcast(&r->cond);
    pthread_mutex_unlock(&r->mutex);
    if (r->wake_pipe[1] >= 0) wake_signal(r->wake_pipe[1]);
    if (r->thread_started) pthread_join(r->thread, NULL);
    free_reader_resources(r);
}

/* Fast integer C kernel for A/B split-screen left-half half-block ('▀', 6x6 upper/lower average).
 * Mutates caller-owned copies of glyph (int64), fg (uint8[R*C*3]), bg (uint8[R*C*3]) for cols [0, cols/2). */
ANITERM_EXPORT void aniterm_half_block_left(const uint8_t *frame_rgb, int rows, int cols, int64_t hb_idx,
                                            int64_t *glyph, uint8_t *fg, uint8_t *bg) {
    if (!frame_rgb || !glyph || !fg || !bg || rows <= 0 || cols < 2) return;
    const int mid = cols / 2;
    const int stride_px = cols * 6;
    const int stride_b = stride_px * 3;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row_top = frame_rgb + (size_t)r * 12 * (size_t)stride_b;
        const uint8_t *row_bot = row_top + (size_t)6 * (size_t)stride_b;
        int64_t *g_row = glyph + (size_t)r * (size_t)cols;
        uint8_t *f_row = fg + (size_t)r * (size_t)cols * 3;
        uint8_t *b_row = bg + (size_t)r * (size_t)cols * 3;
        for (int c = 0; c < mid; c++) {
            uint32_t tr = 0, tg = 0, tb = 0;
            uint32_t br = 0, bg_s = 0, bb = 0;
            const uint8_t *pt = row_top + (size_t)c * 18;
            const uint8_t *pb = row_bot + (size_t)c * 18;
            for (int y = 0; y < 6; y++) {
                const uint8_t *lt = pt + (size_t)y * (size_t)stride_b;
                const uint8_t *lb = pb + (size_t)y * (size_t)stride_b;
                for (int x = 0; x < 18; x += 3) {
                    tr += lt[x];     tg += lt[x + 1]; tb += lt[x + 2];
                    br += lb[x];     bg_s += lb[x + 1]; bb += lb[x + 2];
                }
            }
            g_row[c] = hb_idx;
            f_row[c * 3 + 0] = (uint8_t)((tr + 18u) / 36u);
            f_row[c * 3 + 1] = (uint8_t)((tg + 18u) / 36u);
            f_row[c * 3 + 2] = (uint8_t)((tb + 18u) / 36u);
            b_row[c * 3 + 0] = (uint8_t)((br + 18u) / 36u);
            b_row[c * 3 + 1] = (uint8_t)((bg_s + 18u) / 36u);
            b_row[c * 3 + 2] = (uint8_t)((bb + 18u) / 36u);
        }
    }
}
