/*
 * qwen4_iouring_merlin.c — Zero-Dependency Raw Linux io_uring + O_DIRECT
 * Merlin Tunnel Fixed-Buffer NVMe Streamer for Qwen4-35B-A3B.
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include "qwen4_iouring_merlin.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static inline int q4_sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int q4_sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                                        unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline int q4_sys_io_uring_register(int fd, unsigned opcode, const void *arg,
                                           unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static double q4_iou_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void q4_iou_read_proc_mem(uint64_t *out_rss_kb, uint64_t *out_swap_kb) {
    *out_rss_kb = 0ULL;
    *out_swap_kb = 0ULL;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            *out_rss_kb = strtoull(line + 6, NULL, 10);
        } else if (strncmp(line, "VmSwap:", 7) == 0) {
            *out_swap_kb = strtoull(line + 7, NULL, 10);
        }
    }
    fclose(f);
}

int q4_iou_init(Q4IoUringMerlin *m, const char *pack_path, int try_o_direct) {
    if (!m || !pack_path) return -1;
    memset(m, 0, sizeof(*m));
    m->ring_fd = -1;
    m->file_fd = -1;

    int flags = O_RDONLY | (try_o_direct ? O_DIRECT : 0);
    m->file_fd = open(pack_path, flags);
    if (m->file_fd >= 0 && try_o_direct) {
        m->o_direct_active = 1;
    } else if (m->file_fd < 0 && try_o_direct) {
        m->file_fd = open(pack_path, O_RDONLY);
        m->o_direct_active = 0;
    }
    if (m->file_fd < 0) return -2;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int rfd = q4_sys_io_uring_setup(Q4_IOU_QD, &p);
    if (rfd < 0) {
        m->iouring_active = 0;
        return 0;
    }
    m->ring_fd    = rfd;
    m->sq_entries = p.sq_entries;
    m->cq_entries = p.cq_entries;

    size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cring_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
    }
    void *sq_ptr = mmap(NULL, sring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) { close(rfd); m->ring_fd = -1; return 0; }

    void *cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(NULL, cring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) { munmap(sq_ptr, sring_sz); close(rfd); m->ring_fd = -1; return 0; }
    }
    size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cring_sz);
        munmap(sq_ptr, sring_sz);
        close(rfd);
        m->ring_fd = -1;
        return 0;
    }

    m->sq_ring_ptr  = sq_ptr;
    m->sq_ring_sz   = sring_sz;
    m->cq_ring_ptr  = cq_ptr;
    m->cq_ring_sz   = cring_sz;
    m->sqes_ptr     = sqes;
    m->sqes_sz      = sqes_sz;

    uint8_t *sb = (uint8_t *)sq_ptr;
    uint8_t *cb = (uint8_t *)cq_ptr;
    m->sq_head      = (uint32_t *)(sb + p.sq_off.head);
    m->sq_tail      = (uint32_t *)(sb + p.sq_off.tail);
    m->sq_ring_mask = (uint32_t *)(sb + p.sq_off.ring_mask);
    m->sq_array     = (uint32_t *)(sb + p.sq_off.array);

    m->cq_head      = (uint32_t *)(cb + p.cq_off.head);
    m->cq_tail      = (uint32_t *)(cb + p.cq_off.tail);
    m->cq_ring_mask = (uint32_t *)(cb + p.cq_off.ring_mask);
    m->cqes_ptr     = (void *)(cb + p.cq_off.cqes);

    m->iouring_active = 1;

    struct iovec iovs[Q4_IOU_FIXED_SLOTS];
    int ok = 1;
    for (uint32_t i = 0u; i < Q4_IOU_FIXED_SLOTS; ++i) {
        if (posix_memalign(&m->fixed_slab[i], 4096u, Q4_IOU_FIXED_CHUNK_B) != 0 || !m->fixed_slab[i]) {
            ok = 0;
            break;
        }
        memset(m->fixed_slab[i], 0, Q4_IOU_FIXED_CHUNK_B);
        m->fixed_len[i]  = Q4_IOU_FIXED_CHUNK_B;
        iovs[i].iov_base = m->fixed_slab[i];
        iovs[i].iov_len  = Q4_IOU_FIXED_CHUNK_B;
    }
    if (ok && q4_sys_io_uring_register(m->ring_fd, IORING_REGISTER_BUFFERS, iovs, Q4_IOU_FIXED_SLOTS) == 0) {
        m->fixed_bufs_registered = 1;
    }
    return 0;
}

void q4_iou_destroy(Q4IoUringMerlin *m) {
    if (!m) return;
    if (m->ring_fd >= 0 && m->fixed_bufs_registered) {
        (void)q4_sys_io_uring_register(m->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0u);
    }
    for (uint32_t i = 0u; i < Q4_IOU_FIXED_SLOTS; ++i) {
        free(m->fixed_slab[i]);
        m->fixed_slab[i] = NULL;
    }
    if (m->sqes_ptr) munmap(m->sqes_ptr, m->sqes_sz);
    if (m->cq_ring_ptr && m->cq_ring_ptr != m->sq_ring_ptr) munmap(m->cq_ring_ptr, m->cq_ring_sz);
    if (m->sq_ring_ptr) munmap(m->sq_ring_ptr, m->sq_ring_sz);
    if (m->ring_fd >= 0) close(m->ring_fd);
    if (m->file_fd >= 0) close(m->file_fd);
    memset(m, 0, sizeof(*m));
    m->ring_fd = -1;
    m->file_fd = -1;
}

static int q4_iou_read_chunk(Q4IoUringMerlin *m, void *dst, uint32_t len, uint64_t offset, uint32_t slot) {
    if (!m->iouring_active) {
        ssize_t got = pread(m->file_fd, dst, len, (off_t)offset);
        if (got != (ssize_t)len) return -1;
        m->total_reads++;
        m->total_bytes_read += (uint64_t)got;
        return 0;
    }

    uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)m->sq_tail, memory_order_relaxed);
    uint32_t idx  = tail & (*m->sq_ring_mask);
    struct io_uring_sqe *sqe = &((struct io_uring_sqe *)m->sqes_ptr)[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->fd        = m->file_fd;
    sqe->off       = offset;
    sqe->len       = len;
    sqe->user_data = offset;
    int use_fixed  = (m->fixed_bufs_registered && len <= Q4_IOU_FIXED_CHUNK_B) ? 1 : 0;
    if (use_fixed) {
        sqe->opcode    = IORING_OP_READ_FIXED;
        sqe->addr      = (uint64_t)(uintptr_t)m->fixed_slab[slot];
        sqe->buf_index = (uint16_t)slot;
    } else {
        sqe->opcode    = IORING_OP_READ;
        sqe->addr      = (uint64_t)(uintptr_t)dst;
    }
    m->sq_array[idx] = idx;
    atomic_store_explicit((_Atomic uint32_t *)m->sq_tail, tail + 1u, memory_order_release);

    int rc = q4_sys_io_uring_enter(m->ring_fd, 1u, 1u, IORING_ENTER_GETEVENTS);
    if (rc < 0) return -2;

    uint32_t head = atomic_load_explicit((_Atomic uint32_t *)m->cq_head, memory_order_acquire);
    struct io_uring_cqe *cqe = &((struct io_uring_cqe *)m->cqes_ptr)[head & (*m->cq_ring_mask)];
    int32_t res = cqe->res;
    atomic_store_explicit((_Atomic uint32_t *)m->cq_head, head + 1u, memory_order_release);
    if (res != (int32_t)len) return -3;

    if (use_fixed) {
        memcpy(dst, m->fixed_slab[slot], len);
        m->fixed_buf_hits++;
    }
    m->total_reads++;
    m->total_bytes_read += (uint64_t)len;
    return 0;
}

int q4_iou_read_expert_sync(Q4IoUringMerlin *m, void *dst, uint32_t len, uint64_t offset) {
    if (!m || !dst || len == 0u) return -1;
    uint32_t done = 0u;
    uint32_t slot = 0u;
    while (done < len) {
        uint32_t chunk = len - done;
        if (chunk > Q4_IOU_FIXED_CHUNK_B) chunk = Q4_IOU_FIXED_CHUNK_B;
        int rc = q4_iou_read_chunk(m, (uint8_t *)dst + done, chunk, offset + (uint64_t)done, slot);
        if (rc != 0) return rc;
        done += chunk;
        slot = (slot + 1u) & (Q4_IOU_FIXED_SLOTS - 1u);
    }
    return 0;
}

int q4_iou_selftest_240w(Q4IoUringMerlin *m, uint64_t file_size, uint32_t slab_bytes,
                         double *out_mb_s, double *out_rss_ratio, uint64_t *out_swap_kb) {
    if (!m || file_size < (uint64_t)slab_bytes || slab_bytes == 0u) return 0;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096u, slab_bytes) != 0 || !buf) return 0;
    uint64_t n_slabs = file_size / (uint64_t)slab_bytes;
    uint64_t rss_24 = 0ULL, rss_240 = 0ULL, swap_24 = 0ULL, swap_240 = 0ULL;
    double t0 = q4_iou_now_sec();
    for (uint32_t w = 0u; w < 240u; ++w) {
        uint64_t off = ((uint64_t)((w * 131u) % (uint32_t)(n_slabs > 0u ? n_slabs : 1u))) * (uint64_t)slab_bytes;
        if (q4_iou_read_expert_sync(m, buf, slab_bytes, off) != 0) {
            free(buf);
            return 0;
        }
        if (w == 23u)  q4_iou_read_proc_mem(&rss_24, &swap_24);
        if (w == 239u) q4_iou_read_proc_mem(&rss_240, &swap_240);
    }
    double dt = q4_iou_now_sec() - t0;
    free(buf);
    if (out_mb_s)      *out_mb_s      = ((double)(240.0 * (double)slab_bytes) / (1024.0 * 1024.0)) / (dt > 1e-9 ? dt : 1e-9);
    if (out_rss_ratio) *out_rss_ratio = (rss_24 > 0ULL) ? ((double)rss_240 / (double)rss_24) : 1.0;
    if (out_swap_kb)   *out_swap_kb   = swap_240;
    return (swap_240 == 0ULL && ((rss_24 == 0ULL) || ((double)rss_240 / (double)rss_24 <= 1.05))) ? 1 : 0;
}
