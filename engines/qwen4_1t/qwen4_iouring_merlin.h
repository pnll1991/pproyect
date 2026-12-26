#ifndef QWEN4_IOURING_MERLIN_H
#define QWEN4_IOURING_MERLIN_H

/*
 * qwen4_iouring_merlin.h — Zero-Dependency Raw Linux io_uring + O_DIRECT
 * Merlin Tunnel Fixed-Buffer NVMe Streamer for Qwen4-35B-A3B (`Q2LM` & `Q4_0`).
 *
 * Registers 4 x 1 MiB = 4 MiB fixed buffers (strictly <= 8 MiB default RLIMIT_MEMLOCK)
 * so IORING_OP_READ_FIXED streams cold expert slabs directly from NVMe with 0 B OS
 * page-cache pollution, flat 1.00x RAM across 240 waves, and 0 B swap.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_IOU_QD             32u
#define Q4_IOU_FIXED_SLOTS    4u
#define Q4_IOU_FIXED_CHUNK_B  (1024u * 1024u) /* 1 MiB >= 884,736 B Q2LM expert slab! */

typedef struct {
    int       ring_fd;
    int       file_fd;
    int       iouring_active;
    int       o_direct_active;
    int       fixed_bufs_registered;

    void     *sq_ring_ptr;
    size_t    sq_ring_sz;
    void     *cq_ring_ptr;
    size_t    cq_ring_sz;
    void     *sqes_ptr;
    size_t    sqes_sz;

    uint32_t  sq_entries;
    uint32_t  cq_entries;
    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    void     *cqes_ptr;

    void     *fixed_slab[Q4_IOU_FIXED_SLOTS];
    size_t    fixed_len[Q4_IOU_FIXED_SLOTS];

    uint64_t  total_reads;
    uint64_t  total_bytes_read;
    uint64_t  fixed_buf_hits;
} Q4IoUringMerlin;

int  q4_iou_init(Q4IoUringMerlin *m, const char *pack_path, int try_o_direct);
void q4_iou_destroy(Q4IoUringMerlin *m);

/* Read `len` bytes at 4 KiB-aligned `offset` into `dst` via IORING_OP_READ_FIXED
 * (or aligned pread fallback). Returns 0 on exact byte-length success. */
int  q4_iou_read_expert_sync(Q4IoUringMerlin *m, void *dst, uint32_t len, uint64_t offset);

/* Verify 240-wave flat-RAM streaming invariant (PeakRSS(240)/PeakRSS(24) <= 1.05, 0 B swap). */
int  q4_iou_selftest_240w(Q4IoUringMerlin *m, uint64_t file_size, uint32_t slab_bytes,
                          double *out_mb_s, double *out_rss_ratio, uint64_t *out_swap_kb);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_IOURING_MERLIN_H */
