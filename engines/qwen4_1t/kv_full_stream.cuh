// Single-sequence dense causal attention. One anonymous file per layer.
// Each file stores a consecutive prefix, with no search index or hole filling.
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>

struct KvFullStream {
    static constexpr uint64_t limit = 1ULL << 40;
    static constexpr size_t bytes = KV_O1_LAYER_PAGE_BYTES;
    static constexpr int tile_pages = 128;
    static constexpr int chunk = 512;
    static_assert(sizeof(off_t) >= 8, "KV streaming requires 64-bit file offsets");
    static_assert(tile_pages * bytes <= KV_O1_LOCAL_PAGES * KV_O1_ALL_PAGE_BYTES, "tile too large");
    static_assert(chunk * KV_O1_Q_HEADS * sizeof(KvO1Partial) <=
                  KV_O1_LRU_PAGES * KV_O1_ALL_PAGE_BYTES, "partial sums too large");

    int fd[KV_O1_FULL_LAYERS];
    uint64_t length[KV_O1_FULL_LAYERS];
    uint8_t* host;
    uint64_t tiles;

    static uint64_t pages(uint64_t n) { return (n + KV_O1_PAGE_TOKENS - 1) / KV_O1_PAGE_TOKENS; }

    static void check_capacity(const char* dir, uint64_t capacity) {
        struct statvfs fs;
        if (statvfs(dir, &fs)) { perror("KV storage"); exit(3); }
        uint64_t need = pages(capacity) * KV_O1_ALL_PAGE_BYTES;
        if (need > (uint64_t)fs.f_bavail * fs.f_frsize) {
            fprintf(stderr, "Full KV needs %llu bytes, insufficient free space\n", (unsigned long long)need);
            exit(3);
        }
    }

    void start(const char* dir) {
        for (int i = 0; i < KV_O1_FULL_LAYERS; ++i) {
            fd[i] = open(dir, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
            if (fd[i] < 0) { perror("KV O_TMPFILE"); exit(3); }
            length[i] = 0;
        }
        tiles = 0;
        CUDA_CHECK(cudaMallocHost(&host, tile_pages * bytes));
    }

    void finish() {
        for (int f : fd) if (close(f)) { perror("KV close"); exit(3); }
        CUDA_CHECK(cudaFreeHost(host));
        host = nullptr;
    }

    void transfer(int fl, uint64_t page, int count, bool write) {
        if (count < 1 || count > tile_pages || page > pages(limit) - count) {
            fprintf(stderr, "KV page range invalid\n"); exit(3);
        }
        off_t offset = (off_t)(page * bytes);
        size_t size = count * bytes;
        for (size_t done = 0; done < size;) {
            ssize_t n = write ? pwrite(fd[fl], host + done, size - done, offset + done)
                              : pread(fd[fl], host + done, size - done, offset + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                if (!n) errno = EIO;
                perror(write ? "KV write" : "KV read"); exit(3);
            }
            done += n;
        }
    }

    void attend(KvCavityO1& kv, int fl, int n, const __nv_bfloat16* k, const __nv_bfloat16* v,
                const __nv_bfloat16* q, const __nv_bfloat16* gate, __nv_bfloat16* out, cudaStream_t st) {
        uint64_t start_pos = length[fl];
        if (n < 1 || n > chunk || start_pos > limit - n) {
            fprintf(stderr, "KV token range invalid\n"); exit(3);
        }
        uint64_t end = start_pos + n;
        uint64_t first = start_pos / KV_O1_PAGE_TOKENS;
        int off = start_pos % KV_O1_PAGE_TOKENS;
        int changed = (int)(pages(end) - first);
        // The sparse ring and LRU are idle in this mode. Reuse their allocations.
        uint8_t* tile = kv.d_local_ring;
        auto* partial = reinterpret_cast<KvO1Partial*>(kv.d_lru_pages);
        CUDA_CHECK(cudaMemsetAsync(tile, 0, changed * bytes, st));
        if (off) {
            transfer(fl, first, 1, false);
            CUDA_CHECK(cudaMemcpyAsync(tile, host, bytes, cudaMemcpyHostToDevice, st));
        }
        kernel_kv_o1_write_q4_prefill<true><<<dim3(n * KV_O1_KV_HEADS, 2), 256, 0, st>>>(
            k, v, tile, nullptr, 0, off, kv.use_d4);
        CUDA_CHECK(cudaMemcpyAsync(host, tile, changed * bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        transfer(fl, first, changed, true);
        for (uint64_t page = 0; page < pages(end); page += tile_pages) {
            uint64_t left = pages(end) - page;
            int take = left > tile_pages ? tile_pages : (int)left;
            transfer(fl, page, take, false);
            CUDA_CHECK(cudaMemcpyAsync(tile, host, take * bytes, cudaMemcpyHostToDevice, st));
            // The host buffer must be available for the next pread before launching it.
            CUDA_CHECK(cudaStreamSynchronize(st));
            kernel_kv_o1_attn_prefill_gated<true><<<dim3(n, KV_O1_KV_HEADS), 256, 0, st>>>(
                q, gate, nullptr, nullptr, nullptr, take, out, start_pos, 0, kv.use_d4,
                tile, page * KV_O1_PAGE_TOKENS, partial, left == (uint64_t)take);
            CUDA_CHECK(cudaGetLastError());
            ++tiles;
        }
        length[fl] = end;
    }
};
