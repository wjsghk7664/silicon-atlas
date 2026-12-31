#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t get_smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t get_nsmid() { uint32_t r; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint64_t get_gtimer() { uint64_t r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ uint32_t elect_sync() { uint32_t p=0; asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}" : "+r"(p) : "r"(0xFFFFFFFFu)); return p; }
__device__ __forceinline__ int mapa_cluster(int addr, int rank) { int r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r; }
__device__ __forceinline__ void mbarrier_init(int a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mbarrier_wait(int a, int p) { uint32_t t=0x989680; asm volatile("{\n\t.reg .pred P1;\n\tLW:\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t@P1 bra.uni LD;\n\tbra.uni LW;\n\tLD:\n\t}" :: "r"(a), "r"(p), "r"(t)); }
__device__ __forceinline__ constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

// ============================================================================
// PROBE 1: Dual-Die / SM / Cluster Topology & Launch Skew
// out[cta_idx * 8 + ...] = {bx, by, smid, nsmid, cdim_x, cdim_y, cta_rank, t_start_ns}
// ============================================================================
extern "C" __global__ void p1_topology(void* out_p, void* unused1, void* unused2, int64_t a0, int64_t a1) {
    uint64_t t0 = get_gtimer();
    if (threadIdx.x != 0) return;
    int cdim_x, cdim_y, rank;
    asm volatile("mov.b32 %0, %%cluster_nctaid.x;" : "=r"(cdim_x));
    asm volatile("mov.b32 %0, %%cluster_nctaid.y;" : "=r"(cdim_y));
    asm volatile("mov.b32 %0, %%cluster_ctarank;"  : "=r"(rank));
    uint64_t c0 = clock64();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    uint64_t c1 = clock64();
    uint64_t* out = (uint64_t*)out_p;
    int idx = blockIdx.y * gridDim.x + blockIdx.x;
    out[idx * 8 + 0] = blockIdx.x;
    out[idx * 8 + 1] = blockIdx.y;
    out[idx * 8 + 2] = get_smid();
    out[idx * 8 + 3] = get_nsmid();
    out[idx * 8 + 4] = (uint64_t)((cdim_x << 8) | cdim_y);
    out[idx * 8 + 5] = (uint64_t)rank;
    out[idx * 8 + 6] = t0;
    out[idx * 8 + 7] = c1 - c0;
}

// ============================================================================
// PROBE 2A: Pointer-Chasing Cache/L2/HBM Latency Cliff
// p0 = uint32_t* next_idx (random cycle of stride 128B), p1 = uint64_t* out
// a0 = iters, a1 = mode (0=ca L1+L2, 1=cg L2-only bypass L1)
// ============================================================================
extern "C" __global__ void p2_pchase(void* p0, void* p1, void* unused, int64_t iters, int64_t mode) {
    if (threadIdx.x != 0) return;
    const uint32_t* arr = (const uint32_t*)p0;
    uint32_t idx = 0;
    // Warmup pass
    for (int64_t i = 0; i < iters / 4; ++i) {
        if (mode == 0) asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(arr + idx));
        else           asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(arr + idx));
    }
    uint64_t t0 = get_gtimer(), c0 = clock64();
    #pragma unroll 1
    for (int64_t i = 0; i < iters; ++i) {
        if (mode == 0) asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(arr + idx));
        else           asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(arr + idx));
    }
    uint64_t c1 = clock64(), t1 = get_gtimer();
    uint64_t* out = (uint64_t*)p1;
    out[0] = c1 - c0;
    out[1] = t1 - t0;
    out[2] = idx;
    out[3] = get_smid();
}

// ============================================================================
// PROBE 2B: Multi-SM Streaming Bandwidth (L2 & HBM3e & Per-Die vs Cross-Die)
// p0 = const uint4* src, p1 = uint64_t* out, a0 = n_vec4, a1 = reps
// ============================================================================
extern "C" __global__ void p2_stream_bw(void* p0, void* p1, void* unused, int64_t n_vec4, int64_t reps) {
    const uint4* src = (const uint4*)p0;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    uint64_t t0 = get_gtimer(), c0 = clock64();
    #pragma unroll 1
    for (int64_t r = 0; r < reps; ++r) {
        for (int64_t i = tid; i < n_vec4; i += stride) {
            uint4 v;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t* out = (uint64_t*)p1;
        out[0] = c1 - c0;
        out[1] = t1 - t0;
        out[2] = acc;
        out[3] = get_smid();
    }
}

// ============================================================================
// PROBE 2C: Local SMEM vs Distributed Shared Memory (DSM) Latency & BW
// Launched with cluster (2, 1, 1), blockDim = 128
// ============================================================================
extern "C" __global__ void p2_smem_dsm(void* p0, void* p1, void* unused, int64_t iters, int64_t unused_a1) {
    extern __shared__ __align__(1024) uint32_t sbuf[];
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));
    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += blockDim.x) sbuf[i] = (i + 32) & 4095;
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    const int base_loc = static_cast<int>(__cvta_generic_to_shared(sbuf));
    const int base_rem = mapa_cluster(base_loc, rank ^ 1);

    uint64_t loc_c = 0, rem_c = 0, bw_c = 0;
    uint32_t sink = 0;
    if (tid == 0) {
        uint32_t idx = 0;
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int i = 0; i < (int)iters; ++i) {
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(idx) : "r"(base_loc + (idx << 2)));
        }
        loc_c = clock64() - c0;
        sink ^= idx;

        idx = 0;
        c0 = clock64();
        #pragma unroll 1
        for (int i = 0; i < (int)iters; ++i) {
            asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(idx) : "r"(base_rem + (idx << 2)));
        }
        rem_c = clock64() - c0;
        sink ^= idx;
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    // DSM read bandwidth: all 128 threads read 16B per step x 256 steps from peer SMEM
    uint64_t bc0 = clock64();
    uint32_t a0=0,a1=0,a2=0,a3=0;
    #pragma unroll 1
    for (int r = 0; r < 256; ++r) {
        int off = ((tid + (r * 7)) & 1023) << 4;
        uint32_t x0,x1,x2,x3;
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(base_rem + off));
        a0 ^= x0; a1 ^= x1; a2 ^= x2; a3 ^= x3;
    }
    __syncthreads();
    bw_c = clock64() - bc0;
    sink ^= a0 ^ a1 ^ a2 ^ a3;
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    if (rank == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = loc_c;
        out[1] = rem_c;
        out[2] = bw_c;
        out[3] = sink;
    }
}

// ============================================================================
// PROBE 3A: tcgen05.alloc / dealloc / MMA (FP16, BF16, FP8 E4M3) / commit
// Launched with cluster (2, 1, 1), blockDim = 128 (or grid=(N_SM,1) for power sweep!)
// a0 = kind_mode:
//   0 = FP16 2CTA N=256 (M=256, K=16)
//   1 = FP16 2CTA N=224
//   2 = FP16 2CTA N=128
//   3 = FP16 2CTA N=64
//   4 = BF16 2CTA N=256
//   5 = FP8 E4M3 2CTA N=256 (K=32!)
//   6 = FP16 1CTA N=256 (M=128, K=16)
// a1 = n_mma_steps (e.g. 512 or 4096)
// ============================================================================
extern "C" __global__ void p3_tcgen05_mma(void* p0, void* p1, void* unused, int64_t mode, int64_t steps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 65536;
    const int tmem_a = mbar + 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = tid; i < 16384; i += blockDim.x) reinterpret_cast<uint32_t*>(smem_ptr)[i] = 0x3C003C00u;

    if (tid == 0) {
        mbarrier_init(mbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");

    uint64_t c_alloc = 0, c_issue = 0, c_drain = 0, c_dealloc = 0, t_tot = 0, c_tot = 0;
    if (wid == 0) {
        uint64_t c0 = clock64();
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
        c_alloc = clock64() - c0;

        uint64_t ad = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61)|desc_encode(smem);
        uint64_t bd = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61)|desc_encode(smem + 32768);

        uint32_t N = (mode == 1) ? 224U : (mode == 2) ? 128U : (mode == 3) ? 64U : 256U;
        uint32_t fmt = (mode == 4) ? ((1U<<7)|(1U<<10)) : 0U;
        uint32_t id = (1U<<4) | fmt | ((N>>3)<<17) | ((256U>>4)<<24);

        if (rank == 0 && elect_sync()) {
            uint64_t ts = get_gtimer(), cs = clock64();
            #pragma unroll 1
            for (int64_t s = 0; s < steps; ++s) {
                int en = (s > 0) ? 1 : 0;
                if (mode == 5) {
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
                        :: "r"(0), "l"(ad), "l"(bd), "r"(id), "r"(en));
                } else {
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}"
                        :: "r"(0), "l"(ad), "l"(bd), "r"(id), "r"(en));
                }
            }
            c_issue = clock64() - cs;
            uint64_t cd0 = clock64();
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
            mbarrier_wait(mbar, 0);
            c_drain = clock64() - cd0;
            c_tot = clock64() - cs;
            t_tot = get_gtimer() - ts;
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
        uint64_t ce0 = clock64();
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(0));
        c_dealloc = clock64() - ce0;
    } else {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    }

    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = c_alloc; out[1] = c_issue; out[2] = c_drain; out[3] = c_tot; out[4] = t_tot; out[5] = c_dealloc; out[6] = get_smid();
    }
}

extern "C" __global__ void p3_tcgen05_mma_1cta(void* p0, void* p1, void* unused, int64_t mode, int64_t steps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 65536;
    const int tmem_a = mbar + 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    for (int i = tid; i < 16384; i += blockDim.x) reinterpret_cast<uint32_t*>(smem_ptr)[i] = 0x3C003C00u;

    if (tid == 0) {
        mbarrier_init(mbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();

    uint64_t c_alloc = 0, c_issue = 0, c_drain = 0, c_dealloc = 0, t_tot = 0, c_tot = 0;
    if (wid == 0) {
        uint64_t c0 = clock64();
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
        c_alloc = clock64() - c0;

        uint64_t ad = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61)|desc_encode(smem);
        uint64_t bd = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61)|desc_encode(smem + 32768);
        uint32_t id = (1U<<4) | ((256U>>3)<<17) | ((128U>>4)<<24);

        if (elect_sync()) {
            uint64_t ts = get_gtimer(), cs = clock64();
            #pragma unroll 1
            for (int64_t s = 0; s < steps; ++s) {
                int en = (s > 0) ? 1 : 0;
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}"
                    :: "r"(0), "l"(ad), "l"(bd), "r"(id), "r"(en));
            }
            c_issue = clock64() - cs;
            uint64_t cd0 = clock64();
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(mbar) : "memory");
            mbarrier_wait(mbar, 0);
            c_drain = clock64() - cd0;
            c_tot = clock64() - cs;
            t_tot = get_gtimer() - ts;
        }
        uint64_t ce0 = clock64();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(0));
        c_dealloc = clock64() - ce0;
    }
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = c_alloc; out[1] = c_issue; out[2] = c_drain; out[3] = c_tot; out[4] = t_tot; out[5] = c_dealloc; out[6] = get_smid();
    }
}

// ============================================================================
// PROBE 3B: TMEM LDTM & STSM.T Latency + Multi-WG (1/2/3 WG) Saturation
// blockDim = 128 (1-WG), 256 (2-WG), or 384 (3-WG)
// a0 = test_id:
//   0 = LDTM.16x256b.x1 latency (wait each)
//   1 = LDTM.16x256b.x4 latency (wait each)
//   2 = LDTM.16x256b.x8 latency (wait each)
//   3 = LDTM.32x32b.x16 latency (wait each)
//   4 = LDTM.32x32b.x32 latency (wait each)
//   5 = Pipelined 2x LDTM.16x256b.x4 + single wait (our proposed epi optimization!)
//   6 = STSM.16.MT88.4 sustained throughput
// a1 = reps (e.g. 256)
// ============================================================================
extern "C" __global__ void p3_tmem_ldtm_stsm(void* p0, void* p1, void* unused, int64_t test_id, int64_t reps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int tmem_a = smem + 65536;
    const int tid = threadIdx.x, wid = tid >> 5, lwid = wid & 3, wg = wid >> 2, lane = tid & 31;

    if (wid == 0) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
    __syncthreads();

    const int ta0 = ((lwid * 32) << 16) + wg * 64;
    const int ta1 = ((lwid * 32 + 16) << 16) + wg * 64;
    uint32_t sink = 0;

    __syncthreads();
    uint64_t t0 = get_gtimer(), c0 = clock64();
    if (test_id == 0) {
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t f0,f1,f2,f3;
            asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];\n\ttcgen05.wait::ld.sync.aligned;"
                : "=r"(f0),"=r"(f1),"=r"(f2),"=r"(f3) : "r"(ta0 + ((int)(r&7)<<2)));
            sink ^= f0 ^ f3;
        }
    } else if (test_id == 1) {
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t f[16];
            asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n\ttcgen05.wait::ld.sync.aligned;"
                : "=r"(f[0]),"=r"(f[1]),"=r"(f[2]),"=r"(f[3]),"=r"(f[4]),"=r"(f[5]),"=r"(f[6]),"=r"(f[7]),
                  "=r"(f[8]),"=r"(f[9]),"=r"(f[10]),"=r"(f[11]),"=r"(f[12]),"=r"(f[13]),"=r"(f[14]),"=r"(f[15])
                : "r"(ta0 + ((int)(r&3)<<4)));
            sink ^= f[0] ^ f[15];
        }
    } else if (test_id == 2) {
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t f[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n\ttcgen05.wait::ld.sync.aligned;"
                : "=r"(f[0]),"=r"(f[1]),"=r"(f[2]),"=r"(f[3]),"=r"(f[4]),"=r"(f[5]),"=r"(f[6]),"=r"(f[7]),
                  "=r"(f[8]),"=r"(f[9]),"=r"(f[10]),"=r"(f[11]),"=r"(f[12]),"=r"(f[13]),"=r"(f[14]),"=r"(f[15]),
                  "=r"(f[16]),"=r"(f[17]),"=r"(f[18]),"=r"(f[19]),"=r"(f[20]),"=r"(f[21]),"=r"(f[22]),"=r"(f[23]),
                  "=r"(f[24]),"=r"(f[25]),"=r"(f[26]),"=r"(f[27]),"=r"(f[28]),"=r"(f[29]),"=r"(f[30]),"=r"(f[31])
                : "r"(ta0 + ((int)(r&1)<<5)));
            sink ^= f[0] ^ f[31];
        }
    } else if (test_id == 3) {
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t f[16];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n\ttcgen05.wait::ld.sync.aligned;"
                : "=r"(f[0]),"=r"(f[1]),"=r"(f[2]),"=r"(f[3]),"=r"(f[4]),"=r"(f[5]),"=r"(f[6]),"=r"(f[7]),
                  "=r"(f[8]),"=r"(f[9]),"=r"(f[10]),"=r"(f[11]),"=r"(f[12]),"=r"(f[13]),"=r"(f[14]),"=r"(f[15])
                : "r"(ta0 + ((int)(r&3)<<4)));
            sink ^= f[0] ^ f[15];
        }
    } else if (test_id == 4) {
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t f[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n\ttcgen05.wait::ld.sync.aligned;"
                : "=r"(f[0]),"=r"(f[1]),"=r"(f[2]),"=r"(f[3]),"=r"(f[4]),"=r"(f[5]),"=r"(f[6]),"=r"(f[7]),
                  "=r"(f[8]),"=r"(f[9]),"=r"(f[10]),"=r"(f[11]),"=r"(f[12]),"=r"(f[13]),"=r"(f[14]),"=r"(f[15]),
                  "=r"(f[16]),"=r"(f[17]),"=r"(f[18]),"=r"(f[19]),"=r"(f[20]),"=r"(f[21]),"=r"(f[22]),"=r"(f[23]),
                  "=r"(f[24]),"=r"(f[25]),"=r"(f[26]),"=r"(f[27]),"=r"(f[28]),"=r"(f[29]),"=r"(f[30]),"=r"(f[31])
                : "r"(ta0 + ((int)(r&1)<<5)));
            sink ^= f[0] ^ f[31];
        }
    } else if (test_id == 5) {
        // Pipelined 2x LDTM.16x256b.x4 BEFORE single wait::ld
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            uint32_t a[16], b[16];
            int off = ((int)(r&3)<<4);
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%32];\n\t"
                "tcgen05.ld.sync.aligned.16x256b.x4.b32 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%33];\n\t"
                "tcgen05.wait::ld.sync.aligned;"
                : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]),"=r"(a[4]),"=r"(a[5]),"=r"(a[6]),"=r"(a[7]),
                  "=r"(a[8]),"=r"(a[9]),"=r"(a[10]),"=r"(a[11]),"=r"(a[12]),"=r"(a[13]),"=r"(a[14]),"=r"(a[15]),
                  "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]),"=r"(b[4]),"=r"(b[5]),"=r"(b[6]),"=r"(b[7]),
                  "=r"(b[8]),"=r"(b[9]),"=r"(b[10]),"=r"(b[11]),"=r"(b[12]),"=r"(b[13]),"=r"(b[14]),"=r"(b[15])
                : "r"(ta0 + off), "r"(ta1 + off));
            sink ^= a[0] ^ b[15];
        }
    } else {
        // STSM.16.MT88.4 sustained throughput
        int addr = smem + wid * 4096 + (lane * 16);
        uint32_t v0=tid, v1=tid+1, v2=tid+2, v3=tid+3;
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1,%2,%3,%4};"
                :: "r"(addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
        }
        sink = v0;
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();

    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(0));
    if (tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = c1 - c0;
        out[1] = t1 - t0;
        out[2] = sink;
    }
}
