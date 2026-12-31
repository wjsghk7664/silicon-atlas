#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint64_t get_gtimer() { uint64_t r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ uint32_t elect_sync() { uint32_t p=0; asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}" : "+r"(p) : "r"(0xFFFFFFFFu)); return p; }
__device__ __forceinline__ void mbarrier_init(int a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mbarrier_wait(int a, int p) { uint32_t t=0x989680; asm volatile("{\n\t.reg .pred P1;\n\tLW:\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t@P1 bra.uni LD;\n\tbra.uni LW;\n\tLD:\n\t}" :: "r"(a), "r"(p), "r"(t)); }
__device__ __forceinline__ void mbarrier_arrive_expect_tx(int a, int s) { asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(s) : "memory"); }
__device__ __forceinline__ void tma_bulk_g2s(int dst, const void* src, int bytes, int mbar) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory"); }
__device__ __forceinline__ constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

// ============================================================================
// P2-1: True Peak HBM3e Bandwidth (4x ILP streaming loads, 592 CTAs x 256t)
// p0 = const uint4* src, p1 = uint64_t* sink, a0 = n_vec4, a1 = reps
// ============================================================================
extern "C" __global__ void p2_hbm3e_peak(void* p0, void* p1, void* unused, int64_t n_vec4, int64_t reps) {
    const uint4* src = (const uint4*)p0;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 1
    for (int64_t r = 0; r < reps; ++r) {
        int64_t i = tid;
        for (; i + 3 * stride < n_vec4; i += 4 * stride) {
            uint4 v0, v1, v2, v3;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(src + i));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src + i + stride));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(src + i + 2 * stride));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + i + 3 * stride));
            a0 ^= v0.x ^ v1.x ^ v2.x ^ v3.x;
            a1 ^= v0.y ^ v1.y ^ v2.y ^ v3.y;
            a2 ^= v0.z ^ v1.z ^ v2.z ^ v3.z;
            a3 ^= v0.w ^ v1.w ^ v2.w ^ v3.w;
        }
        for (; i < n_vec4; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(src + i));
            a0 ^= v.x; a1 ^= v.y; a2 ^= v.z; a3 ^= v.w;
        }
    }
    if ((a0 ^ a1 ^ a2 ^ a3) == 0xDEADBEEFu) ((uint64_t*)p1)[0] = a0;
}

// ============================================================================
// P2-2: TMA Bulk G2S Cold HBM Latency vs Queue Depth (1, 2, 4, 7 stages)
// Each CTA loads `qdepth` x 30KB chunks from distinct HBM offsets (30KB * 7 * 148 = 31MB)
// Measures EXACT latency for stage 0 to arrive + all qdepth stages to arrive!
// p0 = const char* src, p1 = uint64_t* out, a0 = qdepth (1..7), a1 = bytes_per_stage (30720)
// ============================================================================
extern "C" __global__ void p2_tma_k0_depth(void* p0, void* p1, void* unused, int64_t qdepth, int64_t chunk_bytes) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 215040;
    const int tid = threadIdx.x;
    if (tid < 8) mbarrier_init(mbar + tid * 8, 1);
    __syncwarp();
    if (tid == 0) asm volatile("fence.mbarrier_init.release.cluster;");
    __syncthreads();
    if (tid == 0) {
        const char* base = (const char*)p0 + (int64_t)blockIdx.x * 262144;
        uint64_t t0 = get_gtimer(), c0 = clock64();
        #pragma unroll 1
        for (int s = 0; s < (int)qdepth; ++s) {
            tma_bulk_g2s(smem + s * (int)chunk_bytes, base + s * 32768, (int)chunk_bytes, mbar + s * 8);
            mbarrier_arrive_expect_tx(mbar + s * 8, (int)chunk_bytes);
        }
        uint64_t c_iss = clock64();
        mbarrier_wait(mbar, 0);
        uint64_t c_s0 = clock64(), t_s0 = get_gtimer();
        for (int s = 1; s < (int)qdepth; ++s) mbarrier_wait(mbar + s * 8, 0);
        uint64_t c_all = clock64(), t_all = get_gtimer();
        uint64_t* out = (uint64_t*)p1;
        int b = blockIdx.x * 6;
        out[b + 0] = c_iss - c0;
        out[b + 1] = c_s0 - c0;
        out[b + 2] = t_s0 - t0;
        out[b + 3] = c_all - c0;
        out[b + 4] = t_all - t0;
        out[b + 5] = (uint64_t)smem_ptr[0];
    }
}

// ============================================================================
// P2-3: 100%-Duty Pure tcgen05.mma.cta_group::2 (4x unrolled, 0 read-barrier stall!)
// Tests REAL data-dependent switching power under 1000W TDP:
//   p0 = 32KB SMEM A pattern (zeros / 1.0 / random U(0,1) FP16)
//   p1 = 32KB SMEM B pattern
//   p2 = uint64_t* out
//   a0 = mode (0=FP16 N=224, 1=FP16 N=256, 2=FP8 N=256)
//   a1 = outer_iters (each outer iter issues 4x back-to-back UTCHMMA)
// ============================================================================
extern "C" __global__ void p4_pure_tc_100pct(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 65536;
    const int tmem_a = mbar + 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));

    const uint4* srcA = (const uint4*)p0;
    const uint4* srcB = (const uint4*)p1;
    uint4* dstA = (uint4*)smem_ptr;
    uint4* dstB = (uint4*)(smem_ptr + 32768);
    for (int i = tid; i < 2048; i += blockDim.x) {
        dstA[i] = srcA[i];
        dstB[i] = srcB[i];
    }
    if (tid == 0) {
        mbarrier_init(mbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");

    if (wid == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
        constexpr uint64_t Ab = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        constexpr uint64_t Bb = (desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        const uint32_t N = (mode == 0) ? 224U : 256U;
        const uint32_t id = (1U<<4)|(1U<<15)|((N>>3)<<17)|((256U>>4)<<24);

        if (rank == 0 && elect_sync()) {
            const uint64_t ad0 = Ab | desc_encode(smem);
            const uint64_t bd0 = Bb | desc_encode(smem + 32768);
            const uint64_t ad1 = ad0 + ((16*128)>>4), bd1 = bd0 + 2;
            const uint64_t ad2 = ad1 + ((16*128)>>4), bd2 = bd1 + 2;
            const uint64_t ad3 = ad2 + ((16*128)>>4), bd3 = bd2 + 2;
            uint64_t ts = get_gtimer(), cs = clock64();
            if (mode == 2) {
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad1), "l"(bd1), "r"(id), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad2), "l"(bd2), "r"(id), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad3), "l"(bd3), "r"(id), "r"(one));
                }
            } else {
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad1), "l"(bd1), "r"(id), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad2), "l"(bd2), "r"(id), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad3), "l"(bd3), "r"(id), "r"(one));
                }
            }
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
            mbarrier_wait(mbar, 0);
            uint64_t c_tot = clock64() - cs, t_tot = get_gtimer() - ts;
            if (blockIdx.x == 0) {
                uint64_t* out = (uint64_t*)p2;
                out[0] = c_tot;
                out[1] = t_tot;
            }
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(0));
    } else {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    }
}
