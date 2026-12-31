#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint64_t get_gtimer() { uint64_t r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ uint32_t elect_sync() { uint32_t p=0; asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}" : "+r"(p) : "r"(0xFFFFFFFFu)); return p; }
__device__ __forceinline__ void mbarrier_init(int a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mbarrier_wait(int a, int p) { uint32_t t=0x989680; asm volatile("{\n\t.reg .pred P1;\n\tLW:\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t@P1 bra.uni LD;\n\tbra.uni LW;\n\tLD:\n\t}" :: "r"(a), "r"(p), "r"(t)); }
__device__ __forceinline__ constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

// ============================================================================
// P3-1: NVFP4 (mxf4nvf4 block16) + MXFP4 (mxf4 block32) + MXFP8 (mxf8f6f4)
//       + tcgen05.cp (32x128b.warpx4 & 128x256b) + TS-MMA (A in TMEM)
// Launched with cluster (2, 1, 1), blockDim = 128
// mode (a0):
//   0 = tcgen05.cp.cta_group::2.32x128b.warpx4 (SF broadcast SMEM -> TMEM)
//   1 = NVFP4 block_scale.block16 (M=256, N=256, K=64, UE4M3 scale_format=0)
//   2 = MXFP8 block_scale (M=256, N=256, K=32, UE8M0 scale_format=1)
//   3 = FP16 TS-MMA (A in TMEM [+256], B in SMEM, M=256, N=256, K=16)
//   4 = MXFP4 block_scale.block32 (M=256, N=256, K=64, UE8M0 scale_format=1)
//   5 = tcgen05.cp.cta_group::2.128x256b (Bulk 4KB SMEM -> TMEM copy)
// ============================================================================
extern "C" __global__ void p3_nvfp4_mxfp8_ts(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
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
    for (int i = tid; i < 2048; i += blockDim.x) { dstA[i] = srcA[i]; dstB[i] = srcB[i]; }

    if (tid == 0) {
        mbarrier_init(mbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");

    if (wid == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
        __syncwarp();
        const uint32_t tbase = *reinterpret_cast<const uint32_t*>(smem_ptr + 65536 + 16);
        // Official CUTLASS SmemDescriptor (mma_sm100_desc.hpp):
        // SWIZZLE_128B K-major: LBO = 16B (1), SBO = 1024B (64), version = 1 (bit 46), layout = 2 (bits 63:61)
        constexpr uint64_t Ab  = (desc_encode(16)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        constexpr uint64_t Bb  = (desc_encode(16)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        // SWIZZLE_NONE for UTCCP 32x128b.warpx4: LBO = 16B (1), SBO = 128B (8), version = 1, layout = 0
        constexpr uint64_t Sfb = (desc_encode(16)<<16)|(desc_encode(8*16)<<32)|(1ULL<<46);
        // SWIZZLE_NONE for UTCCP 128x256b: LBO = 16B (1), SBO = 256B (16), version = 1, layout = 0
        constexpr uint64_t Cpb = (desc_encode(16)<<16)|(desc_encode(8*32)<<32)|(1ULL<<46);
        const uint64_t ad0 = Ab  | desc_encode(smem);
        const uint64_t bd0 = Bb  | desc_encode(smem + 32768);
        const uint64_t sfd = Sfb | desc_encode(smem);
        const uint64_t cpd = Cpb | desc_encode(smem);

        if (rank == 0 && elect_sync()) {
            const uint32_t td = tbase;
            const uint32_t sfa = tbase + 256;
            const uint32_t sfb = tbase + 320;
            // Pre-populate scale factors into TMEM cols +256 and +320
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(sfa), "l"(sfd));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(sfb), "l"(sfd));

            uint64_t ts = get_gtimer(), cs = clock64();
            if (mode == 0) {
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tbase + 256), "l"(sfd));
                    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tbase + 260), "l"(sfd));
                    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tbase + 264), "l"(sfd));
                    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tbase + 268), "l"(sfd));
                }
            } else if (mode == 5) {
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;" :: "r"(tbase + 256), "l"(cpd));
                    asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;" :: "r"(tbase + 264), "l"(cpd));
                    asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;" :: "r"(tbase + 272), "l"(cpd));
                    asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;" :: "r"(tbase + 280), "l"(cpd));
                }
            } else if (mode == 1) {
                // NVFP4 (block16, UE4M3): a_fmt=1 (e2m1), b_fmt=1 (e2m1), n=32 (256>>3), scale_fmt=0 (UE4M3), m=16 (256>>4)
                constexpr uint32_t id_nvfp4 = (1U<<7)|(1U<<10)|((256U>>3)<<17)|(0U<<23)|((256U>>4)<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_nvfp4), "r"(sfa), "r"(sfb), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_nvfp4), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_nvfp4), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_nvfp4), "r"(sfa), "r"(sfb), "r"(one));
                }
            } else if (mode == 4) {
                // MXFP4 (block32, UE8M0): a_fmt=1 (e2m1), b_fmt=1 (e2m1), n=32, scale_fmt=1 (UE8M0), m=16
                constexpr uint32_t id_mxfp4 = (1U<<7)|(1U<<10)|((256U>>3)<<17)|(1U<<23)|((256U>>4)<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp4), "r"(sfa), "r"(sfb), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp4), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp4), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp4), "r"(sfa), "r"(sfb), "r"(one));
                }
            } else if (mode == 2) {
                // MXFP8 (block32, UE8M0): a_fmt=0 (e4m3), b_fmt=0 (e4m3), n=32, scale_fmt=1 (UE8M0), m=16
                constexpr uint32_t id_mxfp8 = ((256U>>3)<<17)|(1U<<23)|((256U>>4)<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp8), "r"(sfa), "r"(sfb), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp8), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp8), "r"(sfa), "r"(sfb), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" :: "r"(td), "l"(ad0), "l"(bd0), "r"(id_mxfp8), "r"(sfa), "r"(sfb), "r"(one));
                }
            } else {
                // FP16 TS-MMA: A directly from TMEM [tbase+256], B from SMEM! (FlashAttention-4 PV GEMM)
                constexpr uint32_t id_fp16 = (1U<<4)|((256U>>3)<<17)|((256U>>4)<<24);
                const uint32_t a_tmem = tbase + 256;
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int en = (s > 0) ? 1 : 0, one = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}" :: "r"(td), "r"(a_tmem), "l"(bd0), "r"(id_fp16), "r"(en));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}" :: "r"(td), "r"(a_tmem), "l"(bd0), "r"(id_fp16), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}" :: "r"(td), "r"(a_tmem), "l"(bd0), "r"(id_fp16), "r"(one));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}" :: "r"(td), "r"(a_tmem), "l"(bd0), "r"(id_fp16), "r"(one));
                }
            }
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
            mbarrier_wait(mbar, 0);
            uint64_t c_tot = clock64() - cs, t_tot = get_gtimer() - ts;
            if (blockIdx.x == 0) {
                uint64_t* out = (uint64_t*)p2;
                out[0] = c_tot; out[1] = t_tot;
            }
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tbase));
    } else {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    }
}

// ============================================================================
// P3-2: TMEM Write (tcgen05.st / STTM) Bandwidth Ceiling (1-WG vs 2-WG vs 3-WG)
// a0: 0=16x256b.x1, 1=16x256b.x4, 2=16x256b.x8, 3=32x32b.x16, 4=32x32b.x32
// ============================================================================
extern "C" __global__ void p3_sttm_bw(void* p0, void* unused1, void* unused2, int64_t mode, int64_t reps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int tid = threadIdx.x, wid = tid >> 5, lwid = wid & 3, wg = wid >> 2;
    if (wid == 0) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem));
    __syncthreads();

    const int ta = ((lwid * 32) << 16) + wg * 64;
    uint32_t r0 = tid, r1 = tid + 1, r2 = tid + 2, r3 = tid + 3;
    __syncthreads();
    uint64_t c0 = clock64();
    if (mode == 0) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};\n\ttcgen05.wait::st.sync.aligned;"
                :: "r"(ta + ((int)(i&7)<<2)), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
    } else if (mode == 1) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("tcgen05.st.sync.aligned.16x256b.x4.b32 [%0], {%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4};\n\ttcgen05.wait::st.sync.aligned;"
                :: "r"(ta + ((int)(i&3)<<4)), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
    } else if (mode == 2) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("tcgen05.st.sync.aligned.16x256b.x8.b32 [%0], {%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4};\n\ttcgen05.wait::st.sync.aligned;"
                :: "r"(ta + ((int)(i&1)<<5)), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
    } else if (mode == 3) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4};\n\ttcgen05.wait::st.sync.aligned;"
                :: "r"(ta + ((int)(i&3)<<4)), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
    } else {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4,%1,%2,%3,%4};\n\ttcgen05.wait::st.sync.aligned;"
                :: "r"(ta + ((int)(i&1)<<5)), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (wid == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(0));
    if (tid == 0) ((uint64_t*)p0)[0] = c1 - c0;
}

// ============================================================================
// P3-3: SFU (MUFU.EX2 / MUFU.RCP) + FP32 FMA + FP16x2 FMA + Concurrent EX2+TC Overlap
// Launched with cluster (2, 1, 1), blockDim = 160 (4 compute warps + 1 TC warp)
// mode (a0):
//   0 = MUFU.EX2 standalone (4 warps = 128t)
//   1 = MUFU.RCP standalone (4 warps = 128t)
//   2 = FP32 FMA standalone (4 warps = 128t)
//   3 = FP16x2 FMA standalone (4 warps = 128t)
//   4 = CONCURRENT MUFU.EX2 (Warp 0..3) + UTCHMMA.2CTA FP16 N=256 (Warp 4)!
// ============================================================================
extern "C" __global__ void p3_sfu_tc_overlap(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 65536, tmem_a = mbar + 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (tid == 0) { mbarrier_init(mbar, 1); asm volatile("fence.mbarrier_init.release.cluster;"); }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    if (wid == 4) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");

    uint64_t c_alu = 0, c_tc = 0;
    float s_sink = 0.0f;
    if (wid < 4) {
        float x0 = 0.1f + (tid & 7) * 0.01f, x1 = 0.2f, x2 = 0.3f, x3 = 0.4f;
        float a = 0.9999f, b = 0.0001f;
        uint32_t h0 = 0x3C003C00u, h1 = 0x3C003C00u, h2 = 0x3C003C00u, h3 = 0x3C003C00u;
        uint64_t c0 = clock64();
        if (mode == 0 || mode == 4) {
            #pragma unroll 1
            for (int64_t i = 0; i < iters; ++i) {
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x0));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x1));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x2));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x3));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x0));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x1));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x2));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x3));
            }
        } else if (mode == 1) {
            #pragma unroll 1
            for (int64_t i = 0; i < iters; ++i) {
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x0));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x1));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x2));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x3));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x0));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x1));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x2));
                asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(x3));
            }
        } else if (mode == 2) {
            #pragma unroll 1
            for (int64_t i = 0; i < iters; ++i) {
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x0) : "f"(x0), "f"(x0), "f"(x0), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x1) : "f"(x1), "f"(x1), "f"(x1), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x2) : "f"(x2), "f"(x2), "f"(x2), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x3) : "f"(x3), "f"(x3), "f"(x3), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x0) : "f"(x0), "f"(x0), "f"(x0), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x1) : "f"(x1), "f"(x1), "f"(x1), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x2) : "f"(x2), "f"(x2), "f"(x2), "f"(a), "f"(b));
                asm volatile("fma.rn.f32 %0, %0, %4, %5;" : "+f"(x3) : "f"(x3), "f"(x3), "f"(x3), "f"(a), "f"(b));
            }
        } else {
            #pragma unroll 1
            for (int64_t i = 0; i < iters; ++i) {
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h0) : "r"(h1), "r"(h2));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h1) : "r"(h2), "r"(h3));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h2) : "r"(h3), "r"(h0));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h3) : "r"(h0), "r"(h1));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h0) : "r"(h1), "r"(h2));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h1) : "r"(h2), "r"(h3));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h2) : "r"(h3), "r"(h0));
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(h3) : "r"(h0), "r"(h1));
            }
            x0 = (float)h0;
        }
        asm volatile("bar.sync 1, 128;");
        c_alu = clock64() - c0;
        s_sink = x0 + x1 + x2 + x3;
    } else if (wid == 4 && mode == 4 && rank == 0 && elect_sync()) {
        constexpr uint64_t Ab = (desc_encode(64*128)<<16)|(desc_encode(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        const uint64_t ad0 = Ab | desc_encode(smem), bd0 = Ab | desc_encode(smem + 32768);
        constexpr uint32_t id = (1U<<4)|((256U>>3)<<17)|((256U>>4)<<24);
        uint64_t c0 = clock64();
        int64_t tc_iters = iters / 4; // match ~duration of EX2 loop
        #pragma unroll 1
        for (int64_t s = 0; s < tc_iters; ++s) {
            int en = (s > 0) ? 1 : 0, one = 1;
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(en));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(one));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(one));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(0), "l"(ad0), "l"(bd0), "r"(id), "r"(one));
        }
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
        mbarrier_wait(mbar, 0);
        c_tc = clock64() - c0;
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    if (wid == 4) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(0));
    if (blockIdx.x == 0) {
        if (tid == 0) { ((uint64_t*)p0)[0] = c_alu; ((uint64_t*)p0)[2] = (uint64_t)(s_sink == 12345.0f); }
        if (tid == 128) ((uint64_t*)p0)[1] = c_tc;
    }
}

// ============================================================================
// P3-4: Blackwell Hardware Cluster Launch Control (CLC) vs Software atomicAdd
// Launched with grid=(148*8, 1) for CLC, grid=(148, 1) for atomicAdd
// ============================================================================
extern "C" __global__ void p3_clc_scheduler(void* p0, void* p1, void* unused, int64_t use_clc, int64_t total_tiles) {
    __shared__ __align__(16) uint4 clc_resp;
    __shared__ __align__(8) uint64_t clc_mbar;
    const int tid = threadIdx.x;
    if (tid != 0) return;

    if (use_clc) {
        const int r_addr = static_cast<int>(__cvta_generic_to_shared(&clc_resp));
        const int m_addr = static_cast<int>(__cvta_generic_to_shared(&clc_mbar));
        mbarrier_init(m_addr, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
        int phase = 0, stolen = 0;
        uint64_t c0 = clock64(), t0 = get_gtimer();
        while (true) {
            asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], 16;" :: "r"(m_addr) : "memory");
            asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" :: "r"(r_addr), "r"(m_addr) : "memory");
            mbarrier_wait(m_addr, phase);
            phase ^= 1;
            int ok = 0, cx = 0;
            asm volatile(
                "{\n\t.reg .b128 r;\n\t.reg .pred p;\n\t"
                "ld.shared.b128 r, [%2];\n\t"
                "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n\t"
                "selp.s32 %0, 1, 0, p;\n\t"
                "@p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, _, _, _}, r;\n\t}"
                : "=r"(ok), "=r"(cx) : "r"(r_addr)
            );
            if (!ok) break;
            stolen += (cx >= 0) ? 1 : 0;
        }
        uint64_t c1 = clock64(), t1 = get_gtimer();
        atomicAdd((unsigned long long*)p0, (unsigned long long)(stolen + 1)); // +1 for own initial CTA
        atomicAdd((unsigned long long*)p0 + 1, (unsigned long long)(c1 - c0));
        atomicAdd((unsigned long long*)p0 + 2, (unsigned long long)stolen);
        atomicMax((unsigned long long*)p0 + 3, (unsigned long long)(t1 - t0));
    } else {
        // Software atomicAdd dynamic work queue baseline
        uint32_t* q = (uint32_t*)p1;
        int cnt = 0;
        uint64_t c0 = clock64(), t0 = get_gtimer();
        while (true) {
            uint32_t id = atomicAdd(q, 1u);
            if (id >= (uint32_t)total_tiles) break;
            cnt++;
        }
        uint64_t c1 = clock64(), t1 = get_gtimer();
        atomicAdd((unsigned long long*)p0, (unsigned long long)cnt);
        atomicAdd((unsigned long long*)p0 + 1, (unsigned long long)(c1 - c0));
        atomicAdd((unsigned long long*)p0 + 2, (unsigned long long)cnt);
        atomicMax((unsigned long long*)p0 + 3, (unsigned long long)(t1 - t0));
    }
}

// ============================================================================
// P3-5: Device-Side tensormap.replace + cp_fenceproxy Latency (MoE Grouped GEMM)
// p0 = global CUtensorMap* dst, p1 = const CUtensorMap* tmpl, p2 = uint64_t* out
// NOTE: tensormap.cp_fenceproxy...sync.aligned is a 32-thread warp-collective op!
// ============================================================================
extern "C" __global__ void p3_tmap_replace(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
    __shared__ __align__(128) uint64_t s_tmap[16];
    const int tid = threadIdx.x;
    if (tid < 16) s_tmap[tid] = ((const uint64_t*)p1)[tid];
    __syncwarp();
    uint64_t s_addr = __cvta_generic_to_shared(s_tmap);
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int64_t i = 0; i < iters; ++i) {
        if (tid == 0) {
            uint64_t fake_ptr = (uint64_t)p0 + ((uint64_t)i << 8);
            asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" :: "l"(s_addr), "l"(fake_ptr) : "memory");
        }
        __syncwarp();
        asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;" :: "l"(p0), "l"(s_tmap) : "memory");
    }
    __syncwarp();
    uint64_t c1 = clock64();
    if (tid == 0) ((uint64_t*)p2)[0] = c1 - c0;
}

// ============================================================================
// P3-6: PDL (Programmatic Dependent Launch) Kernel 1 & Kernel 2
// ============================================================================
extern "C" __global__ void p3_pdl_k1(void* p0, void* unused1, void* unused2, int64_t use_pdl, int64_t spin_cyc) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t c0 = clock64();
        while (clock64() - c0 < (uint64_t)spin_cyc) {}
        ((uint64_t*)p0)[0] = get_gtimer();
        if (use_pdl) asm volatile("griddepcontrol.launch_dependents;");
        // Small epilogue tail after launch_dependents (simulating TMA store drain!)
        uint64_t c1 = clock64();
        while (clock64() - c1 < 2000ULL) {}
        ((uint64_t*)p0)[1] = get_gtimer();
    }
}

extern "C" __global__ void p3_pdl_k2(void* p0, void* unused1, void* unused2, int64_t use_pdl, int64_t unused) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t t_entry = get_gtimer();
        if (use_pdl) asm volatile("griddepcontrol.wait;");
        uint64_t t_after = get_gtimer();
        ((uint64_t*)p0)[2] = t_entry;
        ((uint64_t*)p0)[3] = t_after;
    }
}

// ============================================================================
// P3-7: TMA Hardware Reduce-Add vs Normal TMA Store (p0 = CUtensorMap* in global!)
// ============================================================================
extern "C" __global__ void p3_tma_reduce_bw(void* p0, void* unused1, void* unused2, int64_t is_reduce, int64_t reps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    if (threadIdx.x == 0) {
        int col = (blockIdx.x & 31) * 64;
        int row = (blockIdx.x >> 5) * 64;
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            if (is_reduce) {
                asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];" :: "l"(p0), "r"(col), "r"(row), "r"(smem) : "memory");
            } else {
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];" :: "l"(p0), "r"(col), "r"(row), "r"(smem) : "memory");
            }
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}
