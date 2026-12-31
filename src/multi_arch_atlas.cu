#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint64_t get_gtimer() {
    uint64_t r;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r));
    return r;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// ============================================================================
// COMMON PORTABLE CORE (ALL ARCHITECTURES: sm_70 -> sm_120a)
// ============================================================================

// C1: Launch skew & SMID topology (grid = (sm_count, 1), block = 32)
extern "C" __global__ void c_topo(void* p0, void* p1, void* p2, int64_t a0, int64_t a1) {
    if (threadIdx.x != 0) return;
    uint64_t t0 = get_gtimer();
    uint64_t c0 = clock64();
    uint32_t sm = get_smid();
    // Short spin to measure exact SM clock via delta(clock64)/delta(globaltimer)
    while (clock64() - c0 < 20000ULL) {}
    uint64_t c1 = clock64(), t1 = get_gtimer();
    uint64_t* out = (uint64_t*)p0 + (uint64_t)blockIdx.x * 4ULL;
    out[0] = (uint64_t)sm;
    out[1] = t0;
    out[2] = c1 - c0;
    out[3] = t1 - t0;
}

// C2: Pointer-chasing memory hierarchy latency cliff (128B stride random cycle)
// a0 = iters, a1 = mode (0 = .ca L1+L2, 1 = .cg L1-bypass -> L2)
extern "C" __global__ void c_pchase(void* p0, void* p1, void* p2, int64_t iters, int64_t mode) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t* arr = (const uint32_t*)p0;
    uint32_t idx = 0;
    // Warmup 256 steps
    for (int i = 0; i < 256; ++i) {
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
    out[2] = (uint64_t)idx;
    out[3] = (uint64_t)get_smid();
}

// C3: 4x-ILP Peak L2 & DRAM Bandwidth (read-only .cs.v4, OR copy if p1 != 0)
// a0 = n_vec4, a1 = reps
extern "C" __global__ void c_bw_4xilp(void* p0, void* p1, void* p2, int64_t n_vec4, int64_t reps) {
    const uint4* src = (const uint4*)p0;
    uint4* dst = (uint4*)p1;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t base = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    if (dst == nullptr) {
        for (int64_t r = 0; r < reps; ++r) {
            for (int64_t i = base; i + 3 * stride < n_vec4; i += 4 * stride) {
                uint4 v0, v1, v2, v3;
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(src + i));
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src + i + stride));
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(src + i + 2 * stride));
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + i + 3 * stride));
                acc ^= (v0.x + v1.y + v2.z + v3.w);
            }
        }
        if (acc == 0xDEADBEEFu) ((uint32_t*)p2)[blockIdx.x] = acc;
    } else {
        for (int64_t r = 0; r < reps; ++r) {
            for (int64_t i = base; i + stride < n_vec4; i += 2 * stride) {
                uint4 v0, v1;
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(src + i));
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src + i + stride));
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst + i), "r"(v0.x),"r"(v0.y),"r"(v0.z),"r"(v0.w));
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst + i + stride), "r"(v1.x),"r"(v1.y),"r"(v1.z),"r"(v1.w));
            }
        }
    }
}

// C4: Local SMEM Dependent Latency + Peak Bank Read Bandwidth (blockDim=128)
extern "C" __global__ void c_smem(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
    __shared__ __align__(128) uint32_t s[4096];
    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += blockDim.x) s[i] = (i + 32) & 4095;
    __syncthreads();
    uint64_t lat_c = 0;
    uint32_t idx = 0;
    if (tid == 0) {
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) idx = s[idx];
        lat_c = clock64() - c0;
    }
    __syncthreads();
    // Peak SMEM read BW: 128 threads x 4x uint4 (64B/thread/iter = 8192B/iter)
    const uint4* s4 = (const uint4*)s;
    uint32_t acc = idx;
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int64_t i = 0; i < iters; ++i) {
        int off = (tid + ((int)(i & 15) * 32)) & 1023;
        uint4 a = s4[off];
        uint4 b = s4[(off + 128) & 1023];
        uint4 c = s4[(off + 256) & 1023];
        uint4 d = s4[(off + 384) & 1023];
        acc ^= a.x ^ b.y ^ c.z ^ d.w;
    }
    __syncthreads();
    uint64_t bw_c = clock64() - c0;
    if (tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = lat_c;
        out[1] = bw_c;
        out[2] = (uint64_t)(acc == 0x12345678u);
    }
}

// C5: Compute Pipeline True Peak (8-way independent ILP chains, runtime seed from p1)
// blockDim = 256 (8 warps -> 2 warps/subpartition -> 100% pipeline saturation!)
// mode (a0): 0=FP32_FMA, 1=FP16x2_FMA, 2=INT32_MAD, 3=MUFU_EX2, 4=MUFU_RCP, 5=FP64_FMA
extern "C" __global__ void c_alu_sfu(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    const int tid = threadIdx.x;
    const float* seed = (const float*)p1;
    float s0 = seed[tid], s1 = seed[tid + 256], s2 = seed[tid + 512], s3 = seed[tid + 768];
    float s4 = seed[tid + 1], s5 = seed[tid + 2], s6 = seed[tid + 3], s7 = seed[tid + 4];
    float kA = seed[0], kB = seed[1];
    __syncthreads();
    uint64_t t0 = get_gtimer(), c0 = clock64();
    uint64_t sink = 0;

    if (mode == 0) {
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "fma.rn.f32 %0,%0,%8,%9;\n\tfma.rn.f32 %1,%1,%8,%9;\n\t"
                "fma.rn.f32 %2,%2,%8,%9;\n\tfma.rn.f32 %3,%3,%8,%9;\n\t"
                "fma.rn.f32 %4,%4,%8,%9;\n\tfma.rn.f32 %5,%5,%8,%9;\n\t"
                "fma.rn.f32 %6,%6,%8,%9;\n\tfma.rn.f32 %7,%7,%8,%9;\n\t"
                : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3),"+f"(s4),"+f"(s5),"+f"(s6),"+f"(s7)
                : "f"(kA), "f"(kB));
        }
        sink = (uint64_t)(s0+s1+s2+s3+s4+s5+s6+s7);
    } else if (mode == 1) {
        uint32_t h0 = __float_as_uint(s0) & 0x3FFF3FFFu;
        uint32_t h1 = __float_as_uint(s1) & 0x3FFF3FFFu;
        uint32_t h2 = __float_as_uint(s2) & 0x3FFF3FFFu;
        uint32_t h3 = __float_as_uint(s3) & 0x3FFF3FFFu;
        uint32_t h4 = __float_as_uint(s4) & 0x3FFF3FFFu;
        uint32_t h5 = __float_as_uint(s5) & 0x3FFF3FFFu;
        uint32_t h6 = __float_as_uint(s6) & 0x3FFF3FFFu;
        uint32_t h7 = __float_as_uint(s7) & 0x3FFF3FFFu;
        uint32_t ha = (__float_as_uint(kA) & 0x3BFF3BFFu) | 0x38003800u;
        uint32_t hb = (__float_as_uint(kB) & 0x3BFF3BFFu) | 0x34003400u;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "fma.rn.f16x2 %0,%0,%8,%9;\n\tfma.rn.f16x2 %1,%1,%8,%9;\n\t"
                "fma.rn.f16x2 %2,%2,%8,%9;\n\tfma.rn.f16x2 %3,%3,%8,%9;\n\t"
                "fma.rn.f16x2 %4,%4,%8,%9;\n\tfma.rn.f16x2 %5,%5,%8,%9;\n\t"
                "fma.rn.f16x2 %6,%6,%8,%9;\n\tfma.rn.f16x2 %7,%7,%8,%9;\n\t"
                : "+r"(h0),"+r"(h1),"+r"(h2),"+r"(h3),"+r"(h4),"+r"(h5),"+r"(h6),"+r"(h7)
                : "r"(ha), "r"(hb));
        }
        sink = h0 ^ h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7;
    } else if (mode == 2) {
        int32_t i0 = (int32_t)__float_as_uint(s0), i1 = (int32_t)__float_as_uint(s1);
        int32_t i2 = (int32_t)__float_as_uint(s2), i3 = (int32_t)__float_as_uint(s3);
        int32_t i4 = (int32_t)__float_as_uint(s4), i5 = (int32_t)__float_as_uint(s5);
        int32_t i6 = (int32_t)__float_as_uint(s6), i7 = (int32_t)__float_as_uint(s7);
        int32_t ia = (int32_t)__float_as_uint(kA) | 1, ib = (int32_t)__float_as_uint(kB) | 3;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "mad.lo.s32 %0,%0,%8,%9;\n\tmad.lo.s32 %1,%1,%8,%9;\n\t"
                "mad.lo.s32 %2,%2,%8,%9;\n\tmad.lo.s32 %3,%3,%8,%9;\n\t"
                "mad.lo.s32 %4,%4,%8,%9;\n\tmad.lo.s32 %5,%5,%8,%9;\n\t"
                "mad.lo.s32 %6,%6,%8,%9;\n\tmad.lo.s32 %7,%7,%8,%9;\n\t"
                : "+r"(i0),"+r"(i1),"+r"(i2),"+r"(i3),"+r"(i4),"+r"(i5),"+r"(i6),"+r"(i7)
                : "r"(ia), "r"(ib));
        }
        sink = (uint32_t)(i0^i1^i2^i3^i4^i5^i6^i7);
    } else if (mode == 3) {
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "ex2.approx.ftz.f32 %0,%0;\n\tex2.approx.ftz.f32 %1,%1;\n\t"
                "ex2.approx.ftz.f32 %2,%2;\n\tex2.approx.ftz.f32 %3,%3;\n\t"
                "ex2.approx.ftz.f32 %4,%4;\n\tex2.approx.ftz.f32 %5,%5;\n\t"
                "ex2.approx.ftz.f32 %6,%6;\n\tex2.approx.ftz.f32 %7,%7;\n\t"
                : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3),"+f"(s4),"+f"(s5),"+f"(s6),"+f"(s7));
        }
        sink = (uint64_t)(s0+s1+s2+s3+s4+s5+s6+s7);
    } else if (mode == 4) {
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "rcp.approx.ftz.f32 %0,%0;\n\trcp.approx.ftz.f32 %1,%1;\n\t"
                "rcp.approx.ftz.f32 %2,%2;\n\trcp.approx.ftz.f32 %3,%3;\n\t"
                "rcp.approx.ftz.f32 %4,%4;\n\trcp.approx.ftz.f32 %5,%5;\n\t"
                "rcp.approx.ftz.f32 %6,%6;\n\trcp.approx.ftz.f32 %7,%7;\n\t"
                : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3),"+f"(s4),"+f"(s5),"+f"(s6),"+f"(s7));
        }
        sink = (uint64_t)(s0+s1+s2+s3+s4+s5+s6+s7);
    } else {
        double d0=s0, d1=s1, d2=s2, d3=s3, d4=s4, d5=s5, d6=s6, d7=s7, da=kA, db=kB;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "fma.rn.f64 %0,%0,%8,%9;\n\tfma.rn.f64 %1,%1,%8,%9;\n\t"
                "fma.rn.f64 %2,%2,%8,%9;\n\tfma.rn.f64 %3,%3,%8,%9;\n\t"
                "fma.rn.f64 %4,%4,%8,%9;\n\tfma.rn.f64 %5,%5,%8,%9;\n\t"
                "fma.rn.f64 %6,%6,%8,%9;\n\tfma.rn.f64 %7,%7,%8,%9;\n\t"
                : "+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3),"+d"(d4),"+d"(d5),"+d"(d6),"+d"(d7)
                : "d"(da), "d"(db));
        }
        sink = (uint64_t)(d0+d1+d2+d3+d4+d5+d6+d7);
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = c1 - c0;
        out[1] = t1 - t0;
        out[2] = sink;
    }
}

// C6: Global Atomic Queue Contention (grid = sm_count, block = 32)
extern "C" __global__ void c_atomic(void* p0, void* p1, void* p2, int64_t total_tiles, int64_t unused) {
    if (threadIdx.x != 0) return;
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
    atomicMax((unsigned long long*)p0 + 2, (unsigned long long)(t1 - t0));
}

// ============================================================================
// ARCH-SPECIFIC SUITES
// ============================================================================

#if defined(ARCH_SM70)
// Volta sm_70: mma.sync.aligned.m8n8k4 (FP16->FP16 vs FP16->FP32 accum!)
// blockDim = 256 (8 warps -> 2 warps/subpartition), 4x unrolled
extern "C" __global__ void a_mma_bench(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    const uint32_t* inp = (const uint32_t*)p0;
    const int tid = threadIdx.x;
    uint32_t a0 = inp[tid], a1 = inp[tid + 256];
    uint32_t b0 = inp[tid + 512], b1 = inp[tid + 768];
    __syncthreads();
    uint64_t t0 = get_gtimer(), c0 = clock64();
    uint64_t sink = 0;
    if (mode == 0) { // FP16 -> FP16 accum (m8n8k4)
        uint32_t d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3},{%4,%5},{%6,%7},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3},{%4,%5},{%6,%7},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3},{%4,%5},{%6,%7},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3},{%4,%5},{%6,%7},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
        }
        sink = d0 ^ d1 ^ e0 ^ e1;
    } else { // FP16 -> FP32 accum (m8n8k4)
        float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
        float e0=0,e1=0,e2=0,e3=0,e4=0,e5=0,e6=0,e7=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3),"+f"(d4),"+f"(d5),"+f"(d6),"+f"(d7) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3),"+f"(e4),"+f"(e5),"+f"(e6),"+f"(e7) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3),"+f"(d4),"+f"(d5),"+f"(d6),"+f"(d7) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3),"+f"(e4),"+f"(e5),"+f"(e6),"+f"(e7) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+d7+e0+e7);
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p2;
        out[0] = c1 - c0; out[1] = t1 - t0; out[2] = sink;
    }
}
#endif

#if defined(ARCH_SM75)
// Turing sm_75: m16n8k8 (FP16->FP16 vs FP16->FP32), INT8 m8n8k16, INT4 m8n8k32, ldmatrix.x4
extern "C" __global__ void a_mma_bench(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    const uint32_t* inp = (const uint32_t*)p0;
    const int tid = threadIdx.x;
    uint32_t a0 = inp[tid], a1 = inp[tid + 256], b0 = inp[tid + 512];
    __syncthreads();
    uint64_t t0 = get_gtimer(), c0 = clock64();
    uint64_t sink = 0;
    if (mode == 0) { // FP16 -> FP16 accum (m16n8k8)
        uint32_t d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(b0));
        }
        sink = d0 ^ e0;
    } else if (mode == 1) { // FP16 -> FP32 accum (m16n8k8)
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(b0));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(b0));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 2) { // INT8 m8n8k16
        int d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(b0));
        }
        sink = d0 ^ e0;
    } else { // INT4 m8n8k32
        int d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(b0));
            asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(b0));
        }
        sink = d0 ^ e0;
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p2;
        out[0] = c1 - c0; out[1] = t1 - t0; out[2] = sink;
    }
}

extern "C" __global__ void a_ldmatrix(void* p0, void* p1, void* p2, int64_t reps, int64_t unused) {
    __shared__ __align__(128) uint4 s[1024];
    const int tid = threadIdx.x;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s[(tid & 31) * 2]));
    uint32_t r0=0,r1=0,r2=0,r3=0, acc=0;
    __syncthreads();
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int64_t i = 0; i < reps; ++i) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
        acc ^= r0 ^ r3;
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (tid == 0) { ((uint64_t*)p0)[0] = c1 - c0; ((uint64_t*)p0)[1] = acc; }
}
#endif

#if defined(ARCH_SM80) || defined(ARCH_SM86) || defined(ARCH_SM89) || defined(ARCH_SM120A)
// Ampere / Ada / Blackwell-WS Warp-Level MMA + LDGSTS + ldmatrix + Concurrent EX2+MMA
// blockDim = 256 (8 warps = 2 warps/subpartition -> 100% TC saturation!)
// modes:
//   0 = FP16->FP16 (m16n8k16)
//   1 = FP16->FP32 (m16n8k16)
//   2 = BF16->FP32 (m16n8k16)
//   3 = TF32->FP32 (m16n8k8)
//   4 = INT8->S32  (m16n8k32)
//   5 = INT4->S32  (m16n8k64) [sm_80/86 only] OR FP8_E4M3->FP16 (m16n8k32) [sm_89/120a]
//   6 = FP64 DMMA  (m8n8k4)   [sm_80 only]    OR FP8_E4M3->FP32 (m16n8k32) [sm_89/120a]
//   7 = FP6 E3M2->FP32 (m16n8k32)             [sm_120a only]
//   8 = NVFP4 block16 UE4M3 (m16n8k64)        [sm_120a only]
//   9 = MXFP4 block32 UE8M0 (m16n8k64)        [sm_120a only]
//  10 = MXFP8 block32 UE8M0 (m16n8k32)        [sm_120a only]
extern "C" __global__ void a_mma_bench(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    const uint32_t* inp = (const uint32_t*)p0;
    const int tid = threadIdx.x;
    uint32_t a0 = inp[tid], a1 = inp[tid+256], a2 = inp[tid+512], a3 = inp[tid+768];
    uint32_t b0 = inp[tid+1024], b1 = inp[tid+1280];
    __syncthreads();
    uint64_t t0 = get_gtimer(), c0 = clock64();
    uint64_t sink = 0;

    if (mode == 0) {
        uint32_t d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = d0 ^ e0;
    } else if (mode == 1) {
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 2) {
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 3) {
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 4) {
        int d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = d0 ^ e0;
    }
#if defined(ARCH_SM80) || defined(ARCH_SM86)
    else if (mode == 5) { // INT4 m16n8k64
        int d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = d0 ^ e0;
    }
#endif
#if defined(ARCH_SM80)
    else if (mode == 6) { // FP64 DMMA m8n8k4
        double da = (double)(a0 & 255) * 0.01, db = (double)(b0 & 255) * 0.01;
        double d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0),"+d"(d1) : "d"(da),"d"(db));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(e0),"+d"(e1) : "d"(da),"d"(db));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0),"+d"(d1) : "d"(da),"d"(db));
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(e0),"+d"(e1) : "d"(da),"d"(db));
        }
        sink = (uint64_t)(d0+e0);
    }
#endif
#if defined(ARCH_SM89) || defined(ARCH_SM120A)
    else if (mode == 5) { // FP8 E4M3 -> FP16 accum (m16n8k32)
        uint32_t d0=0,d1=0, e0=0,e1=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = d0 ^ e0;
    } else if (mode == 6) { // FP8 E4M3 -> FP32 accum (m16n8k32)
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+e0);
    }
#endif
#if defined(ARCH_SM120A)
    else if (mode == 7) { // SM120 FP6 E3M2 -> FP32 (m16n8k32)
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e3m2.e3m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e3m2.e3m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e3m2.e3m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e3m2.e3m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 8) { // SM120 NVFP4 block16 UE4M3 (m16n8k64)!
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        uint32_t sfa = 0x38383838u, sfb = 0x38383838u;
        uint16_t bid = 0, tid_sf = 0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 9) { // SM120 MXFP4 block32 UE8M0 (m16n8k64)!
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
        uint16_t bid = 0, tid_sf = 0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
        }
        sink = (uint64_t)(d0+e0);
    } else if (mode == 10) { // SM120 MXFP8 block32 UE8M0 (m16n8k32)!
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
        uint16_t bid = 0, tid_sf = 0;
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid_sf),"r"(sfb),"h"(bid),"h"(tid_sf));
        }
        sink = (uint64_t)(d0+e0);
    }
#endif
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p2;
        out[0] = c1 - c0; out[1] = t1 - t0; out[2] = sink;
    }
}

extern "C" __global__ void a_cpasync_ldm(void* p0, void* p1, void* p2, int64_t mode, int64_t reps) {
    __shared__ __align__(128) char s[16384];
    const int tid = threadIdx.x;
    uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    if (mode == 0) { // cp.async.cg 16B latency/BW (128t x 16B = 2KB/rep)
        const char* g = (const char*)p0 + (size_t)blockIdx.x * 16384ULL + tid * 16;
        uint32_t dst = s_base + tid * 16;
        __syncthreads();
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + ((int)(r & 3) * 2048)), "l"(g + ((r & 3) * 2048)));
            asm volatile("cp.async.commit_group;");
        }
        asm volatile("cp.async.wait_all;");
        __syncthreads();
        uint64_t c1 = clock64();
        if (blockIdx.x == 0 && tid == 0) ((uint64_t*)p1)[0] = c1 - c0;
    } else if (mode == 1) { // ldmatrix.x4 BW
        uint32_t addr = s_base + (tid & 31) * 32;
        uint32_t r0=0,r1=0,r2=0,r3=0, acc=0;
        __syncthreads();
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
            acc ^= r0 ^ r3;
        }
        __syncthreads();
        uint64_t c1 = clock64();
        if (tid == 0) { ((uint64_t*)p1)[0] = c1 - c0; ((uint64_t*)p1)[1] = acc; }
    }
#if defined(ARCH_SM120A)
    else if (mode == 2) { // stmatrix.x4.trans BW (sm_90+/sm_120a)
        uint32_t addr = s_base + (tid & 31) * 32;
        uint32_t r0=tid, r1=tid+1, r2=tid+2, r3=tid+3;
        __syncthreads();
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
        __syncthreads();
        uint64_t c1 = clock64();
        if (tid == 0) ((uint64_t*)p1)[0] = c1 - c0;
    }
#endif
}

// Concurrent MUFU.EX2 (WG0: 128t) + FP16 MMA (WG1: 128t) overlap test
extern "C" __global__ void a_ex2_mma_overlap(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
    const float* seed = (const float*)p1;
    const int tid = threadIdx.x, wid = tid >> 5;
    uint64_t c_alu = 0, c_tc = 0;
    uint64_t sink = 0;
    __syncthreads();
    if (wid < 4) {
        float x0=seed[tid], x1=seed[tid+128], x2=seed[tid+256], x3=seed[tid+384];
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("ex2.approx.ftz.f32 %0,%0;\n\tex2.approx.ftz.f32 %1,%1;\n\tex2.approx.ftz.f32 %2,%2;\n\tex2.approx.ftz.f32 %3,%3;" : "+f"(x0),"+f"(x1),"+f"(x2),"+f"(x3));
        }
        asm volatile("bar.sync 1, 128;");
        c_alu = clock64() - c0;
        sink = (uint64_t)(x0+x1+x2+x3);
    } else {
        uint32_t a0=0x3C003C00u, a1=a0, a2=a0, a3=a0, b0=a0, b1=a0;
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        asm volatile("bar.sync 2, 128;");
        c_tc = clock64() - c0;
        sink = (uint64_t)(d0+e0);
    }
    if (tid == 0) { ((uint64_t*)p0)[0] = c_alu; ((uint64_t*)p0)[2] = sink; }
    if (tid == 128) { ((uint64_t*)p0)[1] = c_tc; ((uint64_t*)p0)[3] = sink; }
}
#endif

// ============================================================================
// HOPPER sm_90a SUITE (H100 & H200: WGMMA + TMA + Cluster DSM + setmaxnreg + PDL)
// ============================================================================
#if defined(ARCH_SM90A)
__device__ __forceinline__ constexpr uint64_t gm_enc(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }
__device__ __forceinline__ void mb_init(int a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mb_wait(int a, int p) { uint32_t t=0x989680; asm volatile("{\n\t.reg .pred P1;\n\tLW:\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t@P1 bra.uni LD;\n\tbra.uni LW;\n\tLD:\n\t}" :: "r"(a), "r"(p), "r"(t)); }

// S90-1: WGMMA (2 Warpgroups = 256t/SM -> 100% Hopper TC Saturation!)
// mode: 0=FP16->FP32 SS, 1=FP16->FP16 SS, 2=FP16->FP32 RS, 3=BF16->FP32 SS, 4=FP8->FP32 SS, 5=FP8->FP16 SS
extern "C" __global__ void s90_wgmma(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int tid = threadIdx.x;
    const uint4* srcA = (const uint4*)p0;
    const uint4* srcB = (const uint4*)p1;
    uint4* dstA = (uint4*)smem_ptr;
    uint4* dstB = (uint4*)(smem_ptr + 16384);
    for (int i = tid; i < 1024; i += blockDim.x) { dstA[i] = srcA[i]; dstB[i] = srcB[i]; }
    __syncthreads();

    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr + 16384));
    // Hopper GMMA SmemDescriptor (SWIZZLE_128B = 1ULL<<62, LBO=16B, SBO=1024B)
    uint64_t desc_a = gm_enc(sa) | (gm_enc(16)<<16) | (gm_enc(1024)<<32) | (1ULL<<62);
    uint64_t desc_b = gm_enc(sb) | (gm_enc(16)<<16) | (gm_enc(1024)<<32) | (1ULL<<62);

    uint64_t t0 = get_gtimer(), c0 = clock64();
    uint64_t sink = 0;

    if (mode == 0 || mode == 3) {
        float d[32] = {0};
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            if (mode == 0) {
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                    : "l"(desc_a), "l"(desc_b));
            } else {
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                    : "l"(desc_a), "l"(desc_b));
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        sink = (uint64_t)(d[0] + d[31]);
    } else if (mode == 1) { // FP16 -> FP16 accum SS
        uint32_t d[16] = {0};
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;"
                : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
                  "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
                : "l"(desc_a), "l"(desc_b));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        sink = d[0] ^ d[15];
    } else if (mode == 2) { // FP16 -> FP32 accum RS (A in registers!)
        float d[32] = {0};
        uint32_t a0 = ((const uint32_t*)p0)[tid], a1 = ((const uint32_t*)p0)[tid+256];
        uint32_t a2 = ((const uint32_t*)p0)[tid+512], a3 = ((const uint32_t*)p0)[tid+768];
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                  "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                  "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(desc_b));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        sink = (uint64_t)(d[0] + d[31]);
    } else if (mode == 4) { // FP8 E4M3 -> FP32 accum SS (m64n64k32)
        float d[32] = {0};
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                  "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                  "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                : "l"(desc_a), "l"(desc_b));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        sink = (uint64_t)(d[0] + d[31]);
    } else { // FP8 E4M3 -> FP16 accum SS (m64n64k32)
        uint32_t d[16] = {0};
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1;"
                : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
                  "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
                : "l"(desc_a), "l"(desc_b));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        sink = d[0] ^ d[15];
    }
    __syncthreads();
    uint64_t c1 = clock64(), t1 = get_gtimer();
    if (blockIdx.x == 0 && tid == 0) {
        uint64_t* out = (uint64_t*)p2;
        out[0] = c1 - c0; out[1] = t1 - t0; out[2] = sink;
    }
}

// S90-2: Cluster DSM Latency & BW + barrier.cluster latency (cluster = 2x1, blockDim = 128)
extern "C" __global__ void s90_dsm(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
    extern __shared__ __align__(128) uint32_t s[];
    const int tid = threadIdx.x;
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = tid; i < 4096; i += blockDim.x) s[i] = (i + 32) & 4095;
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    uint64_t cb0 = clock64();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    uint64_t c_bar = clock64() - cb0;
    uint32_t peer_base;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_base) : "r"((uint32_t)__cvta_generic_to_shared(s)), "r"(rank ^ 1));
    uint64_t c_dsm_lat = 0;
    if (tid == 0 && rank == 0) {
        uint32_t idx = 0;
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(idx) : "r"(peer_base + idx * 4));
        c_dsm_lat = clock64() - c0;
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    uint64_t c0 = clock64();
    uint32_t acc = 0;
    #pragma unroll 1
    for (int i = 0; i < 256; ++i) {
        uint4 v;
        uint32_t a = peer_base + ((tid * 16 + i * 2048) & 16368);
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(a));
        acc ^= v.x ^ v.w;
    }
    __syncthreads();
    uint64_t c_dsm_bw = clock64() - c0;
    if (tid == 0 && rank == 0) {
        uint64_t* out = (uint64_t*)p0;
        out[0] = c_dsm_lat; out[1] = c_dsm_bw; out[2] = c_bar; out[3] = acc;
    }
}

// S90-3: ldmatrix + stmatrix + 1-shot safe setmaxnreg.dec/inc latency
extern "C" __global__ void __launch_bounds__(256, 1) s90_misc(void* p0, void* p1, void* p2, int64_t mode, int64_t reps) {
    __shared__ __align__(128) char s[16384];
    const int tid = threadIdx.x;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(s)) + (tid & 31) * 32;
    uint32_t r0=tid, r1=tid+1, r2=tid+2, r3=tid+3, acc=0;
    __syncthreads();
    uint64_t c0 = clock64();
    if (mode == 0) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
            acc ^= r0 ^ r3;
        }
        __syncthreads();
        uint64_t c1 = clock64();
        if (tid == 0) { ((uint64_t*)p0)[0] = c1 - c0; ((uint64_t*)p0)[1] = acc; }
    } else if (mode == 1) {
        #pragma unroll 1
        for (int64_t i = 0; i < reps; ++i) {
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(r0),"r"(r1),"r"(r2),"r"(r3));
        }
        __syncthreads();
        uint64_t c1 = clock64();
        if (tid == 0) { ((uint64_t*)p0)[0] = c1 - c0; ((uint64_t*)p0)[1] = acc; }
    } else {
        // Measure single 1-shot setmaxnreg.dec (WG0) -> setmaxnreg.inc (WG1, <= initial pool)
        if (tid < 128) {
            uint64_t d0 = clock64();
            asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
            uint64_t d1 = clock64();
            if (tid == 0) ((uint64_t*)p0)[0] = d1 - d0;
        }
        __syncthreads();
        if (tid >= 128) {
            uint64_t u0 = clock64();
            asm volatile("setmaxnreg.inc.sync.aligned.u32 32;");
            uint64_t u1 = clock64();
            if (tid == 128) ((uint64_t*)p0)[1] = u1 - u0;
        }
    }
}

// S90-4: Concurrent MUFU.EX2 (WG0) + WGMMA FP16 (WG1) Overlap (FlashAttention-3!)
extern "C" __global__ void s90_ex2_wgmma(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int tid = threadIdx.x, wg = tid >> 7;
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr + 16384));
    uint64_t desc_a = gm_enc(sa) | (gm_enc(16)<<16) | (gm_enc(1024)<<32) | (1ULL<<62);
    uint64_t desc_b = gm_enc(sb) | (gm_enc(16)<<16) | (gm_enc(1024)<<32) | (1ULL<<62);
    __syncthreads();
    uint64_t c_alu = 0, c_tc = 0, sink = 0;
    if (wg == 0) {
        const float* seed = (const float*)p1;
        float x0=seed[tid], x1=seed[tid+128], x2=seed[tid+256], x3=seed[tid+384];
        uint64_t c0 = clock64();
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile("ex2.approx.ftz.f32 %0,%0;\n\tex2.approx.ftz.f32 %1,%1;\n\tex2.approx.ftz.f32 %2,%2;\n\tex2.approx.ftz.f32 %3,%3;" : "+f"(x0),"+f"(x1),"+f"(x2),"+f"(x3));
        }
        asm volatile("bar.sync 1, 128;");
        c_alu = clock64() - c0;
        sink = (uint64_t)(x0+x1+x2+x3);
    } else {
        float d[32] = {0};
        uint64_t c0 = clock64();
        asm volatile("wgmma.fence.sync.aligned;");
        #pragma unroll 1
        for (int64_t i = 0; i < iters; ++i) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                  "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                  "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                : "l"(desc_a), "l"(desc_b));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;");
        c_tc = clock64() - c0;
        sink = (uint64_t)(d[0] + d[31]);
    }
    if (tid == 0) { ((uint64_t*)p0)[0] = c_alu; ((uint64_t*)p0)[2] = sink; }
    if (tid == 128) { ((uint64_t*)p0)[1] = c_tc; ((uint64_t*)p0)[3] = sink; }
}
#endif

// ============================================================================
// SHARED TMA + PDL + TENSORMAP.REPLACE (sm_90a, sm_103a, sm_120a)
// ============================================================================
#if defined(ARCH_SM90A) || defined(ARCH_SM103A) || defined(ARCH_SM120A)
__device__ __forceinline__ void mb_init_c(int a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mb_wait_c(int a, int p) { uint32_t t=0x989680; asm volatile("{\n\t.reg .pred P1;\n\tLW:\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t@P1 bra.uni LD;\n\tbra.uni LW;\n\tLD:\n\t}" :: "r"(a), "r"(p), "r"(t)); }

// TMA Bulk G2S Cold k0 Latency vs Queue Depth (8192B/stage -> 56KB fits 100KB sm_120a!)
extern "C" __global__ void tma_k0_depth(void* p0, void* p1, void* p2, int64_t qdepth, int64_t bytes_per_stage) {
    extern __shared__ __align__(1024) char smem_ptr[];
    if (threadIdx.x != 0) return;
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar_base = smem + 7 * 8192;
    for (int s = 0; s < qdepth; ++s) mb_init_c(mbar_base + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");

    const char* g = (const char*)p0 + (size_t)blockIdx.x * 65536ULL;
    uint64_t t0 = get_gtimer(), c0 = clock64();
    for (int s = 0; s < qdepth; ++s) {
        int m = mbar_base + s * 8;
        int dst = smem + s * 8192;
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(m), "r"((int)bytes_per_stage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(dst), "l"(g + s * 8192), "r"((int)bytes_per_stage), "r"(m) : "memory");
    }
    uint64_t c_iss = clock64() - c0;
    mb_wait_c(mbar_base, 0);
    uint64_t c_s0 = clock64() - c0, t_s0 = get_gtimer() - t0;
    for (int s = 1; s < qdepth; ++s) mb_wait_c(mbar_base + s * 8, 0);
    uint64_t c_all = clock64() - c0, t_all = get_gtimer() - t0;
    uint64_t* out = (uint64_t*)p1 + (uint64_t)blockIdx.x * 6ULL;
    out[0] = c_iss; out[1] = c_s0; out[2] = t_s0; out[3] = c_all; out[4] = t_all; out[5] = get_smid();
}

// Warp-collective tensormap.replace + cp_fenceproxy
extern "C" __global__ void tma_replace_dev(void* p0, void* p1, void* p2, int64_t iters, int64_t unused) {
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

extern "C" __global__ void pdl_k1(void* p0, void* p1, void* p2, int64_t use_pdl, int64_t spin_cyc) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t c0 = clock64();
        while (clock64() - c0 < (uint64_t)spin_cyc) {}
        ((uint64_t*)p0)[0] = get_gtimer();
        if (use_pdl) asm volatile("griddepcontrol.launch_dependents;");
        uint64_t c1 = clock64();
        while (clock64() - c1 < 2000ULL) {}
        ((uint64_t*)p0)[1] = get_gtimer();
    }
}

extern "C" __global__ void pdl_k2(void* p0, void* p1, void* p2, int64_t use_pdl, int64_t unused) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t t_entry = get_gtimer();
        if (use_pdl) asm volatile("griddepcontrol.wait;");
        uint64_t t_after = get_gtimer();
        ((uint64_t*)p0)[2] = t_entry;
        ((uint64_t*)p0)[3] = t_after;
    }
}

extern "C" __global__ void tma_reduce_bw(void* p0, void* p1, void* p2, int64_t is_reduce, int64_t reps) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    if (threadIdx.x == 0) {
        int col = (blockIdx.x & 31) * 64;
        int row = (blockIdx.x >> 5) * 64;
        #pragma unroll 1
        for (int64_t r = 0; r < reps; ++r) {
            if (is_reduce) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];" :: "l"(p0), "r"(col), "r"(row), "r"(smem) : "memory");
            else           asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];" :: "l"(p0), "r"(col), "r"(row), "r"(smem) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}
#endif

// ============================================================================
// BLACKWELL ULTRA sm_103a SUITE (B300: tcgen05 + ULTRA K=96 FP4 + CLC 1CTA/SM!)
// ============================================================================
#if defined(ARCH_SM103A)
__device__ __forceinline__ uint32_t elect_sync_u() { uint32_t p=0; asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}" : "+r"(p) : "r"(0xFFFFFFFFu)); return p; }
__device__ __forceinline__ constexpr uint64_t de103(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

// mode: 0=FP16, 1=FP8, 2=NVFP4_K64, 3=MXFP4_K64, 4=MXFP8, 5=NVFP4_ULTRA_K96, 6=MXFP4_ULTRA_K96, 7=FP16_TS
extern "C" __global__ void s103_tcgen05(void* p0, void* p1, void* p2, int64_t mode, int64_t iters) {
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));
    const int mbar = smem + 65536, tmem_a = mbar + 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    int rank; asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));

    const uint4* srcA = (const uint4*)p0; const uint4* srcB = (const uint4*)p1;
    uint4* dstA = (uint4*)smem_ptr; uint4* dstB = (uint4*)(smem_ptr + 32768);
    for (int i = tid; i < 2048; i += blockDim.x) { dstA[i] = srcA[i]; dstB[i] = srcB[i]; }
    if (tid == 0) { mb_init_c(mbar, 1); asm volatile("fence.mbarrier_init.release.cluster;"); }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");

    if (wid == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tmem_a));
        __syncwarp();
        const uint32_t tb = *reinterpret_cast<const uint32_t*>(smem_ptr + 65536 + 16);
        constexpr uint64_t Ab  = (de103(16)<<16)|(de103(8*128)<<32)|(1ULL<<46)|(2ULL<<61);
        constexpr uint64_t Sfb = (de103(16)<<16)|(de103(8*16)<<32)|(1ULL<<46);
        const uint64_t ad0 = Ab | de103(smem), bd0 = Ab | de103(smem + 32768), sfd = Sfb | de103(smem);
        if (rank == 0 && elect_sync_u()) {
            const uint32_t td = tb, sfa = tb + 256, sfb = tb + 320;
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(sfa), "l"(sfd));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(sfb), "l"(sfd));
            uint64_t ts = get_gtimer(), cs = clock64();
            if (mode == 0) {
                constexpr uint32_t id = (1U<<4)|(32U<<17)|(16U<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                }
            } else if (mode == 1) {
                constexpr uint32_t id = (1U<<4)|(32U<<17)|(16U<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f8f6f4 [%0],%1,%2,%3,p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(o));
                }
            } else if (mode == 2 || mode == 5) {
                // mode 2: NVFP4 K=64 (k_size=0), mode 5: SM103 ULTRA NVFP4 K=96 (k_size=1 << 31)
                const uint32_t id = (1U<<7)|(1U<<10)|(32U<<17)|(0U<<23)|(16U<<24) | ((mode == 5) ? (1U<<31) : 0U);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                }
            } else if (mode == 3 || mode == 6) {
                const uint32_t id = (1U<<7)|(1U<<10)|(32U<<17)|(1U<<23)|(16U<<24) | ((mode == 6) ? (1U<<31) : 0U);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                }
            } else if (mode == 4) {
                constexpr uint32_t id = (32U<<17)|(1U<<23)|(16U<<24);
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\ttcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0],%1,%2,%3,[%4],[%5],p;\n\t}" :: "r"(td),"l"(ad0),"l"(bd0),"r"(id),"r"(sfa),"r"(sfb),"r"(o));
                }
            } else {
                constexpr uint32_t id = (1U<<4)|(32U<<17)|(16U<<24);
                const uint32_t at = tb + 256;
                #pragma unroll 1
                for (int64_t s = 0; s < iters; ++s) {
                    int e = (s > 0) ? 1 : 0, o = 1;
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],[%1],%2,%3,p;\n\t}" :: "r"(td),"r"(at),"l"(bd0),"r"(id),"r"(e));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],[%1],%2,%3,p;\n\t}" :: "r"(td),"r"(at),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],[%1],%2,%3,p;\n\t}" :: "r"(td),"r"(at),"l"(bd0),"r"(id),"r"(o));
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0],[%1],%2,%3,p;\n\t}" :: "r"(td),"r"(at),"l"(bd0),"r"(id),"r"(o));
                }
            }
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
            mb_wait_c(mbar, 0);
            uint64_t c_tot = clock64() - cs, t_tot = get_gtimer() - ts;
            if (blockIdx.x == 0) { ((uint64_t*)p2)[0] = c_tot; ((uint64_t*)p2)[1] = t_tot; }
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tb));
    } else {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;");
    }
}

// Forced 1-CTA/SM CLC benchmark (launch with dynamic smem=163840 so ONLY 1 CTA/SM fits!)
extern "C" __global__ void s103_clc_1cta(void* p0, void* p1, void* p2, int64_t unused0, int64_t unused1) {
    extern __shared__ __align__(128) char pad_smem[];
    if (threadIdx.x != 0) return;
    const int r_addr = static_cast<int>(__cvta_generic_to_shared(pad_smem));
    const int m_addr = r_addr + 16;
    mb_init_c(m_addr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
    int phase = 0, stolen = 0;
    uint64_t c0 = clock64(), t0 = get_gtimer();
    while (true) {
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], 16;" :: "r"(m_addr) : "memory");
        asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" :: "r"(r_addr), "r"(m_addr) : "memory");
        mb_wait_c(m_addr, phase);
        phase ^= 1;
        int ok = 0, cx = 0;
        asm volatile("{\n\t.reg .b128 r;\n\t.reg .pred p;\n\tld.shared.b128 r, [%2];\n\tclusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n\tselp.s32 %0, 1, 0, p;\n\t@p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, _, _, _}, r;\n\t}" : "=r"(ok), "=r"(cx) : "r"(r_addr));
        if (!ok) break;
        stolen += (cx >= 0) ? 1 : 0;
    }
    uint64_t c1 = clock64(), t1 = get_gtimer();
    atomicAdd((unsigned long long*)p0, (unsigned long long)(stolen + 1));
    atomicAdd((unsigned long long*)p0 + 1, (unsigned long long)(c1 - c0));
    atomicAdd((unsigned long long*)p0 + 2, (unsigned long long)stolen);
    atomicMax((unsigned long long*)p0 + 3, (unsigned long long)(t1 - t0));
}
#endif
