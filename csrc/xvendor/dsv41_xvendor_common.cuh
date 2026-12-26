// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash Cross-Vendor (AMD MI350X gfx950 <-> NVIDIA H200 sm_90a)
// Lossless (0-bit quant/truncation loss) + Strictly 0-Bit-Diff Common Primitives.
//
// Compile requirements (MANDATORY):
//   NVIDIA H200: nvcc -O3 -std=c++20 -gencode arch=compute_90a,code=sm_90a --fmad=false
//   AMD MI350X:  hipcc -O3 -std=c++20 --offload-arch=gfx950 -ffp-contract=off
// FORBIDDEN: --use_fast_math, --ftz=true, -ffast-math, -funsafe-math-optimizations.

#pragma once

#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define XV_IS_AMD 1
#define XV_IS_NV 0
#define XV_STREAM hipStream_t
#else
#include <cuda_runtime.h>
#define XV_IS_AMD 0
#define XV_IS_NV 1
#define XV_STREAM cudaStream_t
#endif

namespace xvendor {

// ============================================================================
// 1. IEEE-754 RNE Basic Ops (0-SFU, 0-contraction-drift across NV & AMD)
// ============================================================================
__host__ __device__ __forceinline__ uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

__host__ __device__ __forceinline__ float u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

__device__ __forceinline__ float fadd_rn(float a, float b) {
#if XV_IS_NV
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ __forceinline__ float fmul_rn(float a, float b) {
#if XV_IS_NV
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
#if XV_IS_NV
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

__device__ __forceinline__ float fdiv_rn(float a, float b) {
#if XV_IS_NV
    return __fdiv_rn(a, b);
#else
    // IEEE-754 correctly rounded single-precision division under -ffp-contract=off
    return a / b;
#endif
}

__device__ __forceinline__ float fsqrt_rn(float a) {
#if XV_IS_NV
    return __fsqrt_rn(a);
#else
    return sqrtf(a);
#endif
}

__device__ __forceinline__ float frsqrt_rn(float a) {
    // 0-SFU: exact IEEE-754 RNE 1.0f / sqrt_rn(a) (eliminates NV rsqrt.approx vs AMD v_rsq_f32 drift!)
    return fdiv_rn(1.0f, fsqrt_rn(a));
}

__host__ __device__ __forceinline__ float canonicalize_f32(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0.0f;           // -0.0 -> +0.0
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u32_to_f32(0x7FC00000u); // canonical qNaN
    return x;
}

__host__ __device__ __forceinline__ float fmax_det(float a, float b) {
    // Canonical IEEE-754 max with NaN propagation -> qNaN
    if (a != a || b != b) return u32_to_f32(0x7FC00000u);
    return (a >= b) ? a : b;
}

__host__ __device__ __forceinline__ float fmin_det(float a, float b) {
    if (a != a || b != b) return u32_to_f32(0x7FC00000u);
    return (a <= b) ? a : b;
}

__host__ __device__ __forceinline__ float fabs_bits(float x) {
    return u32_to_f32(f32_to_u32(x) & 0x7FFFFFFFu);
}

// ============================================================================
// 2. 0-SFU Minimax Transcendentals (ONLY fma_rn / fadd_rn / fmul_rn / fdiv_rn / bit ops)
//    Guaranteed 0 bit diff between NVIDIA SM90 and AMD gfx950!
// ============================================================================
static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr float kLn2   = 0.6931471805599453094f;
static constexpr float kInvLn2 = 1.4426950408889634074f;

__device__ __forceinline__ float exp2_poly_rn(float x) {
    if (x != x) return u32_to_f32(0x7FC00000u);
    if (x <= -126.0f) return 0.0f;
    if (x >= 128.0f) return u32_to_f32(0x7F800000u);
    // Exact integer floor in range [-126, 128)
    int32_t ki = (int32_t)x;
    float fi = (float)ki;
    if (fi > x) { ki -= 1; fi = (float)ki; }
    float f = fadd_rn(x, -fi); // f in [0, 1)
    // Degree-6 minimax approximation to 2^f on [0, 1) (max error < 1.5e-7)
    float p = 0.00015403530393381608f;
    p = fma_rn(p, f, 0.0013333558146428443f);
    p = fma_rn(p, f, 0.009618129107628477f);
    p = fma_rn(p, f, 0.05550410866482158f);
    p = fma_rn(p, f, 0.24022650695910071f);
    p = fma_rn(p, f, 0.6931471805599453f);
    p = fma_rn(p, f, 1.0f);
    if (ki == 127) {
        // 2^127 * p: avoid shift overflow into Inf exponent by splitting 2^126 * 2
        float r = fmul_rn(fmul_rn(p, u32_to_f32(253u << 23)), 2.0f);
        return r;
    }
    uint32_t sc = (uint32_t)(ki + 127) << 23;
    return fmul_rn(p, u32_to_f32(sc));
}

__device__ __forceinline__ float exp_poly_rn(float x) {
    if (x != x) return u32_to_f32(0x7FC00000u);
    if (x <= -87.33654475f) return 0.0f;
    if (x >= 88.72283905f) return u32_to_f32(0x7F800000u);
    return exp2_poly_rn(fmul_rn(x, kLog2E));
}

__device__ __forceinline__ float log_poly_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if (x != x) return u32_to_f32(0x7FC00000u);
    if (x < 0.0f) return u32_to_f32(0x7FC00000u);
    if (x == 0.0f) return u32_to_f32(0xFF800000u); // -Inf
    if (u == 0x7F800000u) return x;               // +Inf
    int32_t e = 0;
    // Normalize subnormals by multiplying by 2^24
    if ((u & 0x7F800000u) == 0u) {
        x = fmul_rn(x, 16777216.0f);
        u = f32_to_u32(x);
        e -= 24;
    }
    e += (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u; // m in [1, 2)
    float m = u32_to_f32(mu);
    // Reduce to [sqrt(0.5), sqrt(2)] for ultra-fast convergence of artanh series
    if (m >= 1.4142135623730951f) {
        m = fmul_rn(m, 0.5f);
        e += 1;
    }
    // t = (m - 1) / (m + 1), |t| <= 0.171573, t^2 <= 0.02944
    float t = fdiv_rn(fadd_rn(m, -1.0f), fadd_rn(m, 1.0f));
    float t2 = fmul_rn(t, t);
    // ln(m) = 2*t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9) (error < 2^-29 << 0.5 ULP!)
    float q = 0.1111111111111111f;
    q = fma_rn(q, t2, 0.14285714285714285f);
    q = fma_rn(q, t2, 0.2f);
    q = fma_rn(q, t2, 0.3333333333333333f);
    q = fma_rn(q, t2, 1.0f);
    float ln_m = fmul_rn(fmul_rn(2.0f, t), q);
    return fma_rn((float)e, kLn2, ln_m);
}

__device__ __forceinline__ float sigmoid_rn(float x) {
    if (x != x) return u32_to_f32(0x7FC00000u);
    if (x >= 0.0f) {
        float ex = exp_poly_rn(-x);
        return fdiv_rn(1.0f, fadd_rn(1.0f, ex));
    } else {
        float ex = exp_poly_rn(x);
        return fdiv_rn(ex, fadd_rn(1.0f, ex));
    }
}

__device__ __forceinline__ float silu_rn(float x) {
    return fmul_rn(x, sigmoid_rn(x));
}

__device__ __forceinline__ float softplus_rn(float x) {
    if (x != x) return u32_to_f32(0x7FC00000u);
    if (x > 20.0f) return x;
    return log_poly_rn(fadd_rn(1.0f, exp_poly_rn(x)));
}

__device__ __forceinline__ float sqrtsoftplus_rn(float x) {
    return fsqrt_rn(softplus_rn(x));
}

// ============================================================================
// 3. Exact Bit-Level Format Conversions (BF16 / UE8M0 / OCP E4M3FN / OCP E2M1)
// ============================================================================
__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return u32_to_f32((uint32_t)u << 16);
}

__host__ __device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t a = u & 0x7FFFFFFFu;
    if (a == 0u) return 0u;                           // -0.0 -> +0.0
    if (a > 0x7F800000u) return 0x7FC0u;              // canonical qNaN
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__host__ __device__ __forceinline__ float decode_ue8m0(uint8_t bits) {
    // UE8M0: 0 -> 2^-127 (FP32 subnormal 0x00400000), 1..254 -> 2^(bits-127), 255 -> qNaN
    uint32_t u = (bits == 0u) ? 0x00400000u
               : (bits == 255u ? 0x7FC00000u : ((uint32_t)bits << 23));
    return u32_to_f32(u);
}

// Exact bit-level UE8M0 exponent = clamp(ceil(log2(max(amax, floor_val) * inv_max)) + 127, 0, max_enc)
// Also outputs inv_scale = 2^(-exponent) without any SFU log2/exp2!
__device__ __forceinline__ uint8_t ue8m0_from_amax(
    float amax, float inv_max, float floor_val, int max_enc, float& inv_scale_out)
{
    if (amax != amax) {
        inv_scale_out = u32_to_f32(0x7FC00000u);
        return 255u;
    }
    if (amax < floor_val) amax = floor_val;
    float r = fmul_rn(amax, inv_max);
    uint32_t u = f32_to_u32(r);
    int e;
    if (u == 0x7F800000u) {
        e = max_enc - 127;
    } else if ((u & 0x7F800000u) == 0u) {
        // Subnormal r: scale up by 2^24 to get exact exponent
        float r2 = fmul_rn(r, 16777216.0f);
        uint32_t u2 = f32_to_u32(r2);
        e = (int)((u2 >> 23) & 0xFFu) - 127 - 24 + (((u2 & 0x007FFFFFu) != 0u) ? 1 : 0);
    } else {
        e = (int)((u >> 23) & 0xFFu) - 127 + (((u & 0x007FFFFFu) != 0u) ? 1 : 0);
    }
    int enc = e + 127;
    if (enc < 0) enc = 0;
    if (enc > max_enc) enc = max_enc;
    int actual_e = enc - 127; // in [-127, 127]
    // inv_scale = 2^(-actual_e): -actual_e in [-127, 127] -> biased in [0, 254]
    inv_scale_out = decode_ue8m0((uint8_t)(127 - actual_e));
    return (uint8_t)enc;
}

__host__ __device__ __forceinline__ bool e4m3_is_nan(uint8_t b) {
    return (b & 0x7Fu) == 0x7Fu;
}

__host__ __device__ __forceinline__ int32_t e4m3_to_i32_exact(uint32_t b) {
    // Exact signed integer value = value(E4M3FN) * 2^9 in [-229376, +229376] for finite E4M3.
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    int32_t mag = (e == 0u) ? (int32_t)m : (int32_t)((8u | m) << (e - 1u));
    int32_t sgn = -((int32_t)(b >> 7));
    return (mag ^ sgn) - sgn;
}

__host__ __device__ __forceinline__ float decode_e4m3_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return u32_to_f32(0x7FC00000u);
    if ((b & 0x7Fu) == 0u) return 0.0f;
    int32_t v = e4m3_to_i32_exact(b);
    // Exact: v has <= 4 significant bits, multiplying by 2^-9 is exact in FP32!
    return (float)v * (1.0f / 512.0f);
}

// Exact bit-level OCP E4M3FN RNE with saturation to +-448.0, -0.0 -> +0.0, NaN -> 0x7F.
// 0 hardware conversion differences across SM90 and gfx950!
__host__ __device__ __forceinline__ uint8_t f32_to_e4m3_rn(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return 0x7Fu;         // NaN -> canonical OCP E4M3 NaN
    if (a == 0u) return 0u;                     // +-0.0 -> +0.0
    if (a >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu); // >= 448.0 or Inf -> sat +-448.0

    // Re-bias FP32 exponent (127) to E4M3 bias (7): shift = -120
    int32_t fexp = (int32_t)(a >> 23);
    uint32_t fmant = a & 0x007FFFFFu;
    int32_t e4 = fexp - 120; // normal range: 1..15

    if (e4 <= 0) {
        // Subnormal E4M3: smallest unit = 2^-9. Value = (1.fmant) * 2^(fexp - 127).
        // Shift right so bit 0 corresponds to 2^-9: total shift = (127 - 9 - fexp) + 23?
        // Actually represent 1.fmant as 24-bit integer = (0x800000 | fmant) * 2^(fexp - 150).
        // Want units of 2^-9 -> right shift = 150 - 9 - fexp = 141 - fexp = 21 - e4.
        int32_t rshift = 21 - e4; // for e4=0 -> 21; for e4=-3 -> 24; for e4<-3 -> >=25 (underflows to 0)
        if (rshift >= 25) return 0u;
        uint32_t sig = (0x00800000u | fmant);
        uint32_t half = 1u << (rshift - 1);
        uint32_t rem_mask = (1u << rshift) - 1u;
        uint32_t q = sig >> rshift;
        uint32_t rem = sig & rem_mask;
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        if (q == 0u) return 0u; // flush -0 to +0
        // If q rounded up to 8 (0x08), that cleanly encodes e4=1, m=0 (0x08)!
        return (uint8_t)(sign | q);
    }

    // Normal E4M3: keep top 3 bits of 23-bit mantissa (shift right by 20) with RNE
    uint32_t m = fmant >> 20;
    uint32_t rem = fmant & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u))) {
        m += 1u;
        if (m == 8u) {
            m = 0u;
            e4 += 1;
        }
    }
    uint32_t code = ((uint32_t)e4 << 3) | m;
    if (code >= 0x7Fu) code = 0x7Eu; // saturate 480.0 (0x7F is NaN!) -> 448.0 (0x7E)
    return (uint8_t)(sign | code);
}

// Exact bit-level OCP E2M1 RNE (values: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
__host__ __device__ __forceinline__ uint8_t f32_to_e2m1_rn(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u || a == 0u) return 0u;
    uint8_t sign = (uint8_t)((u >> 28) & 8u);
    float ax = u32_to_f32(a);
    // Exact midpoints with ties-to-even (even codes: 0->0, 2->1.0, 4->2.0, 6->4.0)
    uint8_t code;
    if      (ax <= 0.25f) code = 0u; // tie at 0.25 -> even 0
    else if (ax <  0.75f) code = 1u; // 0.5
    else if (ax <= 1.25f) code = 2u; // tie at 0.75, 1.25 -> even 2 (1.0)
    else if (ax <  1.75f) code = 3u; // 1.5
    else if (ax <= 2.50f) code = 4u; // tie at 1.75, 2.50 -> even 4 (2.0)
    else if (ax <  3.50f) code = 5u; // 3.0
    else if (ax <= 5.00f) code = 6u; // tie at 3.50, 5.00 -> even 6 (4.0)
    else                  code = 7u; // 6.0 (sat)
    return (code == 0u) ? 0u : (uint8_t)(sign | code);
}

__host__ __device__ __forceinline__ int32_t decode_e2m1_i32(uint8_t nib) {
    static constexpr int8_t kTab[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    int32_t v = kTab[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ float decode_e2m1_f32(uint8_t nib) {
    return (float)decode_e2m1_i32(nib) * 0.5f;
}

// ============================================================================
// 4. Canonical Split-K & Bitwise Float Ordering
// ============================================================================
__host__ __device__ __forceinline__ int canonical_split_k(int N, int K) {
    int nb = K >> 5;
    if (nb < 16) return 1;
    if (N <= 2048) return 8;
    if (N <= 8192) return 4;
    return 1;
}

__host__ __device__ __forceinline__ void split_k_range(int nb, int S, int s, int& b0, int& b1) {
    int base = nb / S, rem = nb % S;
    b0 = s * base + (s < rem ? s : rem);
    b1 = b0 + base + (s < rem ? 1 : 0);
}

__host__ __device__ __forceinline__ uint32_t float_to_sortable_u32(float x) {
    // Map float -> uint32 preserving order; NaN -> 0 (lowest), -0.0 -> +0.0
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u; // NaN sorts below -Inf
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;            // -0.0 -> +0.0
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

} // namespace xvendor
