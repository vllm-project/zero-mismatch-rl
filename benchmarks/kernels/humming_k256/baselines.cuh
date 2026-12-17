__device__ __forceinline__ unsigned positive_shift(unsigned value, int shift) {
  unsigned out;
  asm("shr.u32 %0,%1,%2;" : "=r"(out) : "r"(value), "r"(shift));
  return out;
}

__device__ __forceinline__ uint32_t truncate_seed(uint32_t c) {
  unsigned v = c & 0xfffffc00u;
  return (v << 1) ? v : 0;
}

struct Packed {
  unsigned weights[64][256];
  unsigned activation[16][256];
};
__device__ __forceinline__ unsigned operand_code(unsigned byte) {
  unsigned mag = byte & 127, ex = mag >> 3;
  unsigned e = mag ? max(1u, ex) : 32u;
  unsigned m = (ex ? 8 : 0) + (mag & 7);
  return 1u + (m << 8) + ((byte & 128) << 17) + (e << 26);
}
__global__ void prepare(const Input* inputs, Packed* packed) {
  unsigned t = threadIdx.x, x = blockIdx.x, s = blockIdx.y;
  for (unsigned i = t; i < 80 * 32; i += blockDim.x) {
    unsigned row = i / 32, k = s * 32 + (i % 32);
    if (row < 64)
      packed[x].weights[row][k] = operand_code(inputs[x].weights[row][k]);
    else
      packed[x].activation[row - 64][k] =
          operand_code(inputs[x].activation[row - 64][k]);
  }
}

enum Algorithm { SumInteger, SignedTail, IntegerTail };

template <Algorithm Alg, bool Reset>
__device__ __forceinline__ unsigned combine(unsigned product, int max_exp,
                                            unsigned c, float dot) {
  if (max_exp < 2) return Reset ? 0 : truncate_seed(c);
  int e = Reset ? max_exp : max(max_exp, int((c >> 23) & 255) - 113);
  int gap = e - (int(product) >> 26);
  unsigned mant = (product >> 16) & 255;
  unsigned part = positive_shift(
      mant << ((Alg == SignedTail || Alg == IntegerTail) ? 15 : 7), gap);
  if constexpr (Alg == SignedTail || Alg == IntegerTail) part &= 255;
  int sum = __reduce_add_sync(0xffffffffu,
                              product & (1u << 24) ? -int(part) : int(part));
  float inv = __uint_as_float(unsigned(154 - e) << 23);
  if constexpr (Alg == SignedTail)
    sum = __float2int_rn(fmaf(-float(sum), 1.f / 256, dot * inv));
  if constexpr (Alg == IntegerTail) {
    float scale256 = __uint_as_float(unsigned(162 - e) << 23);
    int native256 = __float2int_rn(dot * scale256);
    sum = (native256 - sum + 128) >> 8;
  }
  if constexpr (!Reset) sum += __float2int_rz(__uint_as_float(c) * inv);
  float unit = __uint_as_float(unsigned(100 + e) << 23);
  return __float_as_uint(float(sum) * unit) & 0xfffffc00u;
}

// A 32-bit multiply gives an exponent sum, sign parity, and unsigned mantissa
// product.
template <bool Raw, Algorithm Alg, int Nr, int Nt>
__global__ void packed_output(const Input* inputs, const Packed* packed,
                              const Bits* isolated, Bits* out) {
  constexpr int warps = 8;
  unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32, x = blockIdx.x,
           group = blockIdx.z;
  unsigned coord = blockIdx.y * warps + w;
  unsigned row0 = coord / (16 / Nt) * Nr, token0 = coord % (16 / Nt) * Nt;
  unsigned carry[Nr][Nt] = {};
#pragma unroll
  for (int h = 0; h < 4; h++) {
    unsigned s = 4 * group + h, k = s * 32 + lane;
    unsigned av[Nt];
#pragma unroll
    for (int n = 0; n < Nt; n++) av[n] = packed[x].activation[token0 + n][k];
#pragma unroll
    for (int r = 0; r < Nr; r++) {
      unsigned row = row0 + r, weight = packed[x].weights[row][k];
#pragma unroll
      for (int j = 0; j < Nt; j++) {
        unsigned n = token0 + j, p = weight * av[j];
        int pe = __reduce_max_sync(0xffffffff, int(p)) >> 26;
        float dot = 0;
        if constexpr (Alg != SumInteger)
          dot = __uint_as_float(isolated[x * 8 + s][row][n]);
        unsigned ch = h ? combine<Alg, false>(p, pe, carry[r][j], dot)
                        : combine<Alg, true>(p, pe, 0, dot);
        carry[r][j] = ch;
        if constexpr (Raw) {
          auto z = combine<Alg, true>(p, pe, 0, dot);
          auto d = combine<Alg, false>(p, pe, inputs[x].seed, dot);
          if (!lane) {
            out[x * 24 + s][row][n] = ch;
            out[x * 24 + 8 + s][row][n] = z;
            out[x * 24 + 16 + s][row][n] = d;
          }
        } else if (h == 3 && !lane)
          out[x * 2 + group][row][n] = ch;
      }
    }
  }
}
template <bool Raw, Algorithm Alg, int R, int T, int Tokens, int Threads>
__global__ void direct_shared(const Input* inputs, Bits* outputs) {
  constexpr int N = 4 * T, warps = Threads / 32;
  unsigned t = threadIdx.x, warp = t / 32, lane = t % 32, x = blockIdx.x;
  unsigned rowbase = (blockIdx.y / (16 / T)) * R,
           tokenbase = (blockIdx.y % (16 / T)) * T;
  unsigned group = blockIdx.z;
  const Input& in = inputs[x];
  __shared__ unsigned wcode[4][R][32], acode[4][T][32];
  // Reuse the same logical operands across all output pairs of this CTA.
  for (unsigned i = t; i < (R + T) * 128; i += Threads) {
    unsigned row = i / 128, k = i % 128, s = k / 32;
    if (row < R)
      wcode[s][row][k % 32] =
          operand_code(in.weights[rowbase + row][group * 128 + k]);
    else
      acode[s][row - R][k % 32] =
          operand_code(in.activation[tokenbase + row - R][group * 128 + k]);
  }
  __syncthreads();
#pragma unroll 1
  for (unsigned coord = warp; coord < R * T / Tokens; coord += warps) {
    unsigned row = coord / (T / Tokens), n0 = (coord % (T / Tokens)) * Tokens;
    unsigned carry[Tokens] = {};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      unsigned w = wcode[s][row][lane];
#pragma unroll
      for (int j = 0; j < Tokens; j++) {
        unsigned n = n0 + j, p = w * acode[s][n][lane];
        int pe = __reduce_max_sync(0xffffffff, int(p)) >> 26;
        float dot = 0;
        unsigned ch = s ? combine<Alg, false>(p, pe, carry[j], dot)
                        : combine<Alg, true>(p, pe, 0, dot);
        carry[j] = ch;
        if constexpr (Raw) {
          auto z = combine<Alg, true>(p, pe, 0, dot),
               d = combine<Alg, false>(p, pe, in.seed, dot);
          if (!lane) {
            unsigned slab = group * 4 + s;
            outputs[x * 24 + slab][rowbase + row][tokenbase + n] = ch;
            outputs[x * 24 + 8 + slab][rowbase + row][tokenbase + n] = z;
            outputs[x * 24 + 16 + slab][rowbase + row][tokenbase + n] = d;
          }
        } else if (s == 3 && !lane)
          outputs[2 * x + group][rowbase + row][tokenbase + n] = ch;
      }
    }
  }
}
// Pack four independent K32 dots into diagonal blocks of one FP8 MMA.
template <int R, int T, int Threads>
__global__ void produce(const Input* inputs, Packed* packed, Bits* outputs) {
  constexpr int N = 4 * T, warps = Threads / 32;
  unsigned t = threadIdx.x, warp = t / 32, lane = t % 32, x = blockIdx.x;
  unsigned rowbase = (blockIdx.y / (16 / T)) * R,
           tokenbase = (blockIdx.y % (16 / T)) * T;
  unsigned group = blockIdx.z;
  const Input& in = inputs[x];
  __shared__ __align__(128) uint8_t weights[128 * 32], acts[N * 32];

  __shared__ unsigned base;
  __shared__ uint64_t barrier;
  for (unsigned i = t; i < (128 + N) * 2; i += Threads) {
    unsigned r = i / 2, h = i % 2;
    bool w = r < 128;
    unsigned row = w ? r : r - 128;
    unsigned s = w ? row / 32 : row / T;
    unsigned k = (4 * group + s) * 32 + h * 16;
    const uint8_t* src =
        w ? in.weights[rowbase + row % R] : in.activation[tokenbase + row % T];
    unsigned off = (row / 8) * 256 + h * 128 + (row % 8) * 16;
    *reinterpret_cast<uint4*>((w ? weights : acts) + off) =
        *reinterpret_cast<const uint4*>(src + k);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  unsigned mb = sm_address(&barrier);
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(mb));
  if (!warp) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::
            "r"(sm_address(&base)),
        "n"(N)
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  unsigned tb = base;
  if (!t) {
    constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
    constexpr unsigned id = (1u << 4) | ((N / 8u) << 17) | (8u << 24);
    uint64_t dw = fmt | ((sm_address(weights) >> 4) & 0x3fff),
             da = fmt | ((sm_address(acts) >> 4) & 0x3fff);
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,0,0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p; "
        "}" ::"r"(tb),
        "l"(dw), "l"(da), "r"(id), "r"(0)
        : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" ::"r"(mb)
        : "memory");
  }
  // Reuse the same logical operands across all output pairs of this CTA.
  for (unsigned i = t; i < (R + T) * 128; i += Threads) {
    unsigned row = i / 128, k = i % 128, s = k / 32;
    if (row < R) {
      if (!tokenbase)
        packed[x].weights[rowbase + row][group * 128 + k] =
            operand_code(in.weights[rowbase + row][group * 128 + k]);
    } else if (!rowbase)
      packed[x].activation[tokenbase + row - R][group * 128 + k] =
          operand_code(in.activation[tokenbase + row - R][group * 128 + k]);
  }
  if (warp < 4) {
    asm volatile(
        "{ .reg .pred p; L_%=: mbarrier.try_wait.parity.shared::cta.b64 "
        "p,[%0],0;"
        " @!p bra L_%=; }" ::"r"(mb)
        : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned addr = tb + ((warp * 32) << 16) + warp * T;
    unsigned v[T];
    if constexpr (T == 16) {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
            "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
            "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
            "=r"(v[15])
          : "r"(addr)
          : "memory");
    } else {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
            "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
          : "r"(addr)
          : "memory");
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (lane < R) {
#pragma unroll
      for (unsigned j = 0; j < T; j += 4) {
        uint4 chunk = make_uint4(v[j], v[j + 1], v[j + 2], v[j + 3]);
        *reinterpret_cast<uint4*>(
            &outputs[x * 8 + group * 4 + warp][rowbase + lane][tokenbase + j]) =
            chunk;
      }
    }
  }
  __syncthreads();
  if (!warp)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(tb),
        "n"(N));
}
// Pack four independent K32 dots into diagonal blocks of one FP8 MMA.
template <bool Raw, Algorithm Alg, int R, int T, int Tokens, int Threads>
__global__ void diagonal(const Input* inputs, Bits* outputs) {
  constexpr int N = 4 * T, warps = Threads / 32;
  unsigned t = threadIdx.x, warp = t / 32, lane = t % 32, x = blockIdx.x;
  unsigned rowbase = (blockIdx.y / (16 / T)) * R,
           tokenbase = (blockIdx.y % (16 / T)) * T;
  unsigned group = blockIdx.z;
  const Input& in = inputs[x];
  __shared__ __align__(128) uint8_t weights[128 * 32], acts[N * 32];
  __shared__ unsigned wcode[4][R][32], acode[4][T][32];
  __shared__ unsigned dots[4][R][T];
  __shared__ unsigned base;
  __shared__ uint64_t barrier;
  for (unsigned i = t; i < (128 + N) * 2; i += Threads) {
    unsigned r = i / 2, h = i % 2;
    bool w = r < 128;
    unsigned row = w ? r : r - 128;
    unsigned s = w ? row / 32 : row / T;
    unsigned k = (4 * group + s) * 32 + h * 16;
    const uint8_t* src =
        w ? in.weights[rowbase + row % R] : in.activation[tokenbase + row % T];
    unsigned off = (row / 8) * 256 + h * 128 + (row % 8) * 16;
    *reinterpret_cast<uint4*>((w ? weights : acts) + off) =
        *reinterpret_cast<const uint4*>(src + k);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  unsigned mb = sm_address(&barrier);
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(mb));
  if (!warp) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::
            "r"(sm_address(&base)),
        "n"(N)
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  unsigned tb = base;
  if (!t) {
    constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
    constexpr unsigned id = (1u << 4) | ((N / 8u) << 17) | (8u << 24);
    uint64_t dw = fmt | ((sm_address(weights) >> 4) & 0x3fff),
             da = fmt | ((sm_address(acts) >> 4) & 0x3fff);
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,0,0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p; "
        "}" ::"r"(tb),
        "l"(dw), "l"(da), "r"(id), "r"(0)
        : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" ::"r"(mb)
        : "memory");
  }
  // Reuse the same logical operands across all output pairs of this CTA.
  for (unsigned i = t; i < (R + T) * 128; i += Threads) {
    unsigned row = i / 128, k = i % 128, s = k / 32;
    if (row < R)
      wcode[s][row][k % 32] =
          operand_code(in.weights[rowbase + row][group * 128 + k]);
    else
      acode[s][row - R][k % 32] =
          operand_code(in.activation[tokenbase + row - R][group * 128 + k]);
  }
  if (warp < 4) {
    asm volatile(
        "{ .reg .pred p; L_%=: mbarrier.try_wait.parity.shared::cta.b64 "
        "p,[%0],0;"
        " @!p bra L_%=; }" ::"r"(mb)
        : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned addr = tb + ((warp * 32) << 16) + warp * T;
    unsigned v[T];
    if constexpr (T == 16) {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
            "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
            "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
            "=r"(v[15])
          : "r"(addr)
          : "memory");
    } else {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
            "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
          : "r"(addr)
          : "memory");
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (lane < R) {
#pragma unroll
      for (unsigned j = 0; j < T; j++) dots[warp][lane][j] = v[j];
    }
  }
  __syncthreads();
  if (!warp)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(tb),
        "n"(N));
#pragma unroll 1
  for (unsigned coord = warp; coord < R * T / Tokens; coord += warps) {
    unsigned row = coord / (T / Tokens), n0 = (coord % (T / Tokens)) * Tokens;
    unsigned carry[Tokens] = {};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      unsigned w = wcode[s][row][lane];
#pragma unroll
      for (int j = 0; j < Tokens; j++) {
        unsigned n = n0 + j, p = w * acode[s][n][lane];
        int pe = __reduce_max_sync(0xffffffff, int(p)) >> 26;
        float dot = __uint_as_float(dots[s][row][n]);
        unsigned ch = s ? combine<Alg, false>(p, pe, carry[j], dot)
                        : combine<Alg, true>(p, pe, 0, dot);
        carry[j] = ch;
        if constexpr (Raw) {
          auto z = combine<Alg, true>(p, pe, 0, dot),
               d = combine<Alg, false>(p, pe, in.seed, dot);
          if (!lane) {
            unsigned slab = group * 4 + s;
            outputs[x * 24 + slab][rowbase + row][tokenbase + n] = ch;
            outputs[x * 24 + 8 + slab][rowbase + row][tokenbase + n] = z;
            outputs[x * 24 + 16 + slab][rowbase + row][tokenbase + n] = d;
          }
        } else if (s == 3 && !lane)
          outputs[2 * x + group][rowbase + row][tokenbase + n] = ch;
      }
    }
  }
}
