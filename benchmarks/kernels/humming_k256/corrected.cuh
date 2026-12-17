// Pack the biased exponent, sign and exact magnitude in units of 2^-9.
__device__ __forceinline__ unsigned fixed_code(unsigned b) {
  unsigned mag = b & 127, ex = mag >> 3, m = (ex ? 8 : 0) + (mag & 7);
  unsigned e = mag ? max(1u, ex) : 32u;
  unsigned value = m << max(0, int(ex) - 1);
  return (e << 26) + ((b & 128) << 17) + value;
}
template <bool Reset, bool External, int Q>
__device__ __forceinline__ unsigned fixed_correct(const unsigned (&sumcode)[Q],
                                                  const unsigned (&products)[Q],
                                                  const unsigned (&high)[Q],
                                                  const int (&peaks)[Q],
                                                  unsigned c, float dot) {
  unsigned lane = threadIdx.x % 32, owner = lane % Q;
  int ce = int((c >> 23) & 255) - 113;
  int my_e = 0, my_sum = 0;
#pragma unroll
  for (int j = 0; j < Q; j++) {
    int e = Reset ? peaks[j] : max(peaks[j], __shfl_sync(~0u, ce, j));
    // e = E + 14. The low byte holds the magnitude discarded by
    // per-product truncation, in units of 2^(E-13)/256.
    int shift = e - 17;
    unsigned p = products[j],
             val = __funnelshift_r(p, p, unsigned(shift)) & 255;
    if constexpr (External) {
      // Nonzero FP8 products are bounded by 448 squared. Only external seeds
      // can reach this range.
      if (shift > 24)
        val = shift < 28 ? (__funnelshift_r(p, high[j], shift) & 255) : 0;
    }
    int t = __reduce_add_sync(~0u,
                              (sumcode[j] & (1u << 24)) ? -int(val) : int(val));
    if (owner == j) {
      my_sum = t;
      my_e = peaks[j] >= 2 ? e : 0;
    }
  }
  if (!my_e) return Reset ? 0 : truncate_seed(c);
  // At E>=31 even 448*448 is smaller than one Hopper alignment unit.
  if constexpr (External)
    if (my_e >= 45) return truncate_seed(c);
  float inv = __uint_as_float(unsigned(154 - my_e) << 23);
  int s = __float2int_rn(fmaf(-float(my_sum), 1.f / 256, dot * inv));
  if constexpr (!Reset) s += __float2int_rz(__uint_as_float(c) * inv);
  return __float_as_uint(float(s) *
                         __uint_as_float(unsigned(my_e + 100) << 23)) &
         0xfffffc00u;
}
// Place four independent K32 products in the diagonal of one larger FP8 MMA.
// The physical row warp selects the K slab. Each output warp reads its own
// column range.
template <bool Raw, int Layout, int R, int Nr, int Nt, int Threads>
__global__ __launch_bounds__(Threads) void access_tile(const Input* inputs,
                                                       Bits* outputs) {
  constexpr int T = 16;
  constexpr int N = 4 * T, warps = Threads / 32;
  unsigned t = threadIdx.x, warp = t / 32, lane = t % 32, x = blockIdx.x;
  unsigned rowbase = blockIdx.y * R;
  constexpr unsigned tokenbase = 0;
  unsigned group = blockIdx.z;
  const Input& in = inputs[x];
  unsigned mb = 0, tb = 0;
  __shared__ __align__(128) uint8_t weights[128 * 32], acts[N * 32];
  __shared__ unsigned wcode[4][R][32], acode[4][T][32];
  __shared__ unsigned dots[4][R][T + (Layout == 1)];
  constexpr int words = (R + T) * 32;
  unsigned chunks[(words + Threads - 1) / Threads];
  __shared__ unsigned base;
  __shared__ uint64_t barrier;
#pragma unroll
  for (unsigned j = 0; j < (words + Threads - 1) / Threads; j++) {
    unsigned i = t + j * Threads;
    if (i < words) {
      unsigned r = i / 32, k = (i % 32) * 4, slab = k / 32;
      bool weight = r < R;
      const uint8_t* inrow =
          weight ? in.weights[rowbase + r] : in.activation[tokenbase + r - R];
      unsigned v = *reinterpret_cast<const unsigned*>(inrow + 128 * group + k);
      chunks[j] = v;
      unsigned physical = weight ? slab * 32 + r : slab * T + r - R;
      unsigned off = (physical / 8) * 256 + (k % 32 / 16) * 128 +
                     (physical % 8) * 16 + k % 16;
      *reinterpret_cast<unsigned*>((weight ? weights : acts) + off) = v;
      if constexpr (R == 16)
        if (weight) *reinterpret_cast<unsigned*>(weights + off + 512) = v;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  mb = sm_address(&barrier);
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
  tb = base;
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
#pragma unroll
  for (unsigned j = 0; j < (words + Threads - 1) / Threads; j++) {
    unsigned i = t + j * Threads;
    if (i < words) {
      unsigned r = i / 32, k = (i % 32) * 4, slab = k / 32, word = chunks[j];
      uint4 enc =
          make_uint4(fixed_code(word & 255), fixed_code((word >> 8) & 255),
                     fixed_code((word >> 16) & 255), fixed_code(word >> 24));
      unsigned* dest =
          r < R ? &wcode[slab][r][k % 32] : &acode[slab][r - R][k % 32];
      *reinterpret_cast<uint4*>(dest) = enc;
    }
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
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
          "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
          "=r"(v[15])
        : "r"(addr)
        : "memory");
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

  constexpr int Q = Nr * Nt;
#pragma unroll 1
  for (unsigned coord = warp; coord < (R / Nr) * (T / Nt); coord += warps) {
    unsigned r0 = (coord / (T / Nt)) * Nr, n0 = (coord % (T / Nt)) * Nt;
    unsigned owner = lane % Q, r = r0 + owner / Nt, n = n0 + owner % Nt,
             carry = 0;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      unsigned slab = 4 * group + s;
      unsigned weights_reg[Nr], acts_reg[Nt], p[Q], codes[Q], high[Q];
      int peaks[Q];
#pragma unroll
      for (int i = 0; i < Nr; i++) weights_reg[i] = wcode[s][r0 + i][lane];
#pragma unroll
      for (int j = 0; j < Nt; j++) acts_reg[j] = acode[s][n0 + j][lane];
#pragma unroll
      for (int j = 0; j < Q; j++) {
        unsigned w = weights_reg[j / Nt], a = acts_reg[j % Nt];
        codes[j] = w + a;
        unsigned wm = w & 0x3ffff, am = a & 0x3ffff;
        p[j] = wm * am;
        if constexpr (Raw) high[j] = __umulhi(wm, am);
        peaks[j] = __reduce_max_sync(~0u, int(codes[j])) >> 26;
      }
      float dot = __uint_as_float(dots[s][r][n]);
      carry = s ? fixed_correct<false, false>(codes, p, high, peaks, carry, dot)
                : fixed_correct<true, false>(codes, p, high, peaks, 0, dot);
      if constexpr (Raw) {
        unsigned z = fixed_correct<true, false>(codes, p, high, peaks, 0, dot);
        unsigned d =
            fixed_correct<false, true>(codes, p, high, peaks, in.seed, dot);
        if (lane < Q) {
          outputs[24 * x + slab][rowbase + r][tokenbase + n] = carry;
          outputs[24 * x + 8 + slab][rowbase + r][tokenbase + n] = z;
          outputs[24 * x + 16 + slab][rowbase + r][tokenbase + n] = d;
        }
      } else if (s == 3 && lane < Q)
        outputs[2 * x + group][rowbase + r][tokenbase + n] = carry;
    }
  }
}
