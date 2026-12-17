__global__ void native_groups(const Input* inputs, Bits* outputs) {
  const Input& in = inputs[blockIdx.x];
  Bits& out = outputs[blockIdx.x * 2 + blockIdx.y];
  const unsigned tid = threadIdx.x, warp = tid / 32;
  __shared__ __align__(128) uint8_t w[4][128 * 32], a[4][32 * 32];
  __shared__ uint32_t tbase;
  __shared__ uint64_t barrier;
  // Replicate the logical 64x16 tile into the supported 128x32
  // instruction tile. Issue each K32 on the same TMEM accumulator.
  for (unsigned i = tid; i < 4 * (128 + 32) * 2; i += 128) {
    unsigned s = i / 320, r = (i / 2) % 160, h = i % 2;
    unsigned row = r < 128 ? r : r - 128;
    unsigned off = (row / 8) * 256 + h * 128 + (row % 8) * 16;
    const uint8_t* src =
        r < 128 ? in.weights[row % rows] : in.activation[row % cols];
    uint8_t* dst = r < 128 ? w[s] : a[s];
    *reinterpret_cast<uint4*>(dst + off) = *reinterpret_cast<const uint4*>(
        src + 32 * (s + 4 * blockIdx.y) + h * 16);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  unsigned mb = sm_address(&barrier);
  if (tid == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb));
  if (warp == 0) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::
            "r"(sm_address(&tbase))
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  uint32_t tb = tbase, addr = tb + ((warp * 32) << 16);
  if (tid == 0) {
    constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
    constexpr uint32_t idesc = (1u << 4) | (4u << 17) | (8u << 24);
    uint32_t zero = 0;
    for (unsigned s = 0; s < 4; ++s) {
      uint64_t dw = fmt | ((sm_address(w[s]) >> 4) & 0x3fff);
      uint64_t da = fmt | ((sm_address(a[s]) >> 4) & 0x3fff);
      uint32_t carry = s != 0;
      asm volatile(
          "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
          "tcgen05.mma.cta_group::1.kind::f8f6f4 "
          "[%0],%1,%2,%3,{%5,%5,%5,%5},p; }" ::"r"(tb),
          "l"(dw), "l"(da), "r"(idesc), "r"(carry), "r"(zero)
          : "memory");
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" ::"r"(mb)
        : "memory");
  }
  asm volatile(
      "{ .reg .pred p; LP_%=: mbarrier.try_wait.parity.shared::cta.b64 "
      "p,[%0],0;"
      " @!p bra LP_%=; }" ::"r"(mb)
      : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  for (unsigned n = 0; n < cols; ++n) {
    uint32_t bits;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=r"(bits)
                 : "r"(addr + n)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (tid < rows) out[tid][n] = bits;
  }
  __syncthreads();
  if (warp == 0)
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(tb));
}
