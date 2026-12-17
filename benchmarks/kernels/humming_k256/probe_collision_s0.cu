#include "/home/inf-aoshen/dual_track/pr3_humming/zero-mismatch-rl/benchmarks/kernels/humming_k256/probe_types.cuh"
#include <fstream>
#include <vector>

__global__ void native_first_k32(const Input* inputs, Bits* outputs) {
  const Input& in = inputs[blockIdx.x];
  Bits& out = outputs[blockIdx.x];
  const unsigned tid = threadIdx.x, warp = tid / 32;
  __shared__ __align__(128) uint8_t act[16 * 32];
  __shared__ __align__(128) uint8_t weight[64 * 32];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t barrier;
  if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sm_address(&barrier)));
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(sm_address(&tmem_base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  const uint32_t tb = tmem_base, mb = sm_address(&barrier);
  for (unsigned i = tid; i < 64 * 32 / 4; i += 128) {
    unsigned r = i / 8, k = (i % 8) * 4;
    unsigned off = (r / 8) * 256 + (k / 16) * 128 + (r % 8) * 16 + (k % 16);
    *reinterpret_cast<uint32_t*>(weight + off) = *reinterpret_cast<const uint32_t*>(&in.weights[r][k]);
  }
  for (unsigned i = tid; i < 16 * 32 / 4; i += 128) {
    unsigned n = i / 8, k = (i % 8) * 4;
    unsigned off = (n / 8) * 256 + (k / 16) * 128 + (n % 8) * 16 + (k % 16);
    *reinterpret_cast<uint32_t*>(act + off) = *reinterpret_cast<const uint32_t*>(&in.activation[n][k]);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
    constexpr uint32_t idesc = (1u << 4) | (2u << 17) | (4u << 24);
    uint64_t dw = fmt | ((sm_address(weight) >> 4) & 0x3fff);
    uint64_t da = fmt | ((sm_address(act) >> 4) & 0x3fff);
    uint32_t zero = 0;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 0, 0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p; }" :: "r"(tb), "l"(dw), "l"(da), "r"(idesc), "r"(zero) : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mb) : "memory");
  }
  asm volatile("{ .reg .pred p; L0_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra L0_%=; }" ::"r"(mb) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t addr = tb + ((warp * 32) << 16);
  for (unsigned n = 0; n < cols; ++n) {
    uint32_t bits;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(bits) : "r"(addr + n) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (tid < rows) out[tid][n] = bits;
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(tb));
}

int main(int argc, char** argv) {
  std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
  size_t sz = f.tellg(); f.seekg(0);
  std::vector<char> h(sz); f.read(h.data(), sz);
  unsigned n = sz / sizeof(Input);
  Input* di; Bits* do_;
  CHECK(cudaMalloc(&di, sz)); CHECK(cudaMalloc(&do_, n * sizeof(Bits)));
  CHECK(cudaMemcpy(di, h.data(), sz, cudaMemcpyHostToDevice));
  native_first_k32<<<n, 128>>>(di, do_);
  CHECK(cudaDeviceSynchronize());
  auto* out = new Bits[n];
  CHECK(cudaMemcpy(out, do_, n * sizeof(Bits), cudaMemcpyDeviceToHost));
  for (unsigned c = 0; c < n; ++c) {
    printf("COLLISION_NATIVE_S0 case=%u [0][0]=0x%08x [0][1]=0x%08x [1][0]=0x%08x\n", c, out[c][0][0], out[c][0][1], out[c][1][0]);
  }
  return 0;
}
