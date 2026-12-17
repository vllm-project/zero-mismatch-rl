#include "probe_types.cuh"
__global__ void probe(const Input* inputs, Bits* outputs) {
  const unsigned case_id = blockIdx.x, end = blockIdx.y, mode = blockIdx.z;
  const unsigned first = mode == Chain ? 0 : end;
  const Input& in = inputs[case_id];
  Bits& out = outputs[(case_id * 3 + mode) * 8 + end];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;

  // The original Humming RS operation consumes expert weights in registers
  // and a 128-byte swizzled activation descriptor. Tile coordinates below
  // are instruction coordinates (expert channel, token).
  __shared__ __align__(1024) uint8_t act[2][cols][128];
  for (unsigned i = tid; i < cols * depth / 16; i += 128) {
    unsigned n = i / 16, chunk = i % 16;
    unsigned physical = (chunk % 8) ^ (n % 8);
    *reinterpret_cast<uint4*>(&act[chunk / 8][n][physical * 16]) =
        *reinterpret_cast<const uint4*>(&in.activation[n][chunk * 16]);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float accum[8];
  for (float& d : accum) d = __uint_as_float(in.seed);
  unsigned r = warp * 16 + lane / 4, k4 = (lane % 4) * 4;
  // Load the generic registers before the asynchronous instruction group.
  uint32_t frag[8][4];
  for (unsigned s = first; s <= end; ++s) {
    for (unsigned j = 0; j < 4; ++j) {
      frag[s][j] = *reinterpret_cast<const uint32_t*>(
          &in.weights[r + (j % 2) * 8][32 * s + k4 + (j / 2) * 16]);
    }
  }
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  for (unsigned s = first; s <= end; ++s) {
    uint64_t desc = (uint64_t(1) << 62) | (uint64_t(64) << 32) |
                    ((sm_address(&act[s / 4][0][0]) >> 4) & 0x3fff);
    desc += 2 * (s % 4);
    bool carry = mode == Chain ? (s % 4 != 0) : mode == SingleSeed;
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%13,0; "
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,p,1,1; }"
        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3]),
          "+f"(accum[4]), "+f"(accum[5]), "+f"(accum[6]), "+f"(accum[7])
        : "r"(frag[s][0]), "r"(frag[s][1]), "r"(frag[s][2]), "r"(frag[s][3]),
          "l"(desc), "r"(unsigned(carry)));
    if (s % 4 == 3 || s == end) {
      asm volatile(
          "wgmma.commit_group.sync.aligned;\n"
          "wgmma.wait_group.sync.aligned 0;" ::
              : "memory");
    }
  }
  for (unsigned j = 0; j < 8; ++j)
    out[r + (j / 2 % 2) * 8][(j / 4) * 8 + (lane % 4) * 2 + j % 2] =
        __float_as_uint(accum[j]);
}
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("%s SM%d%d\n", prop.name, prop.major, prop.minor);
  if (!strstr(prop.name, "H200") || prop.major * 10 + prop.minor != 90)
    return 2;
  FILE* file = fopen(argv[1], "rb");
  if (!file) return 3;
  fseek(file, 0, SEEK_END);
  long size = ftell(file);
  rewind(file);
  if (size <= 0 || size % sizeof(Input)) return 4;
  unsigned cases = size / sizeof(Input);
  auto* host = new Input[cases];
  if (fread(host, sizeof(Input), cases, file) != cases) return 5;
  fclose(file);
  Input* input;
  Bits* result;
  size_t bytes = size_t(cases) * 24 * sizeof(Bits);
  CHECK(cudaMalloc(&input, size));
  CHECK(cudaMalloc(&result, bytes));
  CHECK(cudaMemcpy(input, host, size, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(result, 0xff, bytes));
  probe<<<dim3(cases, 8, 3), 128>>>(input, result);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  auto* raw = new uint8_t[bytes];
  CHECK(cudaMemcpy(raw, result, bytes, cudaMemcpyDeviceToHost));
  file = fopen(argv[2], "wb");
  if (!file || fwrite(raw, 1, bytes, file) != bytes || fclose(file)) return 6;
  return 0;
}
