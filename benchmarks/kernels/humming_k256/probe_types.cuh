#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr unsigned rows = 64, cols = 16, depth = 256;
enum Mode { Chain, SingleZero, SingleSeed };
struct Input {
  uint32_t seed, reserved[3];
  uint8_t weights[rows][depth];
  uint8_t activation[cols][depth];
};
static_assert(sizeof(Input) == 20496);
using Bits = uint32_t[rows][cols];

__device__ uint32_t sm_address(const void* p) {
  return __cvta_generic_to_shared(p);
}

#define CHECK(call)                                                \
  do {                                                             \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
      fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
      exit(2);                                                     \
    }                                                              \
  } while (0)
