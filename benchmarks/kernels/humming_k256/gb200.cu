#include "probe_types.cuh"
#include <vector>
#include <algorithm>
#include <string>
#include <fstream>
#include <stdexcept>
static std::vector<char> read_file(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0) throw std::runtime_error(path);
  size_t size = size_t(file.tellg());
  std::vector<char> data(size);
  file.seekg(0);
  if (!file.read(data.data(), size)) throw std::runtime_error(path);
  return data;
}

#include "native.cuh"
#include "baselines.cuh"
#include "corrected.cuh"
#include "timing.cuh"
constexpr int variants = 7;
const char* names[] = {"native",         "old_fused",      "old_pair",
                       "integer_shared", "integer_packed", "corrected32",
                       "corrected208"};
Packed* workspace;
template <bool Raw>
void launch(int v, const Input* inputs, Bits* scratch, Bits* out, unsigned n) {
  switch (v) {
    case 0:
      native_groups<<<dim3(n, 2), 128>>>(inputs, out);
      break;
    case 1:
      diagonal<Raw, IntegerTail, 32, 16, 8, 1024>
          <<<dim3(n, 2, 2), 1024>>>(inputs, out);
      break;
    case 2:
      produce<32, 16, 256><<<dim3(n, 2, 2), 256>>>(inputs, workspace, scratch);
      packed_output<Raw, SignedTail, 1, 4>
          <<<dim3(n, 32, 2), 256>>>(inputs, workspace, scratch, out);
      break;
    case 3:
      direct_shared<Raw, SumInteger, 32, 16, 8, 1024>
          <<<dim3(n, 2, 2), 1024>>>(inputs, out);
      break;
    case 4:
      prepare<<<dim3(n, 8), 256>>>(inputs, workspace);
      packed_output<Raw, SumInteger, 2, 4>
          <<<dim3(n, 16, 2), 256>>>(inputs, workspace, scratch, out);
      break;
    case 5:
      access_tile<Raw, 1, 32, 2, 4, 512><<<dim3(n, 2, 2), 512>>>(inputs, out);
      break;
    case 6:
      access_tile<Raw, 0, 16, 2, 4, 256><<<dim3(n, 4, 2), 256>>>(inputs, out);
      break;
  }
  CHECK(cudaGetLastError());
}
static void compare(const void* got, const void* expected, size_t bytes,
                    const char* label) {
  if (!memcmp(got, expected, bytes)) return;
  auto a = static_cast<const unsigned*>(got),
       b = static_cast<const unsigned*>(expected);
  for (size_t i = 0; i < bytes / 4; ++i)
    if (a[i] != b[i]) {
      fprintf(stderr, "%s first mismatch at %zu: got %08x expected %08x\n",
              label, i, a[i], b[i]);
      exit(3);
    }
}

void run(const char* inputfile, const char* goldfile, const char* nativefile,
         bool measure) {
  printf("DATASET,%s\n", inputfile);
  auto host = read_file(inputfile), gold = read_file(goldfile),
       native = read_file(nativefile);
  unsigned n = host.size() / sizeof(Input);
  size_t bytes = size_t(n) * 24 * sizeof(Bits);
  if (!n || n * sizeof(Input) != host.size() || gold.size() != bytes ||
      native.size() != size_t(n) * 2 * sizeof(Bits))
    exit(1);
  Input* inputs;
  Bits* out;
  Bits* scratch;
  CHECK(cudaMalloc(&workspace, n * sizeof(Packed)));
  CHECK(cudaMalloc(&inputs, host.size()));
  CHECK(cudaMalloc(&out, bytes));
  CHECK(cudaMalloc(&scratch, n * 8 * sizeof(Bits)));
  CHECK(cudaMemcpy(inputs, host.data(), host.size(), cudaMemcpyHostToDevice));
  std::vector<char> result(bytes);
  for (int v = 0; v < variants; v++) {
    int repeats = 2;
    if (v)
      for (int rep = 0; rep < repeats; rep++) {
        CHECK(cudaMemset(out, 0xff, bytes));
        launch<true>(v, inputs, scratch, out, n);
        CHECK(cudaMemcpy(result.data(), out, bytes, cudaMemcpyDeviceToHost));
        if (memcmp(result.data(), gold.data(), bytes)) {
          size_t word = 0;
          while (memcmp(result.data() + 4 * word, gold.data() + 4 * word, 4) ==
                 0)
            ++word;
          size_t tile = word / (24 * rows * cols);
          unsigned seed;
          memcpy(&seed, host.data() + tile * sizeof(Input), sizeof(seed));
          std::ofstream witness("first-mismatch.input", std::ios::binary);
          witness.write(host.data() + tile * sizeof(Input), sizeof(Input));
          witness.close();
          if (!witness)
            throw std::runtime_error("cannot save first-mismatch.input");
          fprintf(
              stderr,
              "%s %s tile=%zu mode=%zu K32=%zu row=%zu token=%zu seed=%08x\n",
              inputfile, names[v], tile, word / (8 * rows * cols) % 3,
              word / (rows * cols) % 8, word / cols % rows, word % cols, seed);
          compare(result.data(), gold.data(), bytes, names[v]);
        }
        if (!rep && (v == 5 || v == 6) && (n == 2 || n == 208)) {
          std::ofstream f(
              std::string(names[v]) + "-" + std::to_string(n) + ".bin",
              std::ios::binary);
          f.write(result.data(), bytes);
          f.close();
          if (!f) throw std::runtime_error("cannot save raw outputs");
        }
      }
    CHECK(cudaMemset(out, 0xff, bytes));
    launch<false>(v, inputs, scratch, out, n);
    CHECK(cudaMemcpy(result.data(), out, n * 2 * sizeof(Bits),
                     cudaMemcpyDeviceToHost));
    auto& ref = v ? gold : native;
    for (unsigned i = 0; i < n; i++)
      for (unsigned h = 0; h < 2; h++)
        compare(
            result.data() + (i * 2 + h) * sizeof(Bits),
            ref.data() + (v ? i * 24 + 4 * h + 3 : i * 2 + h) * sizeof(Bits),
            sizeof(Bits), names[v]);
    printf("PASS,%s,%u,%s\n", names[v], n,
           v ? "raw_twice_and_endpoints" : "native_endpoints");
  }
  if (measure) {
    for (unsigned tiles : {32u, n}) {
      std::vector<std::string> base(names, names + variants);
      auto exact = [&](int j) {
        launch<false>(j, inputs, scratch, out, tiles);
      };
      for (int j = 0; j < variants; j++) {
        cudaGraph_t g;
        cudaGraphExec_t exec;
        CHECK(cudaMemset(out, 0xff, tiles * 2 * sizeof(Bits)));
        CHECK(cudaStreamBeginCapture(cudaStreamPerThread,
                                     cudaStreamCaptureModeThreadLocal));
        exact(j);
        CHECK(cudaStreamEndCapture(cudaStreamPerThread, &g));
        CHECK(cudaGraphInstantiate(&exec, g, 0));
        CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
        CHECK(cudaMemcpy(result.data(), out, tiles * 2 * sizeof(Bits),
                         cudaMemcpyDeviceToHost));
        auto& ref = j ? gold : native;
        for (unsigned i = 0; i < tiles; i++)
          for (unsigned h = 0; h < 2; h++)
            compare(result.data() + (i * 2 + h) * sizeof(Bits),
                    ref.data() +
                        (j ? i * 24 + 4 * h + 3 : i * 2 + h) * sizeof(Bits),
                    sizeof(Bits), "graph K128");
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(g));
      }
      printf("PASS,graph_endpoints,%u,all_variants\n", tiles);
      time_set(base, tiles, exact, true);
      time_set(base, tiles, exact, false);
    }
  }
  CHECK(cudaFree(workspace));
  CHECK(cudaFree(inputs));
  CHECK(cudaFree(out));
  CHECK(cudaFree(scratch));
}

int main(int argc, char** argv) {
  if (argc != 2 || (strcmp(argv[1], "check") && strcmp(argv[1], "bench")))
    return 1;
  setvbuf(stdout, nullptr, _IOLBF, 0);
  cudaDeviceProp p;
  CHECK(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB200") || p.major != 10 || p.minor != 0) return 1;
  printf("%s SM%d%d\n", p.name, p.major, p.minor);
  run("collision.input", "collision.reference", "collision.native", false);
  run("stress.input", "stress.reference", "stress.native", false);
  run("edge.input", "edge.reference", "edge.native", false);
  run("full.input", "full.reference", "full.native", !strcmp(argv[1], "bench"));
}
