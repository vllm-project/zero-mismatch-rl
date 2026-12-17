template <class Launch>
void time_set(const std::vector<std::string>& labels, int tiles, Launch launch,
              bool graph) {
  constexpr int reps = 16, rounds = 17;
  std::vector<cudaGraphExec_t> executable(labels.size());
  cudaStream_t stream = cudaStreamPerThread;
  for (int j = 0; j < int(labels.size()); ++j) {
    if (graph) {
      cudaGraph_t g;
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      for (int r = 0; r < reps; r++) launch(j);
      CHECK(cudaStreamEndCapture(stream, &g));
      size_t nodes = 0;
      CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
      if (nodes != size_t(reps * (labels[j] == "old_pair" ||
                                          labels[j] == "integer_packed"
                                      ? 2
                                      : 1)))
        throw std::runtime_error("graph node count");
      printf("NODES,%d,%s,%zu\n", tiles, labels[j].c_str(), nodes);
      if (tiles == 32)
        CHECK(cudaGraphDebugDotPrint(g, (labels[j] + ".dot").c_str(), 0));
      CHECK(cudaGraphInstantiate(&executable[j], g, 0));
      CHECK(cudaGraphDestroy(g));
      CHECK(cudaGraphLaunch(executable[j], stream));
    } else {
      for (int r = 0; r < 4; r++) launch(j);
    }
  }
  CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  std::vector<std::vector<float>> samples(labels.size());
  for (int i = 0; i < rounds; i++)
    for (int t = 0; t < int(labels.size()); t++) {
      int j = (i + (i % 2 ? int(labels.size()) - t : t)) % int(labels.size());
      CHECK(cudaEventRecord(start, stream));
      if (graph)
        CHECK(cudaGraphLaunch(executable[j], stream));
      else
        for (int r = 0; r < reps; r++) launch(j);
      CHECK(cudaEventRecord(end, stream));
      CHECK(cudaEventSynchronize(end));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, start, end));
      samples[j].push_back(ms * 1000 / reps);
      printf("TIME,%s,%d,%s,%d,%.5f\n", graph ? "graph" : "stream", tiles,
             labels[j].c_str(), i, ms * 1000 / reps);
    }
  for (size_t j = 0; j < labels.size(); ++j) {
    std::sort(samples[j].begin(), samples[j].end());
    printf("MEDIAN_US,%s,%d,%s,%.5f\n", graph ? "graph" : "stream", tiles,
           labels[j].c_str(), samples[j][rounds / 2]);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(end));
  if (graph)
    for (auto e : executable) CHECK(cudaGraphExecDestroy(e));
}
