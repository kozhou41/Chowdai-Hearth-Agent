#pragma once
#include "batch.h"
#include "model.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAEvent.h>
#include <chrono>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace hp {

extern std::mutex device_lock;

struct Streams {
    c10::cuda::CUDAStream h2d_stream, compute_stream, d2h_stream;
    void synchronize() const;
};

struct Buffers {
    at::Tensor host, host_out;
    size_t bytes() const;
    void pin(int rows, int stride);
};

// Only completed pairs are eligible for reuse. The oldest pair is evicted first.
class HostPool {
public:
    HostPool() { free_.reserve(max_pairs); }
    Buffers acquire(int64_t bytes, int rows, int stride);
    void recycle(Buffers);
    void clear();

private:
    static constexpr size_t max_pairs = 128;
    std::mutex mutex_;
    size_t bytes_ = 0;
    std::vector<Buffers> free_;
};

struct StageEvents {
    c10::cuda::CUDAEvent start{cudaEventDefault}, uploaded{cudaEventDefault},
                         compute_start{cudaEventDefault}, computed{cudaEventDefault},
                         d2h_start{cudaEventDefault}, downloaded{cudaEventDefault};
};

class EventPool {
public:
    EventPool() { free_.reserve(cap); }
    StageEvents acquire();
    void recycle(StageEvents);
    void clear();

private:
    static constexpr size_t cap = 64;
    std::mutex mutex_;
    std::vector<StageEvents> free_;
};

class GraphCache {
public:
    GraphCache();
    ~GraphCache();

private:
    friend class Run;
    struct Tile;
    // Mixed-mode library callers must not share a slot with a pending D2H on another stream.
    using Key = std::tuple<Precision, Op, Shape, bool>;
    c10::MempoolId_t pool_;
    std::map<Key, Tile> tiles_;
};

// A run has a single owner. Only enqueue and shared counters require the
// device lock. The model and all borrowed allocations outlive the run.
class Run {
public:
    Run(Streams&, HostPool&, EventPool&, GraphCache&, Model&, Batch, const HpBatch&, bool eager);
    ~Run();
    void launch(bool overlap_streams);
    bool poll(bool wait, HpStats& totals);
    HpStats stats{};

private:
    struct Stage;
    Streams& streams;
    HostPool& buffers;
    EventPool& events;
    GraphCache& cache;
    Model& model;
    Batch batch;
    HpBatch io;
    bool eager;
    bool overlap = false;
    std::vector<Stage> stages;
    std::chrono::steady_clock::time_point retry_start;
    void prepare(Job);
    void enqueue(Stage&, Precision);
    void recycle();
};

}  // namespace hp
