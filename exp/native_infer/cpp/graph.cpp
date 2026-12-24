#include "graph.h"
#include <ATen/ATen.h>
#include <ATen/core/CachingHostAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace hp {

using c10::cuda::CUDAEvent;
using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void Streams::synchronize() const {
    // Fence every stream before reporting an error from any one of them.
    auto upload = cudaStreamSynchronize(h2d_stream);
    auto compute = cudaStreamSynchronize(compute_stream);
    auto download = cudaStreamSynchronize(d2h_stream);
    C10_CUDA_CHECK(upload);
    C10_CUDA_CHECK(compute);
    C10_CUDA_CHECK(download);
}

size_t Buffers::bytes() const {
    // The pinned allocator rounds allocations up to power-of-two buckets.
    return std::bit_ceil(host.nbytes()) + std::bit_ceil(host_out.nbytes());
}

Buffers HostPool::acquire(int64_t bytes, int rows, int stride) {
    {
        std::lock_guard lock(mutex_);
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->host.numel() == bytes && it->host_out.size(0) == rows &&
                it->host_out.size(1) == stride) {
                bytes_ -= it->bytes();
                auto pair = std::move(*it);
                free_.erase(it);
                return pair;
            }
        }
    }
    // Pinned allocation can enter the CUDA driver. On a cold miss, pack
    // into ordinary CPU storage and populate the pool at launch instead.
    return {at::empty({bytes}, at::TensorOptions().device(at::kCPU).dtype(at::kByte)), {}};
}

void Buffers::pin(int rows, int stride) {
    if (host_out.defined()) return;
    auto pinned = at::TensorOptions().device(at::kCPU).pinned_memory(true);
    auto input = at::empty({host.numel()}, pinned.dtype(at::kByte));
    host_out = at::empty({rows, stride}, pinned.dtype(at::kFloat));
    std::memcpy(input.data_ptr(), host.data_ptr(), host.nbytes());
    host = std::move(input);
}

void HostPool::recycle(Buffers pair) {
    if (!pair.host_out.defined()) return;
    constexpr size_t cap = 128 << 20;
    auto bytes = pair.bytes();
    if (bytes > cap) return;
    std::lock_guard lock(mutex_);
    while (bytes_ + bytes > cap || free_.size() >= max_pairs) {
        bytes_ -= free_.front().bytes();
        free_.erase(free_.begin());
    }
    free_.push_back(std::move(pair));
    bytes_ += bytes;
}

void HostPool::clear() {
    {
        std::lock_guard lock(mutex_);
        free_.clear();
        bytes_ = 0;
    }
    at::getHostAllocator(at::kCUDA)->empty_cache();
}

StageEvents EventPool::acquire() {
    std::lock_guard lock(mutex_);
    if (free_.empty()) return {};
    auto bundle = std::move(free_.back());
    free_.pop_back();
    return bundle;
}

void EventPool::recycle(StageEvents bundle) {
    std::lock_guard lock(mutex_);
    if (free_.size() < cap) free_.push_back(std::move(bundle));
}

void EventPool::clear() {
    std::lock_guard lock(mutex_);
    free_.clear();
}

namespace {

// CPU-only description, shared by the packer and device tensor construction.
struct Layout {
    struct View {
        Field field;
        int64_t offset, stride;
        at::ScalarType type;
        int width;
    };
    std::array<View, Fields> views;
    int size = 0;
    int64_t bytes = 0;
    int count, output_stride;

    Layout(Op op, Shape shape)
        : count(shape.batch * (paired(op) ? 2 : 1)),
          output_stride(op == Op::Clock ? 8 : op == Op::Delta ? 2 : 1 + shape.actions) {
        const int widths[] = {shape.cards, shape.cards, shape.tokens, shape.actions, shape.events, 1};
        for (int i = 0; i < Fields; ++i) {
            auto col = schema[i];
            int width = widths[col.axis];
            if (width < 0 || (!width && col.axis == Action)) continue;
            auto type = col.kind == Kind::Integer ? at::kLong : col.kind == Kind::Float ? at::kFloat : at::kBool;
            int64_t stride = width * col.tail * c10::elementSize(type);
            bytes = (bytes + 7) & ~int64_t(7);
            views[size++] = {static_cast<Field>(i), bytes, stride, type, width};
            bytes += stride * count;
        }
    }

    auto columns() const { return std::span(views).first(size); }
};

struct GraphSlot {
    at::Tensor device, device_out;
    Tensors inputs;
    at::cuda::CUDAGraph graph;
    CUDAEvent compute_done, d2h_done;

    GraphSlot(Model& model, Precision precision, Op op, const Layout& layout, int rows,
         c10::MempoolId_t pool, bool eager, bool overlap) {
        auto cuda = at::TensorOptions().device(at::kCUDA);
        device = at::zeros({layout.bytes}, cuda.dtype(at::kByte));
        device_out = at::empty({rows, layout.output_stride}, cuda.dtype(at::kFloat));
        for (const auto& v : layout.columns()) {
            auto col = schema[v.field];
            c10::SmallVector<int64_t, 3> dims{layout.count};
            if (col.axis != State) dims.push_back(v.width);
            if (col.tail > 1) dims.push_back(col.tail);
            inputs.emplace(col.name,
                device.narrow(0, v.offset, v.stride * layout.count).view(v.type).view(dims));
        }

        // Persistent buffers and lookup tables live outside the shared pool.
        model.prepare(precision);
        if (eager) return;
        run(model, precision, op);
        run(model, precision, op);
        graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
        try {
            run(model, precision, op);
        } catch (...) {
            try { graph.capture_end(); } catch (...) {}
            throw;
        }
        graph.capture_end();
        // The first upload must also wait for zeros and warmup to finish.
        if (overlap) compute_done.record();
    }

    void run(Model& model, Precision precision, Op op) {
        device_out.copy_(model.forward(inputs, precision, paired(op), op == Op::Clock));
    }
};

}  // namespace

struct GraphCache::Tile {
    std::unique_ptr<GraphSlot> slots[2];
    int next = 0;

    std::unique_ptr<GraphSlot>& select(bool overlap) {
        if (!overlap) return slots[0];
        // Cold tiles keep one slot. With two outstanding downloads, reuse
        // the older slot via stream waits, without blocking the submitter.
        int i = 0;
        if (slots[0] && !slots[0]->d2h_done.query())
            i = !slots[1] || slots[1]->d2h_done.query() ? 1 : next;
        next = 1 - i;
        return slots[i];
    }
};

GraphCache::GraphCache() : pool_(at::cuda::graph_pool_handle()) {}
GraphCache::~GraphCache() = default;

struct Run::Stage {
    Job job;
    Layout layout;
    Buffers buffers;
    StageEvents events;
    Clock::time_point before;

    Stage(Job work, Op op, HostPool& pool)
        : job(std::move(work)), layout(op, job.shape),
          buffers(pool.acquire(layout.bytes, job.shape.batch, layout.output_stride)) {}

    void scatter(float* output, int stride, HpStats& stats, bool overlap) const {
        stats.replay_ms += elapsed_ms(before);
        // Adjacent operations on one stream share a timestamp. On separate
        // streams the start events exclude time blocked on dependencies.
        auto& compute_start = overlap ? events.compute_start : events.uploaded;
        auto& d2h_start = overlap ? events.d2h_start : events.computed;
        stats.h2d_ms += events.start.elapsed_time(events.uploaded);
        stats.forward_ms += compute_start.elapsed_time(events.computed);
        stats.d2h_ms += d2h_start.elapsed_time(events.downloaded);

        const auto src = buffers.host_out.data_ptr<float>();
        const int width = layout.output_stride;
        for (size_t i = 0; i < job.indices.size(); ++i) {
            auto dest = output + job.indices[i] * stride;
            std::copy_n(src + i * width, width, dest);
            std::fill(dest + width, dest + stride, -std::numeric_limits<float>::infinity());
        }
    }
};

void Run::prepare(Job job) {
    auto pack_start = Clock::now();
    auto& stage = stages.emplace_back(std::move(job), batch.op, buffers);
    auto data = stage.buffers.host.data_ptr<uint8_t>();
    const auto& indices = stage.job.indices;
    const auto rows = stage.job.shape.batch;
    for (const auto& v : stage.layout.columns()) {
        auto dest = data + v.offset;
        // Paired views have two independent padded regions: roots, then endpoints.
        for (int base = 0; base < batch.rows.size(); base += batch.n) {
            for (int i : indices) {
                batch.rows[base + i].pack(v.field, dest, v.stride);
                dest += v.stride;
            }
            const size_t tail = (rows - indices.size()) * v.stride;
            if (tail) std::memset(dest, 0, tail);
            dest += tail;
        }
    }
    stats.pack_ms += elapsed_ms(pack_start);
}

Run::Run(Streams& streams, HostPool& buffers, EventPool& events, GraphCache& cache, Model& model,
         Batch batch, const HpBatch& io, bool eager)
    : streams(streams), buffers(buffers), events(events), cache(cache), model(model),
      batch(std::move(batch)), io(io), eager(eager) {
    if (eager) prepare(this->batch.eager_job());
    else for (auto& job : this->batch.partitions()) prepare(std::move(job));
}

void Run::enqueue(Stage& stage, Precision precision) {
    // Eager temporaries use only their allocation stream, including both copies.
    std::unique_ptr<GraphSlot> transient;
    auto shape = stage.job.shape;
    auto& selected = eager ? transient : cache.tiles_[{precision, batch.op, shape, overlap}].select(overlap);
    if (!selected) {
        auto start = Clock::now();
        selected = std::make_unique<GraphSlot>(model, precision, batch.op, stage.layout, shape.batch,
                                               cache.pool_, eager, overlap);
        if (!eager) {
            ++stats.captures;
            stats.capture_ms += elapsed_ms(start);
        }
    }
    auto& slot = *selected;
    auto compute = streams.compute_stream;
    auto upload = overlap ? streams.h2d_stream : compute;
    auto download = overlap ? streams.d2h_stream : compute;
    stage.buffers.pin(shape.batch, stage.layout.output_stride);
    stage.events = events.acquire();
    auto& timing = stage.events;
    // The launch guard already selected this device and capture is over.
    // Skip the per-record stream capture query for these ordinary events.
    auto record = [](CUDAEvent& event, c10::cuda::CUDAStream stream) {
        event.create(stream.device_index());
        C10_CUDA_CHECK(cudaEventRecord(event.event(), stream));
    };
    stage.before = Clock::now();
    // The next upload can overwrite the input once compute finishes. The
    // output remains live until the previous download on this slot finishes.
    if (overlap) slot.compute_done.block(upload);
    record(timing.start, upload);
    C10_CUDA_CHECK(cudaMemcpyAsync(slot.device.data_ptr(), stage.buffers.host.data_ptr(),
                                   stage.layout.bytes, cudaMemcpyHostToDevice, upload));
    record(timing.uploaded, upload);
    if (overlap) {
        timing.uploaded.block(compute);
        slot.d2h_done.block(compute);
        record(timing.compute_start, compute);
    }
    if (eager) slot.run(model, precision, batch.op);
    else {
        slot.graph.replay();
        ++stats.replays;
        if (!stats.retries) stats.graph_bucket_rows += shape.batch;
    }
    record(timing.computed, compute);
    if (overlap) {
        slot.compute_done.record(compute);
        timing.computed.block(download);
        record(timing.d2h_start, download);
    }
    C10_CUDA_CHECK(cudaMemcpyAsync(stage.buffers.host_out.data_ptr(), slot.device_out.data_ptr(),
                                   slot.device_out.nbytes(), cudaMemcpyDeviceToHost, download));
    record(timing.downloaded, download);
    if (overlap) slot.d2h_done.record(download);
}

void Run::launch(bool overlap_streams) {
    overlap = overlap_streams && !eager;
    std::lock_guard lock(device_lock);
    // Every graph sharing the scratch pool is captured and replayed here.
    c10::cuda::CUDAStreamGuard guard(streams.compute_stream);
    auto precision = stats.retries ? Precision::FP32 : static_cast<Precision>(io.precision);
    try {
        for (auto& stage : stages) enqueue(stage, precision);
    } catch (...) {
        // A partial launch may leave a raw DMA copy without a new event.
        // Never put its buffers or stale events back in the pools on a failed fence.
        try {
            streams.synchronize();
        } catch (...) {
            stages.clear();
            throw;
        }
        recycle();
        throw;
    }
}

Run::~Run() {
    if (stages.empty()) return;
    // Unlaunched stages own no recorded events. Cancellation must retain
    // both pinned allocations through the last copy.
    auto& end = stages.back().events.downloaded;
    if (end.isCreated()) {
        auto status = cudaEventSynchronize(end.event());
        if (status != cudaSuccess) {
            C10_CUDA_CHECK_WARN(status);
            return;
        }
    }
    recycle();
}

void Run::recycle() {
    for (auto& stage : stages) {
        buffers.recycle(std::move(stage.buffers));
        if (stage.events.downloaded.isCreated()) events.recycle(std::move(stage.events));
    }
    stages.clear();
}

bool Run::poll(bool wait, HpStats& totals) {
    TORCH_CHECK(!stages.empty(), "No outstanding GPU work");
    auto& end = stages.back().events.downloaded;
    if (wait) end.synchronize();
    else if (!end.query()) return false;
    auto precision = static_cast<Precision>(io.precision);
    auto finite = [&](int i) {
        auto p = io.output + i * batch.stride;
        int length = batch.op == Op::Policy ? 1 + batch.rows[i].lengths[Action] : batch.stride;
        return std::all_of(p, p + length, [](float x) { return std::isfinite(x); });
    };
    for (auto& stage : stages) {
        stage.scatter(io.output, batch.stride, stats, overlap);
        if (stats.retry_batches)
            for (int i : stage.job.indices) TORCH_CHECK(finite(i), "Nonfinite FP32 retry at row ", i);
    }
    recycle();
    if (!stats.retry_batches) {
        std::vector<int> retry;
        for (int i = 0; i < batch.n; ++i) {
            if (!finite(i)) {
                ++stats.nonfinite;
                TORCH_CHECK(precision != Precision::FP32, "Nonfinite FP32 output at row ", i);
                retry.push_back(i);
            } else if (precision != Precision::FP32 && batch.op == Op::Policy &&
                       batch.rows[i].tie(io.output + i * batch.stride + 1, io.margin, precision == Precision::FP16)) {
                retry.push_back(i);
            }
        }
        stats.retries += retry.size();
        if (!retry.empty()) retry_start = Clock::now();
        std::span<const int> pending(retry);
        while (!pending.empty()) {
            auto chunk = pending.first(std::min<size_t>(64, pending.size()));
            prepare({batch.retry_shape(chunk), {chunk.begin(), chunk.end()}});
            ++stats.retry_batches;
            pending = pending.subspan(chunk.size());
        }
        if (!stages.empty()) {
            launch(overlap);
            return false;
        }
    } else {
        stats.retry_ms = elapsed_ms(retry_start);
    }
    std::lock_guard lock(device_lock);
    totals.h2d_ms += stats.h2d_ms;
    totals.forward_ms += stats.forward_ms;
    totals.d2h_ms += stats.d2h_ms;
    totals.replay_ms += stats.replay_ms;
    totals.retries += stats.retries;
    totals.retry_batches += stats.retry_batches;
    totals.graph_bucket_rows += stats.graph_bucket_rows;
    totals.capture_ms += stats.capture_ms;
    totals.retry_ms += stats.retry_ms;
    totals.pack_ms += stats.pack_ms;
    totals.nonfinite += stats.nonfinite;
    totals.captures += stats.captures;
    totals.replays += stats.replays;
    return true;
}

}  // namespace hp
