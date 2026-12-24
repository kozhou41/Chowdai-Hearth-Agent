#include "engine.h"
#include "graph.h"
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cstdlib>
#include <cstring>
#include <mutex>

static_assert(sizeof(HpBatch) == 56 && offsetof(HpBatch, flags) == 28 &&
              offsetof(HpBatch, margin) == 32 && sizeof(HpConfig) == 64 &&
              sizeof(HpStats) == 120 && sizeof(HpTensor) == 40);

struct HpEngine {
    hp::Streams streams;
    hp::HostPool buffers;
    hp::EventPool events;
    HpStats stats{};
    size_t generations = 0;
};

struct HpModel {
    HpEngine& engine;
    HpConfig config;
    hp::Model model;
    hp::GraphCache graphs;
};

struct HpPending {
    HpEngine& engine;
    hp::Run run;

    HpPending(HpModel& m, const HpBatch& input, hp::Op op, bool eager)
        : engine(m.engine),
          run(engine.streams, engine.buffers, engine.events, m.graphs, m.model,
              hp::Batch(op, input, m.config, eager), input, eager) {}
};

struct HpPrepared {
    std::unique_ptr<HpPending> pending;
};

// CUDAGraph capture, cache ownership and allocator cleanup share this lock.
// The Rust handles keep the engine and selected generation alive during calls.
std::mutex hp::device_lock;

namespace {

int failure(char** error, const char* message) noexcept {
    if (error) {
        size_t size = std::strlen(message) + 1;
        *error = static_cast<char*>(std::malloc(size));
        if (*error) std::memcpy(*error, message, size);
    }
    return 1;
}

template<class F>
int checked(char** error, F call) noexcept {
    if (error) *error = nullptr;
    try {
        c10::InferenceMode inference;
        call();
        return 0;
    } catch (const c10::Error& e) {
        return failure(error, e.what_without_backtrace());
    } catch (const std::exception& e) {
        return failure(error, e.what());
    } catch (...) {
        return failure(error, "Unknown native inference exception");
    }
}

template<class F>
int serialized(char** error, F call) noexcept {
    return checked(error, [&] {
        std::lock_guard lock(hp::device_lock);
        call();
    });
}

hp::Tensors upload(const HpTensor* table, size_t count, const uint8_t* weights, size_t bytes) {
    TORCH_CHECK(table && count && weights && bytes && bytes <= INT64_MAX, "Invalid weight buffer");
    // A single blocking upload ends the borrow of the Rust buffer. All
    // parameters are views into the resulting 64-byte aligned CUDA storage.
    auto storage = at::from_blob(const_cast<uint8_t*>(weights), {static_cast<int64_t>(bytes)},
                                 at::TensorOptions().dtype(at::kByte)).to(at::kCUDA);
    hp::Tensors tensors;
    size_t end = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& t = table[i];
        TORCH_CHECK(t.name && *t.name && t.shape && t.rank > 0 && t.rank <= 3 &&
                    t.offset >= end && t.offset % 64 == 0 && t.offset <= bytes &&
                    t.nbytes <= bytes - t.offset && t.nbytes % sizeof(float) == 0, "Invalid tensor descriptor");
        auto shape = at::IntArrayRef(t.shape, t.rank);
        for (auto d : shape) TORCH_CHECK(d >= 0, "Invalid dimension for ", t.name);
        auto value = storage.narrow(0, t.offset, t.nbytes).view(at::kFloat).view(shape);
        TORCH_CHECK(tensors.emplace(t.name, value).second, "Duplicate weight: ", t.name);
        end = t.offset + t.nbytes;
    }
    TORCH_CHECK(end == bytes, "Unexpected trailing weights");
    return tensors;
}

int infer(HpModel* m, const HpBatch* input, hp::Op op, char** error) noexcept {
    return checked(error, [&] {
        TORCH_CHECK(m && input, "Expected model and input");
        c10::cuda::CUDAGuard guard(m->engine.streams.compute_stream.device_index());
        HpBatch validated = *input;
        validated.flags = 0;
        HpPending pending(*m, validated, op, false);
        pending.run.launch(false);
        while (!pending.run.poll(true, m->engine.stats)) {}
    });
}

}  // namespace

extern "C" {

int hp_engine_create(int32_t device, HpEngine** out, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(out, "Missing engine output");
        *out = nullptr;
        TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "Invalid CUDA device ", device);
        at::set_num_threads(1);
        auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        at::globalContext().lazyInitDevice(at::kCUDA);
        // Prime the generator registered by CUDAGraph. This direct torch_cuda
        // reference also keeps MSVC from dropping its hooks in engine-only binaries.
        at::cuda::detail::getDefaultCUDAGenerator(index);
        *out = new HpEngine{{c10::cuda::getStreamFromPool(false, index),
                             c10::cuda::getStreamFromPool(false, index),
                             c10::cuda::getStreamFromPool(false, index)}};
    });
}

int hp_model_load(HpEngine* engine, const HpConfig* cfg, const HpTensor* table, size_t count,
                  const uint8_t* weights, size_t bytes, HpModel** out, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(out, "Missing model output");
        *out = nullptr;
        TORCH_CHECK(engine && cfg && cfg->vocab_size > 0 && cfg->vocab_size <= INT32_MAX, "Invalid model config");
        c10::cuda::CUDAStreamGuard guard(engine->streams.compute_stream);
        auto tensors = upload(table, count, weights, bytes);
        TORCH_CHECK(tensors.at("card_delta.weight").size(0) == cfg->vocab_size + 1,
                    "Embedding size does not match vocabulary");
        hp::Config config{cfg->n_heads, cfg->state_layers, cfg->max_comp, cfg->unknown_card_id_start,
                          cfg->delta_arch, cfg->history_layers};
        *out = new HpModel{*engine, *cfg, hp::Model(std::move(tensors), config), {}};
        ++engine->generations;
    });
}

int hp_model_release(HpModel* model, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(model, "Expected model");
        auto& engine = model->engine;
        c10::cuda::CUDAStreamGuard guard(engine.streams.compute_stream);
        engine.streams.synchronize();
        engine.events.clear();
        delete model;
        --engine.generations;
        engine.buffers.clear();
        c10::cuda::CUDACachingAllocator::emptyCache();
    });
}

int hp_engine_release(HpEngine* engine, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(engine && !engine->generations, "Expected engine with no live models");
        c10::cuda::CUDAStreamGuard guard(engine->streams.compute_stream);
        engine->streams.synchronize();
        engine->events.clear();
        engine->buffers.clear();
        delete engine;
        c10::cuda::CUDACachingAllocator::emptyCache();
    });
}

int hp_infer_policy_value(HpModel* m, const HpBatch* b, char** e) { return infer(m, b, hp::Op::Policy, e); }
int hp_infer_value(HpModel* m, const HpBatch* b, char** e) { return infer(m, b, hp::Op::Value, e); }
int hp_infer_delta(HpModel* m, const HpBatch* b, char** e) { return infer(m, b, hp::Op::Delta, e); }
int hp_infer_clock(HpModel* m, const HpBatch* b, char** e) { return infer(m, b, hp::Op::Clock, e); }

int hp_prepare(HpModel* model, const HpBatch* input, int32_t op, int32_t eager,
               HpPrepared** out, char** error) {
    return checked(error, [&] {
        TORCH_CHECK(out, "Missing preparation output");
        *out = nullptr;
        TORCH_CHECK(model && input && op >= 0 && op <= static_cast<int>(hp::Op::Clock),
                    "Invalid native submission");
        *out = new HpPrepared{std::make_unique<HpPending>(*model, *input, static_cast<hp::Op>(op), eager != 0)};
    });
}

int hp_launch(HpPrepared* prepared, int32_t overlap_streams, HpPending** out, char** error) {
    std::unique_ptr<HpPrepared> owner(prepared);
    return checked(error, [&] {
        TORCH_CHECK(out, "Missing submission output");
        *out = nullptr;
        TORCH_CHECK(owner, "Expected prepared submission");
        owner->pending->run.launch(overlap_streams != 0);
        *out = owner->pending.release();
    });
}

int hp_prepared_release(HpPrepared* prepared, char** error) {
    return checked(error, [&] {
        TORCH_CHECK(prepared, "Expected prepared submission");
        delete prepared;
    });
}

int hp_poll(HpPending* pending, int32_t* ready, HpStats* stats, char** error) {
    return checked(error, [&] {
        TORCH_CHECK(pending && ready && stats, "Invalid poll");
        *ready = pending->run.poll(false, pending->engine.stats);
        if (*ready) *stats = pending->run.stats;
    });
}

int hp_wait(HpPending* pending, HpStats* stats, char** error) {
    return checked(error, [&] {
        TORCH_CHECK(pending && stats, "Invalid wait");
        c10::cuda::CUDAGuard guard(pending->engine.streams.compute_stream.device_index());
        while (!pending->run.poll(true, pending->engine.stats)) {}
        *stats = pending->run.stats;
    });
}

int hp_pending_release(HpPending* pending, char** error) {
    return checked(error, [&] {
        TORCH_CHECK(pending, "Expected pending submission");
        delete pending;
    });
}

int hp_reset_stats(HpEngine* engine, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(engine, "Expected engine");
        engine->stats = {};
    });
}

int hp_get_stats(HpEngine* engine, HpStats* out, char** error) {
    return serialized(error, [&] {
        TORCH_CHECK(engine && out, "Expected engine and stats output");
        auto memory = c10::cuda::CUDACachingAllocator::getDeviceStats(engine->streams.compute_stream.device_index());
        *out = engine->stats;
        out->cuda_allocated = memory.allocated_bytes[0].current;
        out->cuda_reserved = memory.reserved_bytes[0].current;
    });
}

void hp_free_string(char* error) { std::free(error); }

}  // extern "C"
