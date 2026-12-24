#pragma once

#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace hp {

using Tensors = std::unordered_map<std::string, at::Tensor>;
enum class Precision : int { FP32 = 0, FP16 = 1, BF16 = 2 };

struct Config {
    int64_t n_heads, state_layers, max_comp;
    int64_t unknown_card_id_start;  // zero disables the remap
    int64_t delta_arch;             // zero means no advantage head
    int64_t history_layers;         // zero bypasses the history encoder
};

class Model {
public:
    Model(Tensors weights, Config config);
    ~Model();
    Model(Model&&) noexcept;
    void prepare(Precision precision);
    // Delta takes [roots, eots] along dim 0. Output columns are value, then logits or delta.
    at::Tensor forward(const Tensors& batch, Precision precision, bool delta, bool clock);

private:
    struct Serving;
    std::array<std::unique_ptr<Serving>, 3> serving_;
};

}  // namespace hp
