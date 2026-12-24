#include "model.h"

#include <ATen/ATen.h>
#include <algorithm>
#include <limits>

namespace hp {
namespace {

using at::Tensor;
using std::string;

// Limit temporary embedding and policy activations to the largest graph
// footprint. Full TCP frames can contain millions of cards or actions.
constexpr int64_t max_projection_rows = 1024 * 64;

// As in _ServingLookup, probe the cuBLAS reduction order once per flattened
// BF16 projection size during warmup. FP16 and FP32 always use the base table.
struct Lookup {
    Tensor base, alternate;
    std::unordered_map<int64_t, Tensor> by_size;

    template<class Project>
    Tensor select(int64_t size, Project project) {
        if (size < 32) return {};
        auto candidate = at::empty_like(base);
        auto offsets = at::arange(size, base.options().dtype(at::kLong));
        for (int64_t i = 0; i < base.size(0); i += size) {
            auto indices = (offsets + i).clamp_max_(base.size(0) - 1);
            auto n = std::min(size, base.size(0) - i);
            candidate.narrow(0, i, n).copy_(project(indices).narrow(0, 0, n));
        }
        auto matches = [&](const Tensor& table) {
            return at::equal(candidate.view(at::kByte), table.view(at::kByte));
        };
        if (matches(base)) return base;
        if (!alternate.defined()) alternate = candidate;
        // A third reduction order falls back to the original projection.
        return matches(alternate) ? alternate : Tensor{};
    }

    template<class Project>
    Tensor get(const Tensor& indices, bool check_order, Project project) {
        if (!check_order) return at::embedding(base, indices);
        auto it = by_size.find(indices.numel());
        if (it == by_size.end()) {
            auto table = select(indices.numel(), project);
            it = by_size.emplace(indices.numel(), table).first;
        }
        return it->second.defined() ? at::embedding(it->second, indices) : project(indices);
    }
};

}  // namespace

struct Model::Serving {
    Config cfg;
    Tensors w;
    bool check_order;
    Lookup cards, components, fallback;

    // Keep the master parameters immutable. Convert only the linear maps
    // subject to CUDA autocast, once per precision outside graph capture.
    Serving(const Tensors& master, Config config, at::ScalarType dtype)
        : cfg(config), check_order(dtype == at::kBFloat16) {
        auto weight = [&](const string& key) -> const Tensor& {
            auto it = master.find(key);
            TORCH_CHECK(it != master.end(), "Missing weight: ", key);
            const auto& t = it->second;
            TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(),
                        "Expected contiguous CUDA FP32 weight: ", key);
            return t;
        };
        auto param = [&](const string& key, at::IntArrayRef shape, bool reduced = false) {
            const auto& t = weight(key);
            TORCH_CHECK(t.sizes() == shape, "Invalid shape for ", key, ": ", t.sizes(), " vs ", shape);
            w.emplace(key, reduced ? t.to(dtype) : t);
        };
        auto linear = [&](const string& name, int64_t in, int64_t out, bool reduced = true) {
            param(name + ".weight", {out, in}, reduced);
            param(name + ".bias", {out}, reduced);
        };
        auto norm = [&](const string& name, int64_t width) {
            param(name + ".weight", {width});
            param(name + ".bias", {width});
        };

        auto count = weight("card_delta.weight").size(0);
        auto e = weight("card_delta.weight").size(1);
        auto d = weight("state_norm.weight").size(0);
        auto p = weight("pol_act.weight").size(0);
        auto v = weight("value_head.2.weight").size(0);
        auto f = weight("state_blocks.0.ffn.0.weight").size(0);
        auto sem = weight("sem_emb").size(1);
        TORCH_CHECK(cfg.n_heads > 0 && d % cfg.n_heads == 0 && cfg.state_layers > 0
                    && cfg.max_comp == 6 && cfg.delta_arch >= 0 && cfg.delta_arch <= 2
                    && cfg.unknown_card_id_start >= 0 && cfg.unknown_card_id_start <= count
                    && std::min({count, e, d, p, v, f, sem}) > 0, "Invalid v3 model configuration");

        param("sem_emb", {count, sem});
        linear("sem_proj", sem, e);
        norm("sem_norm", e);
        param("card_delta.weight", {count, e});
        param("comp_role_emb.weight", {8, e});
        linear("comp_proj", e, e);
        param("dense_mean", {128});
        param("dense_std", {128});
        linear("cls_proj", 128 + 2 * e + d, d);
        linear("zone_attr_proj", 44, e, false);
        linear("tok_proj", e, d, false);
        // The fallback table is projected under autocast before tok_proj
        // is wrapped to protect the token residual path.
        w.emplace("fallback.weight", weight("tok_proj.weight").to(dtype));
        w.emplace("fallback.bias", weight("tok_proj.bias").to(dtype));
        param("zone_emb.weight", {9, d});
        param("slot_emb.weight", {256, d});
        param("plan_tokens", {1, weight("plan_tokens").size(1), d});
        auto block = [&](const string& b, bool cross) {
            norm(b + ".attn_norm", d);
            linear(b + ".attn.qkv", d, 3 * d);
            linear(b + ".attn.out", d, d);
            if (cross) {
                norm(b + ".cross_norm", d);
                linear(b + ".cross.qkv", d, d);
                linear(b + ".cross.kv", d, 2 * d);
                linear(b + ".cross.out", d, d);
            }
            norm(b + ".ffn_norm", d);
            linear(b + ".ffn.0", d, f);
            linear(b + ".ffn.3", f, d);
        };
        for (int64_t i = 0; i < cfg.state_layers; ++i)
            block("state_blocks." + std::to_string(i), cfg.history_layers != 0);
        if (cfg.history_layers) {
            param("ev_type_emb.weight", {16, e});
            param("actor_emb.weight", {2, e});
            param("tgt_side_emb.weight", {7, e});
            param("turn_step_emb.weight", {16, e});
            param("turn_emb.weight", {64, e});
            linear("ev_delta_proj", 6, e);
            linear("ev_src_proj", e, e);
            linear("ev_tgt_proj", e, e);
            linear("hist_proj", e, d);
            param("hist_bos", {1, 1, d});
            for (int64_t i = 0; i < cfg.history_layers; ++i)
                block("history_blocks." + std::to_string(i), false);
            norm("history_norm", d);
        }
        norm("state_norm", d);
        linear("pol_act", 18 + 2 * d, p);
        linear("pol_head1", 2 * d + p, p);
        linear("pol_head2", p, 1, false);
        auto head = [&](const string& name, int64_t in, int64_t out) {
            norm(name + ".0", in);
            linear(name + ".2", in, v);
            linear(name + ".5", v, out);
        };
        head("value_head", 2 * d, 3);
        if (master.contains("clock_head.features.0.weight")) {
            head("clock_head.features", 2 * d, v);
            linear("clock_head.goldfish", v, 10);
            linear("clock_head.survival", v, 10);
        }
        if (cfg.delta_arch) head("delta_adv_head", 6 * d, 1);
        if (cfg.delta_arch == 2) {
            norm("delta_xattn.q_norm", d);
            norm("delta_xattn.kv_norm", d);
            for (string attn : {"delta_xattn.fwd_attn", "delta_xattn.bwd_attn"}) {
                linear(attn + ".qkv", d, d);
                linear(attn + ".kv", d, 2 * d);
                linear(attn + ".out", d, d);
            }
            head("delta_xattn.head", 4 * d, 1);
        }
    }

    Tensor linear(const string& name, const Tensor& x) const {
        const auto& mat = w.at(name + ".weight");
        return at::linear(x.to(mat.scalar_type()), mat, w.at(name + ".bias"));
    }

    Tensor norm(const string& name, const Tensor& x) const {
        return at::layer_norm(x.to(at::kFloat), {x.size(-1)}, w.at(name + ".weight"), w.at(name + ".bias"));
    }

    Tensor head(const string& name, const Tensor& x) const {
        auto hidden = linear(name + ".2", norm(name + ".0", x));
        return linear(name + ".5", at::gelu(hidden)).to(at::kFloat);
    }

    Tensor remap(const Tensor& ids) const {
        auto start = cfg.unknown_card_id_start;
        return start ? ids.masked_fill(ids.ge(start), 0) : ids;
    }

    Tensor project_cards(const Tensor& ids) const {
        auto text = at::embedding(w.at("sem_emb"), ids);
        auto card = norm("sem_norm", linear("sem_proj", text)) + at::embedding(w.at("card_delta.weight"), ids);
        return card.masked_fill(ids.eq(0).unsqueeze(-1), 0);
    }

    void prepare() {
        if (cards.base.defined()) return;
        const auto& delta = w.at("card_delta.weight");
        auto ids = at::arange(delta.size(0), delta.options().dtype(at::kLong));
        auto table = project_cards(remap(ids));
        components.base = linear("comp_proj", table.unsqueeze(1) + w.at("comp_role_emb.weight")).flatten(0, 1);
        fallback.base = linear("fallback", table);
        cards.base = table;
    }

    Tensor embed(const Tensor& ids) {
        return cards.get(ids, check_order, [&](const Tensor& i) { return project_cards(remap(i)); });
    }

    Tensor mean_cards(const Tensors& batch, const string& name) {
        auto ids = remap(batch.at(name));
        auto weights = batch.at(name + "_counts") * ids.ne(0);
        auto width = max_projection_rows / ids.size(0);
        auto partial = [&](int64_t start) {
            auto n = std::min(width, ids.size(1) - start);
            return (embed(ids.narrow(1, start, n)) * weights.narrow(1, start, n).unsqueeze(-1)).sum(1);
        };
        auto total = partial(0);
        for (int64_t i = width; i < ids.size(1); i += width) total.add_(partial(i));
        return total / weights.sum(1, true).clamp_min(1);
    }

    Tensor tokens(const Tensors& b) {
        auto ids = remap(b.at("tok_comp_ids"));
        auto mask = ids.ne(0);
        auto comp = components.get(ids * 8 + b.at("tok_comp_roles"), check_order, [&](const Tensor& i) {
            auto role = at::embedding(w.at("comp_role_emb.weight"), i.remainder(8));
            return linear("comp_proj", project_cards(remap(i.floor_divide(8))) + role);
        });
        // CUDA autocast promotes the sum to float, but not the sqrt.
        auto denom = mask.sum(-1, true).clamp_min(1).to(comp.scalar_type()).sqrt();
        auto pooled = comp.masked_fill(mask.logical_not().unsqueeze(-1), 0).sum(-2, false, at::kFloat) / denom;
        auto base = embed(b.at("tok_ids")) + pooled;
        auto tok = linear("tok_proj", base + linear("zone_attr_proj", b.at("tok_attrs")));
        return tok + at::embedding(w.at("zone_emb.weight"), b.at("tok_zone"))
                   + at::embedding(w.at("slot_emb.weight"), b.at("tok_slot"));
    }

    Tensor attention(const string& name, const Tensor& x, const Tensor& mask, const Tensor& memory = {}) const {
        auto heads = [&](const Tensor& t) {
            return t.unflatten(-1, {cfg.n_heads, -1}).transpose(1, 2);
        };
        Tensor q, k, v;
        auto projected = linear(name + ".qkv", x);
        if (memory.defined()) {
            auto kv = linear(name + ".kv", memory).chunk(2, -1);
            q = projected;
            k = kv[0];
            v = kv[1];
        } else {
            auto qkv = projected.chunk(3, -1);
            q = qkv[0];
            k = qkv[1];
            v = qkv[2];
        }
        auto y = mask.defined()
            ? at::scaled_dot_product_attention(heads(q), heads(k), heads(v), mask.unsqueeze(1).unsqueeze(1))
            : at::scaled_dot_product_attention(heads(q), heads(k), heads(v), std::nullopt, 0., true);
        return linear(name + ".out", y.transpose(1, 2).flatten(2));
    }

    Tensor block(const string& b, Tensor state, const Tensor& mask,
                 const Tensor& memory = {}, const Tensor& hist_mask = {}) const {
        state = state + attention(b + ".attn", norm(b + ".attn_norm", state), mask);
        if (memory.defined())
            state = state + attention(b + ".cross", norm(b + ".cross_norm", state), hist_mask, memory);
        auto hidden = linear(b + ".ffn.0", norm(b + ".ffn_norm", state));
        return state + linear(b + ".ffn.3", at::gelu(hidden));
    }

    Tensor encode_history(const Tensors& batch) {
        auto project = [&](const string& name) {
            auto ids = remap(batch.at(name));
            return linear(name + "_proj", embed(ids)).masked_fill(ids.eq(0).unsqueeze(-1), 0);
        };
        const auto& meta = batch.at("ev_meta");
        auto events = project("ev_src") + project("ev_tgt");
        int i = 0;
        for (const char* name : {"ev_type_emb.weight", "actor_emb.weight", "tgt_side_emb.weight",
                                 "turn_step_emb.weight", "turn_emb.weight"})
            events = events + at::embedding(w.at(name), meta.select(-1, i++));
        auto hidden = linear("hist_proj", events + linear("ev_delta_proj", batch.at("ev_delta")));
        auto memory = at::cat({w.at("hist_bos").expand({events.size(0), -1, -1}), hidden}, 1);
        // The wire worker already selected the checkpoint's retained prefix.
        // Causal attention prevents valid queries from seeing right padding.
        for (int64_t j = 0; j < cfg.history_layers; ++j)
            memory = block("history_blocks." + std::to_string(j), memory, {});
        return norm("history_norm", memory);
    }

    std::pair<Tensor, Tensor> encode(const Tensors& batch) {
        auto own = mean_cards(batch, "deck");
        auto played = mean_cards(batch, "played");
        auto dense = (batch.at("dense") - w.at("dense_mean")) / w.at("dense_std");
        const auto& plan = w.at("plan_tokens");
        Tensor memory, hist_mask, history;
        if (cfg.history_layers) {
            memory = encode_history(batch);
            const auto& mask = batch.at("ev_mask");
            hist_mask = at::cat({mask.new_ones({own.size(0), 1}), mask}, 1);
            auto last = mask.sum(1, true).unsqueeze(2).expand({-1, 1, plan.size(2)});
            history = memory.gather(1, last).squeeze(1);
        } else {
            history = own.new_zeros({own.size(0), plan.size(2)});
        }
        auto cls = linear("cls_proj", at::cat({dense, own, played, history}, -1));
        cls = cls + w.at("zone_emb.weight")[0].to(cls.scalar_type());
        auto state = at::cat({cls.unsqueeze(1), tokens(batch), plan.expand({own.size(0), -1, -1})}, 1);
        const auto& valid = batch.at("tok_mask");
        auto mask = at::cat({valid.new_ones({own.size(0), 1}), valid, valid.new_ones({own.size(0), plan.size(1)})}, 1);
        for (int64_t i = 0; i < cfg.state_layers; ++i)
            state = block("state_blocks." + std::to_string(i), state, mask, memory, hist_mask);
        return {norm("state_norm", state), history};
    }

    Tensor policy(const Tensor& state, const Tensors& batch) {
        auto actions = batch.at("act_info").size(1);
        auto width = max_projection_rows / state.size(0);
        if (actions <= width) return policy_block(state, batch);
        std::vector<Tensor> logits;
        Tensors part{{"tok_mask", batch.at("tok_mask")}};
        for (int64_t i = 0; i < actions; i += width) {
            for (const char* field : {"act_info", "act_ids", "act_flags", "act_mask"})
                part[field] = batch.at(field).narrow(1, i, std::min(width, actions - i));
            logits.push_back(policy_block(state, part));
        }
        return at::cat(logits, 1);
    }

    Tensor policy_block(const Tensor& state, const Tensors& batch) {
        const auto& info = batch.at("act_info");
        auto pointer = [&](int64_t col) {
            auto index = info.select(-1, col + 1);
            auto ids = remap(batch.at("act_ids").select(-1, col));
            auto card = fallback.get(ids, check_order, [&](const Tensor& i) {
                return linear("fallback", project_cards(remap(i)));
            });
            auto pos = index.clamp(0, batch.at("tok_mask").size(1)).unsqueeze(-1);
            auto entity = state.gather(1, pos.expand({-1, -1, state.size(2)}));
            return at::where(pos.gt(0), entity, card * ids.ne(0).unsqueeze(-1));
        };
        auto feature = at::cat({at::one_hot(info.select(-1, 0), 12),
                                info.select(-1, 3).unsqueeze(-1) / 7.0,
                                info.select(-1, 4).unsqueeze(-1) / 3.0,
                                batch.at("act_flags")}, -1);
        auto action = linear("pol_act", at::cat({feature, pointer(0), pointer(1)}, -1)).relu();
        auto n = w.at("plan_tokens").size(1);
        auto cls = state.select(1, 0);
        auto summary = n ? state.narrow(1, state.size(1) - n, n).mean(1) : cls;
        auto context = at::cat({cls, summary}, -1).unsqueeze(1).expand({-1, info.size(1), -1});
        auto hidden = linear("pol_head1", at::cat({context, action}, -1)).relu();
        auto logits = linear("pol_head2", hidden).squeeze(-1);
        return logits.masked_fill(batch.at("act_mask").logical_not(), -std::numeric_limits<float>::infinity());
    }

    Tensor pooled_diff(const string& name, const Tensor& query, const Tensor& query_mask,
                       const Tensor& memory, const Tensor& memory_mask) const {
        auto no_keys = memory_mask.any(1, true).logical_not();
        auto safe = memory_mask.clone();
        safe.narrow(1, 0, 1).logical_or_(no_keys);
        auto ctx = attention(name, norm("delta_xattn.q_norm", query), safe, norm("delta_xattn.kv_norm", memory));
        auto diff = query - ctx.masked_fill(no_keys.unsqueeze(-1), 0);
        auto invalid = query_mask.logical_not().unsqueeze(-1);
        auto count = query_mask.sum(1, true);
        auto mean = diff.masked_fill(invalid, 0).sum(1) / count.clamp_min(1);
        auto maximum = diff.masked_fill(invalid, std::numeric_limits<float>::lowest()).amax({1});
        return at::cat({mean, maximum.masked_fill(count.eq(0), 0)}, -1);
    }

    Tensor delta(const Tensor& rep, const Tensor& state, const Tensor& mask) const {
        auto h = rep.chunk(2, 0);
        auto features = at::cat({h[1], h[1] - h[0], h[1] * h[0]}, -1);
        auto base = head("delta_adv_head", features);
        if (cfg.delta_arch == 1 || mask.size(1) == 0) return base;
        auto tok = state.narrow(1, 1, mask.size(1)).chunk(2, 0);
        auto valid = mask.chunk(2, 0);
        auto fwd = pooled_diff("delta_xattn.fwd_attn", tok[1], valid[1], tok[0], valid[0]);
        auto bwd = pooled_diff("delta_xattn.bwd_attn", tok[0], valid[0], tok[1], valid[1]);
        return base + head("delta_xattn.head", at::cat({fwd, bwd}, -1));
    }

    Tensor clock_metrics(const Tensor& rep) const {
        TORCH_CHECK(w.contains("clock_head.goldfish.weight"), "Checkpoint has no clock head");
        auto hidden = at::gelu(head("clock_head.features", rep));
        auto gold = linear("clock_head.goldfish", hidden).to(at::kFloat).softmax(-1);
        auto survival = linear("clock_head.survival", hidden).to(at::kFloat).softmax(-1);
        auto turns = at::arange(10, gold.options());
        auto later = survival.narrow(1, 1, 9).flip({-1}).cumsum(-1).flip({-1});
        return at::stack({(gold * turns).sum(-1), (survival * turns).sum(-1),
                          (gold.narrow(1, 0, 9) * later).sum(-1)}, 1);
    }
};

Model::Model(Tensors weights, Config config) {
    serving_[0] = std::make_unique<Serving>(weights, config, at::kFloat);
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;

void Model::prepare(Precision precision) {
    auto& s = serving_.at(static_cast<size_t>(precision));
    if (!s) {
        auto dtype = precision == Precision::FP16 ? at::kHalf : at::kBFloat16;
        s = std::make_unique<Serving>(serving_[0]->w, serving_[0]->cfg, dtype);
    }
    s->prepare();
}

Tensor Model::forward(const Tensors& batch, Precision precision, bool delta, bool clock) {
    auto& s = serving_.at(static_cast<size_t>(precision));
    TORCH_CHECK(s && s->cards.base.defined(), "Model precision was not prepared");
    TORCH_CHECK(!delta || s->cfg.delta_arch, "Model has no delta head");
    auto [state, history] = s->encode(batch);
    auto cls = state.select(1, 0);
    auto rep = at::cat({cls, history}, -1);
    auto value = s->head("value_head", rep).narrow(1, 0, 1);
    if (delta) {
        auto adv = s->delta(rep, state, batch.at("tok_mask"));
        auto endpoint = value.chunk(2, 0)[1];
        if (clock) {
            auto metrics = s->clock_metrics(rep).chunk(2, 0);
            return at::cat({endpoint, adv, metrics[0], metrics[1]}, 1);
        }
        return at::cat({endpoint, adv}, 1);
    }
    if (batch.contains("act_info") && batch.at("act_info").size(1)) {
        return at::cat({value, s->policy(state, batch)}, 1);
    }
    return value.contiguous();
}

}  // namespace hp
