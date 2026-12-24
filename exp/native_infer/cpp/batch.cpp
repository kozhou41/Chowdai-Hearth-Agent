#include "batch.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace hp {
namespace {

// FFI callers may pass an unaligned byte slice.
template<class T = int32_t>
T word(const uint8_t* data, int index) {
    T value;
    std::memcpy(&value, data + 4 * index, 4);
    return value;
}

void validate(const Row& row, int64_t vocab) {
    for (int i = 0; i < TokenMask; ++i) {
        const auto& col = schema[i];
        const int size = row.lengths[col.axis] * col.tail;
        auto p = row.data[i];
        if (col.kind == Kind::Float) {
            for (int j = 0; j < size; ++j)
                if (!std::isfinite(word<float>(p, j)))
                    throw std::invalid_argument(std::string("Nonfinite feature: ") + col.name);
        } else if (i == EventMeta) {
            constexpr uint32_t limits[] = {16, 2, 7, 16, 64};
            for (int j = 0; j < size; ++j)
                if (word<uint32_t>(p, j) >= limits[j % 5])
                    throw std::invalid_argument("Invalid history metadata");
        } else if (i == Info) {
            for (int j = 0; j < size; j += 5) {
                if (word(p, j) < 0 || word(p, j) >= 12 ||
                    std::max(word(p, j + 1), word(p, j + 2)) > row.lengths[Token])
                    throw std::invalid_argument("Invalid action type or entity pointer");
            }
        } else {
            auto limit = i == Zone ? 9 : i == Slot ? 256 : i == Roles ? 8 : vocab + 1;
            for (int j = 0; j < size; ++j)
                if (word(p, j) < 0 || word(p, j) >= limit)
                    throw std::invalid_argument(std::string("Invalid index: ") + col.name);
        }
    }
}

bool same(const Row& r, Field field, int a, int b) {
    auto col = schema[field];
    auto data = r.data[field];
    for (int i = 0; i < col.tail; ++i) {
        int x = a * col.tail + i, y = b * col.tail + i;
        if (col.kind == Kind::Float ? word<float>(data, x) != word<float>(data, y)
                                    : word(data, x) != word(data, y)) return false;
    }
    return true;
}

bool equivalent(const Row& r, int a, int b, bool fp16) {
    if (!same(r, ActionIds, a, b) || !same(r, Flags, a, b)) return false;
    if (!fp16) return same(r, Info, a, b);
    auto info = r.data[Info];
    for (int j : {0, 3, 4})
        if (word(info, 5 * a + j) != word(info, 5 * b + j)) return false;
    for (int j : {1, 2}) {
        int x = word(info, 5 * a + j), y = word(info, 5 * b + j);
        if ((x > 0) != (y > 0)) return false;
        if (x != y && x > 0)
            for (Field f : {TokenIds, Zone, Slot, Attrs, ComponentIds, Roles})
                if (!same(r, f, x - 1, y - 1)) return false;
    }
    return true;
}

int capacity(int n) {
    constexpr int sizes[] = {4, 16, 32, 64, 128, 256, 512, 1024};
    return *std::lower_bound(std::begin(sizes), std::end(sizes), n);
}

}  // namespace

Batch::Batch(Op op, const HpBatch& input, const HpConfig& config, bool eager)
    : op(op), history(config.history_layers != 0) {
    if (!input.data || !input.output || !input.rows || input.rows > 1024 ||
        (history && !eager) || (input.flags & ~(HP_BATCH_TRUSTED_VALIDATED | HP_BATCH_PAIRED_TOKENS)) ||
        input.precision < 0 || input.precision > (eager ? 0 : 2) ||
        !std::isfinite(input.margin) || input.margin < 0)
        throw std::invalid_argument("Invalid batch descriptor");
    n = static_cast<int>(input.rows);
    empty_pair = paired(op) && !(input.flags & HP_BATCH_PAIRED_TOKENS);
    rows.resize(paired(op) ? 2 * n : n);
    stride = op == Op::Policy ? 65 : op == Op::Clock ? 8 : op == Op::Delta ? 2 : 1;
    constexpr int frame = 64 << 20;
    constexpr uint32_t limits[] = {frame / 8, frame / 8, 32767, frame / 34};
    auto bytes = std::span(input.data, input.nbytes);
    auto take = [&](size_t count) {
        if (count > bytes.size()) throw std::invalid_argument("Truncated batch");
        auto data = bytes.data();
        bytes = bytes.subspan(count);
        return data;
    };
    for (auto& r : rows) {
        auto lengths = take(16);
        for (int i = 0; i < 4; ++i) {
            auto width = word<uint32_t>(lengths, i);
            if (width > (eager ? limits[i] : 64) || (i == Action && op != Op::Policy && width))
                throw std::invalid_argument("Unsupported state width");
            r.lengths[i] = static_cast<int>(width);
        }
        stride = std::max(stride, 1 + r.lengths[Action]);
        if (r.lengths[Token]) empty_pair = false;
        for (int i = 0; i < (history ? TokenMask : EventSrc); ++i) {
            if (i == EventSrc) {
                auto count = word<uint32_t>(take(4), 0);
                if (count > 256 || count > config.max_events)
                    throw std::invalid_argument("Invalid event count");
                r.lengths[Event] = static_cast<int>(count);
            }
            r.data[i] = take(4 * schema[i].tail * r.lengths[schema[i].axis]);
        }
        if (!(input.flags & HP_BATCH_TRUSTED_VALIDATED)) validate(r, config.vocab_size);
    }
    if (!bytes.empty()) throw std::invalid_argument("Trailing batch data");
    if (input.output_len != input.rows * stride) throw std::invalid_argument("Invalid output stride");
}

Job Batch::eager_job() const {
    Job job{{n, 0, 0, 0}, std::vector<int>(n)};
    std::iota(job.indices.begin(), job.indices.end(), 0);
    auto& shape = job.shape;
    if (paired(op) && !empty_pair) shape.tokens = 1;
    for (const auto& row : rows) {
        const auto& len = row.lengths;
        shape.cards = std::max({shape.cards, len[Deck], len[Played]});
        shape.tokens = std::max(shape.tokens, len[Token]);
        shape.actions = std::max(shape.actions, len[Action]);
        if (history) shape.events = std::max(shape.events, len[Event]);
    }
    return job;
}

void Row::pack(Field field, uint8_t* dest, size_t stride) const {
    auto col = schema[field];
    int count = lengths[col.axis] * col.tail;
    size_t used = count;
    if (col.kind == Kind::Mask) {
        std::memset(dest, 1, count);
    } else if (col.kind == Kind::Float) {
        used *= sizeof(float);
        std::memcpy(dest, data[field], used);
    } else {
        used *= sizeof(int64_t);
        const auto* __restrict src = data[field];
        auto* __restrict ids = reinterpret_cast<int64_t*>(dest);
        // The HPB1 payload need not be aligned. Widen signed pointers too.
        for (int i = 0; i < count; ++i) {
            int32_t value;
            std::memcpy(&value, src + sizeof(value) * i, sizeof(value));
            ids[i] = value;
        }
    }
    if (used < stride) std::memset(dest + used, 0, stride - used);
}

bool Row::tie(const float* logits, double margin, bool fp16) const {
    if (lengths[Action] < 2) return false;
    auto top = std::max_element(logits, logits + lengths[Action]) - logits;
    double best = logits[top];
    if (!fp16) {
        int exponent;
        std::frexp(best, &exponent);
        margin = std::max(.01, std::ldexp(1., exponent - 7));
    }
    for (int i = 0; i < lengths[Action]; ++i) {
        if (i == top || logits[i] < best - margin) continue;
        if ((!fp16 && logits[i] != best) || !equivalent(*this, i, static_cast<int>(top), fp16))
            return true;
    }
    return false;
}

std::vector<Job> Batch::partitions() const {
    // Same ordered plan search and cost model as _padded_partitions. Delta
    // pairs stay together, using the wider tier of their two states.
    constexpr int tokens[] = {24, 32, 44, 64}, actions[] = {16, 16, 32, 64};
    constexpr double ms[] = {3.46, 4.29, 6.20, 10.77};
    int counts[4]{}, last = 0;
    std::vector<int> tiers(n);
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& t = tiers[i % n];
        auto& len = rows[i].lengths;
        if (std::max(len[Deck], len[Played]) > 32) t = 3;
        while (tokens[t] < len[Token] || actions[t] < len[Action]) ++t;
        last = std::max(last, t);
    }
    for (int t : tiers) ++counts[t];
    std::vector<int> best;
    double minimum = std::numeric_limits<double>::infinity();
    auto consider = [&](std::vector<int> plan) {
        double cost = 0;
        int lo = 0;
        for (int hi : plan) {
            int size = 0;
            while (lo <= hi) size += counts[lo++];
            cost += capacity(size) * ms[hi] / 512 + .375;
        }
        if (cost < minimum) { minimum = cost; best = std::move(plan); }
    };
    consider({last});
    for (int i = 0; n > 16 && i < last; ++i) {
        if (!counts[i]) continue;
        consider({i, last});
        for (int j = i + 1; j < last; ++j)
            if (counts[j]) consider({i, j, last});
    }
    std::vector<Job> jobs;
    int lo = 0;
    for (int hi : best) {
        auto& job = jobs.emplace_back();
        for (int i = 0; i < n; ++i)
            if (tiers[i] >= lo && tiers[i] <= hi) job.indices.push_back(i);
        job.shape = {capacity(static_cast<int>(job.indices.size())), hi == 3 ? 64 : 32,
                     empty_pair ? 0 : tokens[hi], op == Op::Policy ? actions[hi] : 0};
        lo = hi + 1;
    }
    return jobs;
}

Shape Batch::retry_shape(std::span<const int> indices) const {
    constexpr int tokens[] = {36, 48, 64}, actions[] = {16, 32, 64};
    int tier = 0, cards = 32;
    for (int i : indices) {
        for (int j = i; j < static_cast<int>(rows.size()); j += n) {
            auto& len = rows[j].lengths;
            if (std::max(len[Deck], len[Played]) > 32) cards = 64;
            while (tokens[tier] < len[Token] || actions[tier] < len[Action]) ++tier;
        }
    }
    return {capacity(static_cast<int>(indices.size())), cards, empty_pair ? 0 : tokens[tier],
            op == Op::Policy ? actions[tier] : 0};
}

}  // namespace hp
