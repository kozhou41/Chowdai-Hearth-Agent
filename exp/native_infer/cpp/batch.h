#pragma once
#include "engine.h"
#include <array>
#include <span>
#include <vector>

namespace hp {

enum class Op { Policy, Value, Delta, Clock };
inline bool paired(Op op) { return op == Op::Delta || op == Op::Clock; }
enum Axis { Deck, Played, Token, Action, Event, State };
enum Field { Dense, DeckIds, DeckCounts, PlayedIds, PlayedCounts, TokenIds, Zone, Slot,
             Info, ActionIds, Flags, Attrs, ComponentIds, Roles, EventSrc, EventTgt,
             EventMeta, EventDelta, TokenMask, ActionMask, EventMask, Fields };
enum class Kind { Integer, Float, Mask };

struct Column {
    const char* name;
    Axis axis;
    int tail;
    Kind kind;
};

// HPB1 stores the first 14 columns as unpadded int32/float32. History models
// append an event count and the next four columns. Masks derive from lengths.
inline constexpr Column schema[Fields] = {
    {"dense", State, 128, Kind::Float},
    {"deck", Deck, 1, Kind::Integer}, {"deck_counts", Deck, 1, Kind::Float},
    {"played", Played, 1, Kind::Integer}, {"played_counts", Played, 1, Kind::Float},
    {"tok_ids", Token, 1, Kind::Integer}, {"tok_zone", Token, 1, Kind::Integer},
    {"tok_slot", Token, 1, Kind::Integer}, {"act_info", Action, 5, Kind::Integer},
    {"act_ids", Action, 2, Kind::Integer}, {"act_flags", Action, 4, Kind::Float},
    {"tok_attrs", Token, 44, Kind::Float}, {"tok_comp_ids", Token, 6, Kind::Integer},
    {"tok_comp_roles", Token, 6, Kind::Integer},
    {"ev_src", Event, 1, Kind::Integer}, {"ev_tgt", Event, 1, Kind::Integer},
    {"ev_meta", Event, 5, Kind::Integer}, {"ev_delta", Event, 6, Kind::Float},
    {"tok_mask", Token, 1, Kind::Mask}, {"act_mask", Action, 1, Kind::Mask},
    {"ev_mask", Event, 1, Kind::Mask},
};

struct Row {
    std::array<int, 6> lengths{0, 0, 0, 0, 0, 1};
    std::array<const uint8_t*, TokenMask> data{};
    void pack(Field field, uint8_t* dest, size_t stride) const;
    bool tie(const float* logits, double margin, bool fp16) const;
};

struct Shape {
    int batch, cards, tokens, actions, events = -1;
    auto operator<=>(const Shape&) const = default;
};
struct Job {
    Shape shape;
    std::vector<int> indices;
};

struct Batch {
    Op op;
    int n;
    std::vector<Row> rows;

    Batch(Op op, const HpBatch& input, const HpConfig& config, bool eager);
    std::vector<Job> partitions() const;
    Job eager_job() const;
    Shape retry_shape(std::span<const int> indices) const;
    int stride;
    bool history, empty_pair;
};

}  // namespace hp
