"""CPU bitwise oracles using the public single-row and wire packing APIs."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from . import train_autonet_value as v


CPU = torch.device("cpu")
CFG = replace(v.DEFAULT_CONFIG, d_model=16, emb_dim=16, n_heads=4, ffn_dim=32, history_layers=1,
              state_layers=1, policy_hidden=16, value_hidden=16, max_events=2, comp_role_vocab=9)
VOCAB = {c: i for i, c in enumerate(("A", "B", "COMP", "EVENT", "TAG_394", "TAG_406"), 1)}


def reference(data, indices, cfg=None, lut=None):
    cfg = cfg or data.config
    rows = []
    for i in indices:
        row = data.row(i, cfg)
        if lut is not None:
            for key in v.CARD_FIELDS:
                row[key] = lut[row[key]]
        rows.append(row)
    return v.auto.pack_states(rows, CPU, config=cfg) | v.auto.pack_history(rows, CPU)


def exact(actual, expected):
    assert list(actual) == list(expected)
    for key, x in actual.items():
        y = expected[key]
        assert (x.dtype, x.shape, x.device) == (y.dtype, y.shape, y.device), key
        assert x.detach().numpy().tobytes() == y.detach().numpy().tobytes(), key


def write_games(path, games):
    path.write_text("".join(json.dumps(g) + "\n" for g in games), encoding="utf-8")


def examples():
    def state(n):
        tokens = [dict(CardId=c, Zone=z, Slot=i, Attrs=[i / 7.] * 44,
                       CompIds=["COMP", "B"], CompRoles=[8, 1])
                  for i, (c, z) in enumerate([("A", 3), ("TAG_394", 7), ("TAG_406", 6)][:n])]
        return dict(Turn=1, Dense128=[n, -0.] + [.125] * 126, Tokens=tokens,
                    OwnDeck=[dict(Id="B", Count=2)] if n else [],
                    OppPlayed=[dict(Id="A", Count=1)] if n > 2 else [])

    events = [dict(EventType=i % 7, IsOwn=i % 2, TargetSide=0, TurnStep=i, Turn=1,
                   SourceCardId="B", TargetCardId="EVENT", Delta6=[i / 13.] * 6) for i in range(9)]
    games, pairs = [], []
    for i, history in enumerate((events, [])):
        seat = i + 1
        games.append(dict(Seed=21+i, Seat=seat, Primary="a", Opponent="b", Winner=1, Turns=4,
                          EventsSeat1=history, EventsSeat2=history,
                          EotSamples=[dict(Seat=seat, EventCursor=len(history), State=state(3))],
                          Turn0Samples=[dict(Seat=seat, State=state(0))],
                          Steps=[dict(Seat=seat, EventCursor=min(j, len(history)), TurnStep=0, State=state(j))
                                 for j in (1, 2)]))
        pairs.append(dict(Seed=201+i, ValidWorlds=8, MeanWinA=.75, MeanWinB=.25,
                          EotStateA=state(3), EotStateB=state(1-i),
                          EotEventsA=events, EotEventsB=history[:1]))
    return games, pairs


@pytest.fixture
def inputs(tmp_path):
    games, pairs = examples()
    source, mw = tmp_path / "anchor.jsonl", tmp_path / "pairs.jsonl"
    write_games(source, games)
    write_games(mw, pairs)
    a = SimpleNamespace(forbid_seeds=v.FORBID, sot_weight=.5, max_games=0,
                        mw_train_pairs=[mw], mw_train_weights=[.75], batch_size=3, mw_batch_size=1,
                        teacher_ckpts=[tmp_path / "a.pt", tmp_path / "b.pt"], teacher_weights=[.25, .75],
                        distill_temp=2., mw_distill_weight=.5)
    semantic = np.zeros((len(VOCAB) + 1, CFG.sem_dim), np.float32)
    meta = dict(inputs=[str(source)], excluded=set())
    train = v.parse_datasets(a, CFG, [source], fixed_vocab=VOCAB, fixed_semantic=semantic, train_only=True)
    data = v.load_mw_pairs([mw], VOCAB, CFG, a.forbid_seeds, weights=a.mw_train_weights)
    return train, data, a, semantic, meta


def test_ragged_ram_mmap_and_remap(inputs, tmp_path, monkeypatch):
    train, pairs, *_ = inputs
    train.save(tmp_path, "train")
    warm = v.ValueDataset.load(tmp_path, "train", CFG, train.seeds)
    ids = [5, 1, 4, 0, 2, 0, 3, 6]
    exact(warm.batch(ids, CPU), reference(train, ids))
    for data in (train, warm):
        if data is not train:
            assert not data.states.arrays["tok_comp_roles"].flags.writeable
        for lut in (None, np.array([0, 4, 3, 0, 2, 1, 0], np.int32)):
            data.vocab_lut = lut
            for ids in ([1], [0], [5, 1, 4, 0, 2, 0, 3, 6], [0, 0, 0]):
                expected = reference(data, ids)
                with monkeypatch.context() as m:
                    m.setattr(data, "row", lambda *_: pytest.fail("per-row gather"))
                    exact(data.batch(np.array(ids, np.int32), CPU), expected)
                    exact(data.batch(iter(ids), CPU), expected)
                exact(data.batch(ids, CPU), reference(data, ids))
    for ids in ([1, 0, 1], [0], [1]):
        rows = [2 * i + side for i in ids for side in (0, 1)]
        exact(pairs.batch(ids, CPU), reference(pairs, rows))
    for data in (train, pairs):
        for ids in ([], [len(data)], [0.5], [0, len(data) + 1], [-1], [[1], [0, 1]]):
            rows = ids if data is train else (2 * i + j for i in ids for j in (0, 1))
            with pytest.raises((IndexError, TypeError, ValueError)) as error:
                reference(data, rows)
            with pytest.raises(type(error.value)) as actual:
                data.batch(ids, CPU)
            assert str(actual.value) == str(error.value)


def test_teacher_windows_and_gradients(inputs, tmp_path):
    train, pairs, *_ = inputs
    train.save(tmp_path, "train")
    warm = v.ValueDataset.load(tmp_path, "train", CFG, train.seeds)
    warm.vocab_lut = np.array([0, 3, 2, 0, 4, 1, 5], np.int32)
    lut = np.array([0, 4, 0, 1, 3, 2, 0], np.int32)
    cfg = replace(CFG, comp_role_vocab=8, max_events=1)
    model = v.auto.AutoStoneNet(len(VOCAB) + 1, cfg).train()

    def backward(batch):
        torch.random.default_generator.manual_seed(47)
        model.zero_grad(set_to_none=True)
        logits = model(batch, return_aux=False)["value_logit"]
        loss = logits.square().mean()
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        assert grads
        return dict(logits=logits, loss=loss, **grads)

    for data, ids, remap in ((warm, [4, 0, 2, 0], lut[warm.vocab_lut]), (pairs, [2, 0, 1, 0], lut)):
        old = reference(data, ids, cfg, lut)
        batch = v._packed_batch(data, np.asarray(ids), CPU, cfg, remap)
        exact(batch, old)
        exact(backward(batch), backward(old))
        assert data.row(0)["tok_comp_roles"][0, 0] == 8


def test_reuse_matches_uncached_row_ensemble(inputs, monkeypatch, tmp_path):
    train, pairs, a, sem, meta = inputs
    train.save(tmp_path, "train")
    train = v.ValueDataset.load(tmp_path, "train", CFG, train.seeds)
    train.vocab_lut = np.array([0, 3, 2, 0, 4, 1, 5], np.int32)
    cfg = replace(CFG, eot_mask_version=2, max_events=7)
    configs = [cfg, replace(cfg, max_events=3, comp_role_vocab=8), replace(CFG, max_events=1)]
    a.teacher_ckpts.append(tmp_path / "c.pt")
    a.teacher_weights = [.125, .625, .25]
    teachers = []
    expected = [torch.zeros(n, dtype=torch.float64) for n in (len(train), 2 * len(pairs))]
    for i, tc in enumerate(configs):
        cards = list(VOCAB)[::-1][i:]
        tv = {c: j for j, c in enumerate(cards, 1)}
        model = v.auto.AutoStoneNet(len(tv) + 1, tc).eval()
        teachers.append((model, tv))
        lut = np.array([0] + [tv.get(c, 0) for c in VOCAB], np.int32)
        for data, total, size in zip((train, pairs), expected, (a.batch_size, 2 * a.mw_batch_size)):
            encoded = v.teacher_dataset(data, tc, VOCAB, sem, meta, a)
            for start in range(0, len(total), size):
                dest = total[start:start + size]
                batch = reference(encoded, range(start, start + len(dest)), tc, lut)
                with torch.inference_mode():
                    logits = model(batch, return_aux=False)["value_logit"]
                    dest.add_(logits.flatten().double(), alpha=a.teacher_weights[i])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(v.auto, "load_checkpoint", lambda p, _: teachers[a.teacher_ckpts.index(p)])
    with patch.object(v, "parse_datasets", wraps=v.parse_datasets) as anchors, \
            patch.object(v, "load_mw_pairs", wraps=v.load_mw_pairs) as worlds:
        for call in (1, 2):
            results = v.precompute_teachers(a, VOCAB, train, pairs, CPU, sem, meta)
            assert anchors.call_count == worlds.call_count == call
            for got, total, shape in zip(results, expected, ((len(train),), (len(pairs), 2))):
                assert got.shape == shape
                want = (total / a.distill_temp).sigmoid().float().numpy().reshape(shape)
                assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


def test_reuse_cannot_restore_discarded_inputs(inputs):
    train, pairs, a, sem, meta = inputs
    reuse = {}

    def encode(data, **kwargs):
        return v.teacher_dataset(data, replace(CFG, **kwargs), VOCAB, sem, meta, a, reuse=reuse)

    for data in (train, pairs):
        narrow = encode(data, eot_mask_version=2, max_events=1, comp_role_vocab=8)
        restored = encode(data, eot_mask_version=2, max_events=1)
        assert restored is not narrow
        wide = encode(data, eot_mask_version=2, max_events=6)
        assert (wide is restored) == (data is train)
        assert wide is not narrow
        assert encode(data, eot_mask_version=2, max_events=2) is wide
        assert encode(data, eot_mask_version=1) is not wide
        assert len(reuse) <= 2
    path = Path(meta["inputs"][0])
    games, worlds = examples()
    games[0]["EotSamples"][0]["State"]["Dense128"][0] = 123.5
    write_games(path, games)
    assert encode(train, eot_mask_version=1).row(0)["dense"][0] == 123.5
    write_games(a.mw_train_pairs[0], worlds[:1])
    with pytest.raises(ValueError, match="Training data changed"):
        encode(pairs, eot_mask_version=1)
    a.mw_train_pairs[0].unlink()
    with pytest.raises(FileNotFoundError):
        encode(pairs, eot_mask_version=1)
    path.unlink()
    with pytest.raises(ValueError, match="original training JSONLs"):
        encode(train, eot_mask_version=1)
