from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch

from exp.v62 import gpu_server as gpu, goal60_eval as goal
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.tokenizer import V62Tokenizer
from . import train_autonet_value as trainer


auto = trainer.auto
wire = gpu.wire
TINY = replace(trainer.DEFAULT_CONFIG, d_model=16, emb_dim=16, n_heads=4, ffn_dim=32,
               history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16, max_events=2)


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def token(card, zone=3, slot=2, components=()):
    return dict(CardId=card, Zone=zone, Slot=slot, Attrs=[1.] * 44,
                CompIds=list(components), CompRoles=[1] * len(components))


def state(card, *, step=0, value=1.):
    dense = [0.] * 128
    dense[0], dense[76], dense[107] = value, 7., step / 10
    return dict(Turn=1, Dense128=dense, OwnDeck=[dict(Id="B", Count=2)], OppPlayed=[],
                Tokens=[token(card, components=("COMP",)), token("TAG_394", 7), token("TAG_406", 6)])


def game(seed, winner=1, card="A", seat=1):
    events = [dict(EventType=k, IsOwn=True, TargetSide=0, TurnStep=0, Turn=1,
                   SourceCardId="B", TargetCardId="EVENT", Delta6=[0.] * 6) for k in (0, 1, 6)]
    eot = dict(Seat=seat, EventCursor=3, State=state(card, step=3, value=seed % 20))
    opening = dict(Seat=seat, State=state(card, value=2.))
    opening["State"]["Tokens"].pop()  # No zone 6 tokens at Turn0.
    steps = [dict(Seat=seat, EventCursor=1, State=state("SOT"), TurnStep=0),
             dict(Seat=seat, EventCursor=2, State=state("MIDTURN", step=1)),
             dict(Seat=seat, EventCursor=1, State=state("SOT_DENSE"))]
    return dict(Seed=seed, Seat=seat, Primary="deck-a", Opponent="deck-b", Winner=winner, Turns=3,
                EotSamples=[eot], Turn0Samples=[opening], Steps=steps,
                EventsSeat1=events, EventsSeat2=events)


@pytest.mark.parametrize("role_vocab,expected", [(8, 2), (9, 8)])
def test_dataset_and_remap_preserve_checkpoint_role_vocab(role_vocab, expected):
    cfg = replace(TINY, comp_role_vocab=role_vocab)
    example = game(21)
    example["EotSamples"][0]["State"]["Tokens"][0]["CompRoles"] = [8]
    data = trainer.ValueDataset(cfg)
    data.add_game(example, {"A": 1, "B": 2, "COMP": 3}, include_sot=False)
    data.finish()
    assert data.row(0)["tok_comp_roles"][0, 0] == expected
    row = dict(tok_comp_roles=np.array([[8, 7, 9]], dtype=np.uint8), tok_comp_ids=[[3, 0, 0]])
    remapped = gpu.remap_autonet_row(row, np.arange(4), cfg.comp_role_vocab)
    assert remapped["tok_comp_roles"].tolist() == [[expected, 7, 9]]
    assert row["tok_comp_roles"].tolist() == [[8, 7, 9]]


def write_games(path, games):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(json.dumps, games)) + "\n", encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    train_games = [game(21, 1), game(22, 2), game(23, 0), game(21, 1, seat=2)]
    val_games = [game(20, 1, "VALIDATION_ONLY"), game(40, 2)]
    forbidden = [game(lo, card="FORBIDDEN") for lo, _ in trainer.seed_ranges(trainer.FORBID)]
    path = tmp_path / "rollouts/a/data.jsonl"
    write_games(path, train_games + val_games + forbidden)
    write_games(tmp_path / "rollouts/b/copy.jsonl", [train_games[0], val_games[0]])
    write_games(tmp_path / "rollouts/b/ignored.partial.jsonl", [game(25, card="PARTIAL")])
    embeddings = tmp_path / "embeddings.json"
    embeddings.write_text(json.dumps(dict(embeddings={"B": [0.5] * 256, "PUBLIC_ONLY": [0.2] * 256})))
    args = ["--jsonl-dirs", str(tmp_path / "rollouts"), "--jsonl-files", str(path),
            "--embeddings", str(embeddings), "--out-dir", str(tmp_path / "trained"),
            "--device", "cpu", "--no-bf16", "--epochs", "2", "--batch-size", "4", "--sot-weight", ".5"]
    return args, train_games, val_games


def wire_row(game, sample, vocab):
    row = auto.encode_state(sample, vocab, actions=True, config=TINY)
    row.update(auto.encode_events(game[f"EventsSeat{sample['Seat']}"][:sample.get("EventCursor", 0)], vocab))
    fields = auto.state_fields(TINY, False) | auto.EVENT_FIELDS
    for key, (dtype, shape) in fields.items():
        row[key] = np.asarray(row[key], dtype=dtype).reshape(-1, *shape)
    return row


def test_corpus_dedup_masks_vocab_and_sot(corpus):
    args, _, _ = corpus
    a = trainer.parse_args(args)
    train, val, vocab, sem, meta = trainer.load_datasets(a, TINY)
    assert train.seeds == {21, 22, 23} and val.seeds == {20, 40}
    assert meta["games"] == 6 and meta["duplicates"] == 2 and meta["forbidden"] == 8
    assert train.counts() == dict(eot=4, turn0=4, sot=8)
    assert val.counts() == dict(eot=2, turn0=2, sot=4)
    assert train.y[train.kind == trainer.EOT].tolist() == [1., 0., .5, 0.]
    assert sorted(vocab.values()) == list(range(1, len(vocab) + 1)) and "" not in vocab
    assert {"A", "B", "COMP", "EVENT", "SOT", "SOT_DENSE", "MIDTURN", "PUBLIC_ONLY",
            "UNKNOWN", "UNK", "HIDDEN", "?", *auto.GLOBAL_DEAD_COUNTER_TAGS_V3,
            *auto.EOT_DEAD_TURN_TAGS} <= set(vocab)
    assert not {"VALIDATION_ONLY", "FORBIDDEN", "PARTIAL"} & set(vocab)
    np.testing.assert_array_equal(sem[vocab["B"]], np.full(256, .5, np.float32))
    assert not sem[0].any() and not sem[vocab["A"]].any()
    eot = train.row(0)
    assert eot["dense"][76] == eot["dense"][107] == 0
    assert eot["tok_ids"].tolist() == [vocab["A"]]
    assert eot["tok_attrs"][0, 2] == eot["tok_attrs"][0, 9] == 0
    assert eot["ev_meta"][:, 0].tolist() == [1, 6]  # Bounded history ending at the sample cursor.
    opening = train.row(1)
    assert opening["dense"][76] == 7 and opening["tok_attrs"][0, 2] == 1
    assert not len(opening["ev_meta"])
    assert val.row(0)["tok_ids"].tolist() == [0]
    model = auto.AutoStoneNet(len(vocab) + 1, TINY, semantic=sem)
    trainer.set_dense_stats(model, train)
    dense = train.states.arrays["dense"].astype(np.float64)
    np.testing.assert_allclose(model.dense_mean.numpy(), dense.mean(0), atol=1e-6)
    std = dense.std(0)
    np.testing.assert_allclose(model.dense_std.numpy(), np.where(std < .05, 1, std), atol=1e-6)
    a.sot_weight = 0
    a.max_games = 5
    capped, _, _, _, details = trainer.load_datasets(a, TINY)
    assert details["games"] == 5 and capped.counts()["sot"] == 0


def test_optimizer_groups_aux_targets_and_warmup(corpus):
    args, _, _ = corpus
    a = trainer.parse_args(args + ["--wd", ".02", "--head-wd", ".08", "--warmup-frac", ".25"])
    train, _, vocab, sem, _ = trainer.load_datasets(a, TINY)
    assert np.all(train.hp == 0)
    np.testing.assert_allclose(train.turns, math.log1p(2) / 3)
    sample = game(101)
    sample["EotSamples"][0].update(OwnHp=12, OppHp=24)
    sample["EotSamples"][0]["State"]["Turn"] = 5
    data = trainer.ValueDataset(TINY)
    data.add_game(sample, vocab, include_sot=False)
    del sample["Turns"]
    data.add_game(sample, vocab, include_sot=False)
    data.finish()
    np.testing.assert_allclose(data.hp, [-.4, 0., -.4, 0.])
    np.testing.assert_allclose(data.turns, [0., math.log1p(2) / 3, 0., 0.])
    model = auto.AutoStoneNet(len(vocab) + 1, TINY, semantic=sem)
    groups = trainer.optimizer_groups(model, a.wd, a.head_wd)
    decay = {id(param): group["weight_decay"] for group in groups for param in group["params"]}
    assert len(decay) == len(list(model.parameters()))
    for name, param in model.named_parameters():
        assert decay[id(param)] == (.08 if name.startswith(("value_head.", "card_delta.")) else .02)
    optimizer = torch.optim.AdamW(groups, lr=a.lr)
    schedule = trainer.lr_schedule(optimizer, a, 12)
    rates = [schedule.get_last_lr()[0]]
    for _ in range(12):
        optimizer.step()
        schedule.step()
        rates.append(schedule.get_last_lr()[0])
    assert rates[:3] == pytest.approx([a.lr / 3, a.lr * 2 / 3, a.lr])
    assert all(x >= y for x, y in zip(rates[3:], rates[4:]))
    assert rates[-1] == pytest.approx(a.min_lr)
    ix = np.arange(len(data))
    loss, bce = trainer.anchor_loss(model, data, ix, torch.device("cpu"), a,
                                    np.ones(len(ix), np.float32), 1.)
    assert torch.isfinite(loss) and loss > bce / len(ix)
    loss.backward()
    grad = model.value_head[-1].weight.grad
    assert torch.isfinite(grad).all() and (grad.abs().sum(dim=1) > 0).all()
    assert model.card_delta.weight.grad.abs().sum() > 0


def test_v71_value_card_delta_split_and_schedule(corpus):
    args, _, _ = corpus
    assert trainer.seed_ranges(trainer.parse_args(args).forbid_seeds)[-1] == (9700000, 9719999)
    model = auto.AutoStoneNet(3, TINY)
    for decay in (None, .07):
        cli = ["--card-delta-lr-mult", ".35", "--warmup-frac", ".25"]
        if decay is not None:
            cli.extend(["--card-delta-wd", str(decay)])
        a = trainer.parse_args(args + cli)
        groups = trainer.optimizer_groups(model, a.wd, a.head_wd, lr=a.lr,
                                          card_delta_lr_mult=a.card_delta_lr_mult, card_delta_wd=a.card_delta_wd)
        assert len(groups) == 3 and groups[-1]["params"][0] is model.card_delta.weight
        assert len({id(p) for g in groups for p in g["params"]}) == sum(len(g["params"]) for g in groups)
        assert groups[-1]["weight_decay"] == (a.wd if decay is None else decay)
        optimizer = torch.optim.AdamW(groups, lr=a.lr)
        schedule = trainer.lr_schedule(optimizer, a, 12)
        for _ in range(13):
            lr, _, delta_lr = schedule.get_last_lr()
            assert delta_lr == pytest.approx(lr * .35)
            optimizer.step()
            schedule.step()


def test_v71_init_config_preserved_for_anchor_and_mw(tmp_path, monkeypatch):
    cfg = replace(TINY, sem_dim=512, d_model=384, comp_role_vocab=9, value_dropout=.17,
                  use_omniscient_critic=True)
    model = auto.AutoStoneNet(2, cfg)
    path = tmp_path / "best.pt"
    auto.save_checkpoint(path, model, {"A": 1}, autonet_value_meta=dict(initialization=trainer.INITIALIZATION))
    cli = ["--init-ckpt", str(path), "--device", "cpu", "--no-bf16"]
    seen = []

    def load_datasets(a, config, *, fixed_vocab, fixed_semantic):
        seen.append(config)
        assert fixed_vocab == {"A": 1} and fixed_semantic.shape == (2, 512)
        return None, None, fixed_vocab, fixed_semantic, {}

    monkeypatch.setattr(trainer, "load_datasets", load_datasets)
    assert trainer.main(cli + ["--cache-dir", str(tmp_path), "--prepare-only"]) == []

    def load_mw_pairs(paths, vocab, config, *args):
        seen.append(config)
        return SimpleNamespace(seeds=set())

    monkeypatch.setattr(trainer, "load_mw_pairs", load_mw_pairs)
    monkeypatch.setattr(trainer, "evaluate_mw", lambda model, *args: dict(wide=model.config == cfg))
    assert trainer.main(cli + ["--mw-eval-only", "--mw-val-pairs", str(tmp_path / "dummy")]) == [
        dict(epoch=0, wide=True)]
    assert seen == [cfg, cfg]


@pytest.mark.parametrize("flag,value", [("--aux-weight", "-1"), ("--value-dropout", "1"),
                                        ("--warmup-frac", ".5"), ("--mw-logit-temp", "0"),
                                        ("--progress-sample-weight", ".9"), ("--progress-sample-weight", "nan"),
                                        ("--future-aux-weight", "-1"), ("--future-aux-weight", "inf"),
                                        ("--future-aux-horizon", "0")])
def test_invalid_training_options(corpus, flag, value):
    args, _, _ = corpus
    with pytest.raises(SystemExit):
        trainer.parse_args(args + [flag, value])


def without_inputs(args):
    result = []
    skipping = False
    for arg in args:
        if arg.startswith("--"):
            skipping = arg in ("--jsonl-dirs", "--jsonl-files")
        if not skipping:
            result.append(arg)
    return result


def test_prepare_cache_reload_and_invalidation(corpus, tmp_path, monkeypatch):
    args, _, _ = corpus
    cache = tmp_path / "cache"
    args += ["--cache-dir", str(cache), "--prepare-only"]
    with monkeypatch.context() as m:
        m.setattr(auto, "AutoStoneNet", lambda *_a, **_k: pytest.fail("prepare-only constructed model"))
        m.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("prepare-only initialized CUDA"))
        trainer.main(args + ["--device", "cuda"], config=TINY)
    metadata = json.loads((cache / "meta.json").read_text())
    assert metadata["manifest"]["forbid_seeds"] == trainer.FORBID
    assert len(metadata["manifest"]["inputs"]) == 2
    a = trainer.parse_args(without_inputs(args))
    with monkeypatch.context() as m:
        m.setattr(trainer, "parse_datasets", lambda *_a, **_k: pytest.fail("cache re-parsed JSONL"))
        train, val, vocab, semantic, meta = trainer.load_datasets(a, TINY)
        assert isinstance(train.states.arrays["dense"], np.memmap)
        assert train.seeds == {21, 22, 23} and val.seeds == {20, 40}
        assert meta["forbidden"] == 8 and semantic[vocab["B"], 0] == .5
        np.testing.assert_allclose(train.turns, math.log1p(2) / 3)
    a.forbid_seeds += ",23"
    rebuilt, _, _, _, meta = trainer.load_datasets(a, TINY)
    assert rebuilt.seeds == {21, 22} and meta["forbidden"] == 9
    changed = json.loads((cache / "meta.json").read_text())
    assert changed["manifest"]["forbid_seeds"] == a.forbid_seeds
    assert changed["generation"] != metadata["generation"]
    # A missing column must not be treated as a cache hit.
    (cache / changed["generation"] / "train_hp_targets.npy").unlink()
    trainer.load_datasets(a, TINY)
    assert json.loads((cache / "meta.json").read_text())["generation"] != changed["generation"]


def test_compact_storage_scale():
    data = trainer.ValueDataset(TINY)
    vocab = {"A": 1, "B": 2}
    for i in range(32):
        g = game(1001 + i)
        sample = g["EotSamples"][0]
        sample["State"]["Tokens"] = [token("A", zone=4) for _ in range(40)]
        sample["State"]["OwnDeck"] = [dict(Id="B", Count=1)] * 30
        sample["State"]["OppPlayed"] = [dict(Id="A", Count=1)] * 10
        g["EventsSeat1"] *= 32
        g["EotSamples"] = [dict(sample, EventCursor=12 * j) for j in range(1, 9)]
        g["Turn0Samples"] = []
        data.add_game(g, vocab, include_sot=False)
    data.finish()
    assert len(data) == 256 and len(data.histories) == 32
    assert data.row(0)["tok_attrs"].shape == (40, 44)
    # Extrapolate the measured retained column buffers, including shared histories and offsets.
    projected = data.nbytes / len(data) * 200_000
    assert projected < 3 * 1024**3


@pytest.fixture
def trained(corpus):
    args, games, _ = corpus
    records = trainer.main(args, config=TINY)
    out = trainer.parse_args(args).out_dir
    return out, records, games


def test_train_reload_and_predict_cpu(trained):
    out, metrics, games = trained
    assert [row["epoch"] for row in metrics] == [1, 2]
    for record in metrics:
        assert 0 < record["eot_bce"] and 0 < record["turn0_bce"]
        assert 0 <= record["eot_auc"] <= 1 and 0 <= record["turn0_auc"] <= 1
    assert metrics[-1]["lr"] == pytest.approx(1e-5)
    assert [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()] == metrics
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["metrics"]["eot_bce"] == min(m["eot_bce"] for m in metrics)
    assert (out / "last.pt").is_file()
    worker = wire.InferenceWorker("cpu", False, False)
    try:
        vocab = worker.reload(0, str(out / "best.pt"))
        model, _, cfg, tag406, global_ids, eot_ids = worker.slots[0]
        assert cfg == TINY and model.priv_critic is None
        assert not model.training and model.sem_emb[vocab["B"]].eq(.5).all()
        rows = [wire_row(games[0], games[0][key][0], vocab) for key in ("EotSamples", "Turn0Samples")]
        with torch.inference_mode():
            result = worker.predict(model, len(vocab), cfg, 2, rows, tag406_id=tag406,
                                    global_strip_ids=global_ids, eot_strip_ids=eot_ids)
            expected_rows = [auto.mask_eot_dead_features_row(rows[0], version=3, strip_ids=eot_ids),
                             auto.strip_global_dead_tags_row(rows[1], global_ids, version=3)]
            histories = [{k: r[k][-cfg.max_events:] for k in auto.EVENT_FIELDS} for r in expected_rows]
            expected = model(auto.pack_states(expected_rows, "cpu", config=cfg) |
                             auto.pack_history(histories, "cpu"))["value_logit"].numpy()
        np.testing.assert_allclose(result, expected, atol=1e-6)
        assert np.isfinite(result).all()
    finally:
        worker.close()


def test_stage2_checkpoint_guard_and_cache_vocab(corpus, trained, tmp_path):
    out, _, _ = trained
    checkpoint, cfg, vocab, _ = trainer.load_initial_checkpoint(out / "best.pt")
    assert cfg == TINY and checkpoint["autonet_value_meta"]["stage"] == 1
    for name in ("R5-3722.pt", "r5_3722/own.pt"):
        with pytest.raises(ValueError, match="Forbidden"):
            trainer.load_initial_checkpoint(tmp_path / name)
    bad = tmp_path / "foreign.pt"
    for meta in (None, {"initialization": "pretrained"}):
        stripped = dict(checkpoint)
        stripped.pop("autonet_value_meta")
        if meta is not None:
            stripped["autonet_value_meta"] = meta
        torch.save(stripped, bad)
        with pytest.raises(ValueError, match="autonet_value_meta"):
            trainer.load_initial_checkpoint(bad)
    torch.save(dict(checkpoint, config=dict(checkpoint["config"], eot_mask_version=2)), bad)
    with pytest.raises(ValueError, match="mask version 3"):
        trainer.load_initial_checkpoint(bad)
    args, _, _ = corpus
    a = trainer.parse_args(args + ["--cache-dir", str(tmp_path / "cache")])
    trainer.load_datasets(a, TINY)
    changed_vocab = dict(vocab, A=vocab["B"], B=vocab["A"])
    with pytest.raises(ValueError, match="Checkpoint vocabulary does not match"):
        trainer.load_datasets(a, TINY, fixed_vocab=changed_vocab)


def mw_pair(seed, pa=.8, pb=.2, worlds=16):
    g = game(seed)
    return dict(Seed=seed, ValidWorlds=worlds, MeanWinA=pa, MeanWinB=pb,
                EotStateA=state("A", step=3, value=3.), EotStateB=state("B", step=3, value=1.),
                EotEventsA=g["EventsSeat1"], EotEventsB=g["EventsSeat2"][:1])


def test_packed_progress_remapping_and_quest():
    data = trainer.ValueDataset(TINY)
    vocab = {"GLOBAL_RAFAAM_PROGRESS": 1, "A": 2, "Q": 3}
    for i in range(9):
        g = game(101 + i)
        g["Turn0Samples"] = []
        st = g["EotSamples"][0]["State"]
        st["Tokens"] = [token("A")]
        if i < 4:
            st["Dense128"][108+i] = .1
        elif i == 4:
            st["Tokens"] = [token("GLOBAL_RAFAAM_PROGRESS", 6)]
        elif i in (5, 6, 7):
            quest = token("Q", 7 if i == 5 else 6)
            quest["Attrs"][2] = float(i != 7)
            st["Tokens"] = [quest]
        data.add_game(g, vocab, include_sot=False)
    data.finish()
    expected = [True, True, False, False, True, True, True, False, False]
    assert trainer.progress_rows(data.states, vocab).tolist() == expected
    lut = np.array([0, 2, 1, 0], np.int32)
    assert trainer.progress_rows(data.states, {"GLOBAL_RAFAAM_PROGRESS": 2}, lut).tolist() == expected


@pytest.mark.parametrize("card,expected", [
    ("TIME_020t2", 0.), ("TIME_020t3", .25), ("TIME_020t4", .5),
    ("TIME_020t5", .75), ("TIME_020", 1.),
])
def test_portal_scalars_and_sampling(card, expected):
    st = state(card)
    st["Tokens"] = [token(card, 3)]
    assert trainer.public_progress_scalars(dict(State=st)) == (expected, 0., 0.)
    st["Tokens"] = []
    st["OwnDeck"] = [dict(Id=card, Count=1)]
    assert trainer.public_progress_scalars(dict(State=st))[0] == (0. if card == "TIME_020" else expected)
    assert card in trainer.PROGRESS_TOKEN_NAMES


def test_new_public_progress_and_remapped_rows():
    data = trainer.ValueDataset(TINY)
    names = ("TIME_020t2", "TIME_020t5", "BE_017", "BE_703", "GLOBAL_NZOTH_DR_POOL",
             "GLOBAL_COMPLETED_RITUALS", "B")
    vocab = {name: i for i, name in enumerate(names, 1)}
    cases = [
        # deck, token, zone, dense index, own scalar, active
        ("TIME_020t2", None, 0, None, 0., True),
        (None, "TIME_020t5", 4, None, .75, True),
        (None, None, 0, 112, .25, True),
        (None, None, 0, 113, 0., True),
        (None, "GLOBAL_NZOTH_DR_POOL", 6, 114, 0., False),
        ("BE_017", None, 0, 114, .25, True),
        (None, "BE_703", 3, 114, .25, True),
        (None, "BE_017", 5, 114, 0., False),
        ("BE_703", None, 0, None, 0., False),
        ("BE_017", "GLOBAL_NZOTH_DR_POOL", 6, None, .25, False),
        (None, "GLOBAL_COMPLETED_RITUALS", 6, None, .4, True),
    ]
    for i, (deck, card, zone, index, scalar, _) in enumerate(cases):
        g = game(301 + i)
        g["Turn0Samples"] = []
        st = g["EotSamples"][0]["State"]
        st["OwnDeck"] = [dict(Id=deck, Count=1)] if deck else []
        st["Tokens"] = [token(card, zone)] if card else []
        if card:
            st["Tokens"][0]["Attrs"][2] = float(card == "GLOBAL_NZOTH_DR_POOL")
            st["Tokens"][0]["Attrs"][8] = 1/3 if card == "GLOBAL_COMPLETED_RITUALS" else .5
        if index is not None:
            st["Dense128"][index] = .5
        assert trainer.public_progress_scalars(dict(State=st))[0] == pytest.approx(scalar)
        data.add_game(g, vocab, include_sot=False)
    data.finish()
    expected = [case[-1] for case in cases]
    assert trainer.progress_rows(data.states, vocab).tolist() == expected
    lut = np.array([0, *reversed(range(1, len(vocab) + 1))], np.int32)
    remapped = {name: lut[idx] for name, idx in vocab.items()}
    assert trainer.progress_rows(data.states, remapped, lut).tolist() == expected


def test_progress_divergent_pairs():
    data = trainer.ValueDataset(TINY)
    vocab = {name: i for i, name in enumerate(("Q", "GLOBAL_RAFAAM_PROGRESS", "TIME_020t2",
                                                "TIME_020t5", "BE_017", "GLOBAL_NZOTH_DR_POOL"), 1)}

    def row(index=None, value=.5, card=None, deck=None):
        g = game(400 + len(data.states))
        g["Turn0Samples"] = []
        st = g["EotSamples"][0]["State"]
        st["Tokens"] = [token(card, 7)] if card else []
        st["OwnDeck"] = [dict(Id=deck, Count=1)] if deck else []
        if card:
            st["Tokens"][0]["Attrs"][2] = float(card != "GLOBAL_RAFAAM_PROGRESS")
            st["Tokens"][0]["Attrs"][8] = value
        if index is not None:
            st["Dense128"][index] = value
        data.add_game(g, vocab, include_sot=False)

    for index in (108, 110, 112):
        row(index)
        row(index)
        row(index)
        row(index, .25)
    for card in ("Q", "GLOBAL_RAFAAM_PROGRESS", "GLOBAL_NZOTH_DR_POOL"):
        row(card=card)
        row(card=card, value=.6)
    row(deck="TIME_020t2")
    row(deck="TIME_020t5")
    row(114)
    row()
    row(114)
    row(deck="BE_017")
    data.finish()
    assert trainer.progress_divergent_pairs(data.states, vocab).tolist() == [
        False, True, False, True, False, True, True, True, False, True, False, True]


def test_future_targets_by_seat_and_public_progress():
    g = game(21)
    samples = []
    for turn in (4, 1, 5, 2, 3):
        st = state("A")
        st["Tokens"] = []
        st["Turn"] = turn
        st["Dense128"][108:112] = [turn / 10, -.2, .25, 2.]
        samples.append(dict(Seat=1, State=st, OwnHp=30, OppHp=turn * 3))
    samples.insert(2, dict(Seat=2, State=state("B")))
    samples[2]["State"]["Tokens"] = [token("GLOBAL_RAFAAM_PROGRESS", 6),
                                     token("GLOBAL_PENDING_QUEST_REWARD", 7), token("Q", 6)]
    for t, amount in zip(samples[2]["State"]["Tokens"], (.2, .5, .4)):
        t["Attrs"][8] = amount
    g["EotSamples"] = samples
    data = trainer.ValueDataset(TINY, future_horizon=3)
    data.add_game(g, {}, include_sot=True)
    data.finish()
    np.testing.assert_array_equal(data.future_mask, data.kind == trainer.EOT)
    np.testing.assert_allclose(data.future_targets[:6], [
        [.625, .5, .5, .1], [.525, .5, .6, .3], [.6, 1, 0, 0],
        [.625, .5, .5, 0], [.625, .5, .5, .3], [.625, .5, .5, .2]], atol=1e-6)
    assert not data.future_targets[6:].any()


def test_future_loss_masks_non_eot_and_uses_global_weights(corpus):
    args, _, _ = corpus
    a = trainer.parse_args(args + ["--aux-weight", "0", "--future-aux-weight", ".25"])
    data = trainer.ValueDataset(TINY, future_horizon=3)
    data.add_game(game(21), {}, include_sot=True)
    data.finish()
    ix = np.arange(len(data))
    w = np.full(len(data), 2., np.float32)
    w[0] = 3.5
    shared = torch.ones(len(data), 4, requires_grad=True)

    def model(batch, *, return_aux, return_rep):
        assert return_rep and not return_aux
        return dict(value_logit=torch.zeros(len(ix)), state_rep=shared)

    head = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(4))
    data.future_targets[:] = 0
    loss, bce = trainer.anchor_loss(model, data, ix, torch.device("cpu"), a, w, w.mean(), future_head=head)
    torch.testing.assert_close(loss, (bce + .25 * .5 * 3.5) / w.sum())
    loss.backward()
    assert head.weight.grad.abs().sum() > 0 and shared.grad[0].abs().sum() > 0
    assert not shared.grad[1:].any()


def test_future_training_and_legacy_cache(corpus, tmp_path, monkeypatch):
    args, games, val = corpus
    cache = tmp_path / "cache"
    args += ["--cache-dir", str(cache), "--epochs", "1"]
    first = games[0]["EotSamples"][0]
    first["State"]["Tokens"] = []
    games[0]["EotSamples"] = [deepcopy(first) for _ in range(5)]
    for i, sample in enumerate(games[0]["EotSamples"]):
        sample["State"]["Turn"] = i + 1
        sample["State"]["Dense128"][108] = i / 4
    write_games(tmp_path / "rollouts/a/data.jsonl", games + val)
    trainer.main(args + ["--prepare-only"], config=TINY)
    old = json.loads((cache / "meta.json").read_text())
    assert "future_aux_horizon" not in old["manifest"]
    assert not list((cache / old["generation"]).glob("*future*"))
    with monkeypatch.context() as m:
        m.setattr(trainer, "parse_datasets", lambda *a, **kw: pytest.fail("legacy cache miss"))
        a = trainer.parse_args(without_inputs(args) + ["--future-aux-weight", "0", "--progress-sample-weight", "3.5"])
        train, *_ = trainer.load_datasets(a, TINY)
        assert not train.future_horizon

    args += ["--future-aux-weight", ".25", "--future-aux-horizon", "3", "--progress-sample-weight", "3.5"]
    trainer.main(args, config=TINY)
    a = trainer.parse_args(without_inputs(args))
    train, _, vocab, _, _ = trainer.load_datasets(a, TINY)
    assert isinstance(train.future_targets, np.memmap)
    np.testing.assert_allclose(train.future_targets[:5, 0], [.75, 1., 1., 1., 1.])
    np.testing.assert_array_equal(train.future_mask, train.kind == trainer.EOT)
    saved = torch.load(a.out_dir / "last.pt", map_location="cpu", weights_only=True)
    fresh = auto.AutoStoneNet(len(vocab) + 1, TINY)
    fresh.load_state_dict(saved["state_dict"], strict=True)
    worker = wire.InferenceWorker("cpu", False, False)
    try:
        assert worker.reload(0, str(a.out_dir / "last.pt")) == vocab
    finally:
        worker.close()
    assert saved["autonet_value_meta"]["progress_active_rows"] > 0
    assert saved["autonet_value_meta"]["future_aux_horizon"] == 3


def test_progress_training_weights(corpus, tmp_path, monkeypatch):
    args, games, val = corpus
    for g in games + val:
        for sample in g["EotSamples"] + g["Turn0Samples"] + g["Steps"]:
            sample["State"]["Tokens"] = [token("A")]
    games[0]["EotSamples"][0]["State"]["Dense128"][112] = .5
    games[1]["Turn0Samples"][0]["State"]["Dense128"][109] = .5
    write_games(tmp_path / "rollouts/a/data.jsonl", games + val)
    pairs = [mw_pair(i) for i in (101, 102, 103)]
    for pair in pairs:
        for side in ("A", "B"):
            pair["EotState" + side]["Tokens"] = [token("A")]
    pairs[0]["EotStateA"]["Dense128"][108] = 1
    pairs[1]["EotStateB"]["Dense128"][110] = 1
    for side in ("A", "B"):
        pairs[2]["EotState" + side]["Dense128"][108] = .5
    path = tmp_path / "pairs.jsonl"
    write_games(path, pairs)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(asdict(TINY)))
    args += ["--config", str(cfg), "--mw-train-pairs", str(path), "--mw-train-weights", "2",
             "--epochs", "1", "--batch-size", "8", "--turn0-weight", ".5", "--progress-sample-weight", "3.5"]
    anchor, multi = trainer.anchor_loss, trainer.multiworld_loss
    seen = []

    def check_rows(model, data, ix, device, a, w, mean, *rest):
        np.testing.assert_array_equal(sorted(w), [.5] * 3 + [1.] * 3 + [1.75, 3.5])
        assert mean == pytest.approx(w.mean())
        seen.append("rows")
        return anchor(model, data, ix, device, a, w, mean, *rest)

    def check_pairs(va, vb, pa, pb, a, w):
        assert sorted(w.tolist()) == [2., 7., 7.]
        seen.append("pairs")
        return multi(va, vb, pa, pb, a, w)

    monkeypatch.setattr(trainer, "anchor_loss", check_rows)
    monkeypatch.setattr(trainer, "multiworld_loss", check_pairs)
    trainer.main(args)
    assert seen == ["pairs", "rows"]
    meta = torch.load(tmp_path / "trained/last.pt", weights_only=True)["autonet_value_meta"]
    assert meta["progress_active_rows"] == meta["progress_active_pairs"] == 2


def test_distill_options(corpus):
    args, _, _ = corpus
    base = trainer.parse_args(args)
    assert base.teacher_ckpts == [] and base.teacher_weights is None
    assert (base.distill_weight, base.distill_temp, base.mw_distill_weight) == (0., 1., 0.)
    teachers = ["--teacher-ckpts", "a.pt", "b.pt", "--distill-weight", ".5"]
    for invalid in (["--teacher-ckpts", "a.pt"], ["--distill-weight", ".1"],
                    ["--teacher-weights", "1"], ["--config", "x", "--init-ckpt", "y"],
                    ["--mw-distill-weight", ".5", "--mw-train-pairs", "x", "--config", "y"],
                    teachers + ["--mw-distill-weight", ".5"], teachers + ["--teacher-weights", "1"],
                    teachers + ["--teacher-weights", "1", "2", "3"]):
        with pytest.raises(SystemExit):
            trainer.parse_args(args + invalid)
    for bad in ("0", "-1", "nan", "inf"):
        for flags in (["--teacher-weights", "1", bad], ["--distill-temp", bad]):
            with pytest.raises(SystemExit):
                trainer.parse_args(args + teachers + flags)
    joint = teachers + ["--config", "wide.json", "--mw-train-pairs", "train.jsonl"]
    for flag in ("--distill-weight", "--mw-distill-weight"):
        for bad in ("-.01", "1.1", "nan", "inf"):
            with pytest.raises(SystemExit):
                trainer.parse_args(args + joint + [flag, bad])
    parsed = trainer.parse_args(args + joint + ["--mw-distill-weight", "1"])
    assert parsed.teacher_ckpts == [Path("a.pt"), Path("b.pt")]
    assert parsed.config == Path("wide.json") and parsed.teacher_weights == [.5, .5]
    assert trainer.parse_args(args + teachers + ["--teacher-weights", "1e308", "1e308"]).teacher_weights == [.5, .5]


@pytest.mark.parametrize("student_roles", [8, 9])
def test_teacher_ensemble_exact_inputs_and_logits(tmp_path, corpus, monkeypatch, student_roles):
    args, _, _ = corpus
    sample = game(21)
    pair = mw_pair(201)
    for state_row in (sample["EotSamples"][0]["State"], pair["EotStateA"]):
        state_row["Tokens"][0]["CompRoles"] = [8]
        state_row["OppPlayed"] = [dict(Id="PLAY", Count=3)]
    path, pairs = tmp_path / "anchor.jsonl", tmp_path / "pairs.jsonl"
    write_games(path, [sample, game(20)])
    write_games(pairs, [pair])
    cfg = replace(TINY, comp_role_vocab=student_roles)
    paths = [tmp_path / "legacy.pt", tmp_path / "new.pt"]
    a = trainer.parse_args(without_inputs(args) + [
        "--jsonl-files", str(path), "--teacher-ckpts", *map(str, paths), "--teacher-weights", "1", "3",
        "--distill-weight", ".4", "--distill-temp", "2", "--mw-distill-weight", ".5",
        "--config", "student.json", "--mw-train-pairs", str(pairs), "--batch-size", "1", "--mw-batch-size", "1"])
    train, _, vocab, sem, meta = trainer.load_datasets(a, cfg)
    mw = trainer.load_mw_pairs([pairs], vocab, cfg, trainer.FORBID)
    originals = [{k: v.copy() for k, v in data.row(0).items()} for data in (train, mw)]
    expected, inputs_by_path = [], {}
    for i, (cards, roles, window, version) in enumerate([
            (["EVENT", "A", "PLAY", "COMP", "B", "TAG_406", "TAG_394"], 8, 1, 3),
            (["B", "TAG_394", "EVENT", "TAG_406", "COMP"], 9, 3, 2)]):
        teacher_vocab = {card: j for j, card in enumerate(cards, 1)}
        tc = replace(TINY, comp_role_vocab=roles, max_events=window, eot_mask_version=version)
        model = auto.AutoStoneNet(len(cards) + 1, tc).eval()
        auto.save_checkpoint(paths[i], model, teacher_vocab)
        # Independent oracle: encode directly in each teacher's vocabulary.
        direct = trainer.ValueDataset(tc)
        direct.add_game(sample, teacher_vocab, include_sot=True)
        direct.finish()
        direct_mw = trainer.load_mw_pairs([pairs], teacher_vocab, tc, trainer.FORBID)
        batches = [direct.batch([j], "cpu") for j in range(len(direct))] + [direct_mw.batch([0], "cpu")]
        assert batches[0]["tok_comp_roles"][0, 0, 0] == (2 if roles == 8 else 8)
        assert batches[-1]["ev_lengths"].tolist() == [window, 1]
        with torch.inference_mode():
            expected.append([model(batch)["value_logit"].double() for batch in batches])
        inputs_by_path[paths[i]] = batches
    loaded, released, calls = [], [], []
    load = auto.load_checkpoint

    def spy_load(path, device):
        assert len(released) == len(loaded)
        model, tv = load(path, device)
        loaded.append(weakref.ref(model))
        batches = iter(inputs_by_path[path])

        def check(module, inputs):
            assert not module.training and torch.is_inference_mode_enabled()
            assert inputs[0]["dense"].device.type == "cpu"
            reference = next(batches)
            assert reference.keys() == inputs[0].keys()
            for key, tensor in reference.items():
                torch.testing.assert_close(inputs[0][key], tensor, rtol=0, atol=0, msg=key)
            calls.append(path)

        model.register_forward_pre_hook(check)
        return model, tv

    def cleared():
        assert loaded[-1]() is None
        released.append(True)

    monkeypatch.setattr(auto, "load_checkpoint", spy_load)
    monkeypatch.setattr(torch.cuda, "empty_cache", cleared)
    probs, mw_probs = trainer.precompute_teachers(a, vocab, train, mw, torch.device("cpu"), sem,
                                                 dict(meta, excluded=set()))
    assert calls == [p for p in paths for _ in range(len(train) + 1)] and len(released) == 2
    logits = [torch.cat(parts) for parts in expected]
    result = torch.sigmoid((.25 * logits[0] + .75 * logits[1]) / 2).float().numpy()
    np.testing.assert_array_equal(probs, result[:-2])
    np.testing.assert_array_equal(mw_probs, result[-2:].reshape(1, 2))
    for data, original in zip((train, mw), originals):
        for key, values in data.row(0).items():
            np.testing.assert_array_equal(values, original[key])


def test_anchor_only_distillation_and_config_validation(tmp_path, corpus, monkeypatch):
    args, _, _ = corpus
    config = tmp_path / "student.json"
    for bad in ([], {"arch_version": 2}, {"comp_role_vocab": 7}):
        config.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            trainer.main(args + ["--config", str(config)])
    path = tmp_path / "teacher.pt"
    auto.save_checkpoint(path, auto.AutoStoneNet(2, TINY), {"A": 1})
    calls = []
    original = trainer.precompute_teachers

    def once(a, vocab, train, pairs, *rest):
        assert pairs is None
        probs, mw_probs = original(a, vocab, train, pairs, *rest)
        assert probs.shape == train.y.shape and mw_probs is None
        calls.append(len(train))
        return probs, mw_probs

    monkeypatch.setattr(trainer, "precompute_teachers", once)
    records = trainer.main(args + ["--teacher-ckpts", str(path), "--distill-weight", "1"], config=TINY)
    assert len(records) == 2 and calls == [16]
    meta = torch.load(trainer.parse_args(args).out_dir / "last.pt", map_location="cpu",
                      weights_only=True)["autonet_value_meta"]
    assert meta["teacher_weights"] == [1.] and meta["mw_distill_weight"] == 0.


def test_joint_fresh_wide_distillation_targets_and_validation(tmp_path, corpus, monkeypatch):
    args, _, _ = corpus
    cfg = replace(TINY, d_model=32, ffn_dim=64, comp_role_vocab=9, value_dropout=.17)
    config_path = tmp_path / "wide.json"
    config_path.write_text(json.dumps(asdict(cfg)))
    train_path, val_path = tmp_path / "mw_train.jsonl", tmp_path / "mw_val.jsonl"
    write_games(train_path, [mw_pair(201), mw_pair(202, .3, .55), mw_pair(203, .1, .9)])
    write_games(val_path, [mw_pair(101, .6, .3), mw_pair(102, .25, .85)])
    paths = [tmp_path / "teacher1.pt", tmp_path / "teacher2.pt"]
    for path, bias in zip(paths, (-3., 1.)):
        teacher = auto.AutoStoneNet(3, TINY)
        with torch.no_grad():
            for param in teacher.parameters():
                param.zero_()
            teacher.value_head[-1].bias.fill_(bias)
        auto.save_checkpoint(path, teacher, {"B": 1, "A": 2})
    cli = args + ["--config", str(config_path), "--epochs", "1", "--mw-train-pairs", str(train_path),
                  "--mw-val-pairs", str(val_path), "--mw-batch-size", "2", "--teacher-ckpts", *map(str, paths),
                  "--teacher-weights", "3", "1", "--distill-weight", ".4", "--distill-temp", "2",
                  "--mw-distill-weight", ".7"]
    a = trainer.parse_args(cli)
    train, val, vocab, _, _ = trainer.load_datasets(a, cfg)
    mw = trainer.load_mw_pairs([train_path], vocab, cfg, a.forbid_seeds)
    val_mw = trainer.load_mw_pairs([val_path], vocab, cfg, a.forbid_seeds)
    prob = torch.sigmoid(torch.tensor(-1.)).item()
    original_anchor, original_pairs = trainer.anchor_loss, trainer.multiworld_loss
    original_bce = trainer.F.binary_cross_entropy_with_logits
    original_metrics = trainer.multiworld_metrics
    seen = dict(anchor=0, pair=0, val=0, mw_val=0)
    rng = np.random.default_rng(a.seed)
    permutation = rng.permutation(len(mw))
    active = np.flatnonzero(train.kind != trainer.SOT)

    def check_anchor(model, data, ix, *rest):
        np.testing.assert_array_equal(ix, rng.choice(active, size=a.batch_size, replace=False))
        np.testing.assert_array_equal(data.y, train.y)
        np.testing.assert_array_equal(data.hp, train.hp)
        np.testing.assert_array_equal(data.turns, train.turns)
        expected = .6 * train.y[ix] + .4 * prob

        def bce(logits, target, **kwargs):
            assert logits.requires_grad
            np.testing.assert_allclose(target.numpy(), expected, atol=1e-7)
            seen["anchor"] += 1
            return original_bce(logits, target, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(trainer.F, "binary_cross_entropy_with_logits", bce)
            return original_anchor(model, data, ix, *rest)

    def check_pairs(va, vb, pa, pb, options, sample_weight):
        start = seen["pair"]
        ix = permutation[start:start + len(pa)]
        np.testing.assert_allclose(torch.stack((pa, pb), dim=1).numpy(), .3 * mw.p[ix] + .7 * prob, atol=1e-7)
        np.testing.assert_array_equal(sample_weight.numpy(), mw.sample_weight[ix])
        seen["pair"] += len(pa)
        return original_pairs(va, vb, pa, pb, options, sample_weight)

    def check_validation(logits, target, **kwargs):
        if not torch.is_grad_enabled() and kwargs.get("reduction") is None:
            kind = (trainer.EOT, trainer.TURN0)[seen["val"]]
            np.testing.assert_array_equal(target.numpy(), val.y[val.kind == kind])
            seen["val"] += 1
        return original_bce(logits, target, **kwargs)

    def check_mw_validation(va, vb, pa, pb):
        np.testing.assert_array_equal(torch.stack((pa, pb), dim=1).numpy(), val_mw.p)
        seen["mw_val"] += 1
        return original_metrics(va, vb, pa, pb)

    with monkeypatch.context() as m:
        m.setattr(trainer, "anchor_loss", check_anchor)
        m.setattr(trainer, "multiworld_loss", check_pairs)
        m.setattr(trainer.F, "binary_cross_entropy_with_logits", check_validation)
        m.setattr(trainer, "multiworld_metrics", check_mw_validation)
        records = trainer.main(cli)
    assert seen == dict(anchor=2, pair=3, val=2, mw_val=1)
    assert [rec["epoch"] for rec in records] == [1]
    assert all(math.isfinite(records[0][key]) for key in ("train_bce", "train_mw_loss", "eot_bce", "mw_pair_mse"))
    result = a.out_dir / "last.pt"
    checkpoint, saved_cfg, _, _ = trainer.load_initial_checkpoint(result)
    assert saved_cfg == cfg
    meta = checkpoint["autonet_value_meta"]
    assert meta["stage"] == 1 and meta["init_ckpt"] is None
    assert {k: meta[k] for k in trainer.DISTILL_FIELDS} == dict(
        teacher_ckpts=[str(p.resolve()) for p in paths], teacher_weights=[.75, .25],
        distill_weight=.4, distill_temp=2., mw_distill_weight=.7)
    # An ordinary follow-up run must not inherit stale distillation settings.
    out = tmp_path / "plain"
    trainer.main(args + ["--init-ckpt", str(result), "--out-dir", str(out), "--epochs", "1"])
    plain = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert set(trainer.DISTILL_FIELDS).isdisjoint(plain["autonet_value_meta"])


@pytest.mark.parametrize("weights", [["1"], ["1", "2", "3"], ["0", "1"], ["1", "-1"],
                                     ["nan", "1"], ["1", "inf"]])
def test_mw_train_weights_validation(weights):
    cli = ["--out-dir", "out", "--init-ckpt", "init.pt", "--mw-train-pairs", "b", "a"]
    with pytest.raises(SystemExit):
        trainer.parse_args(cli + ["--mw-train-weights", *weights])


def test_mw_train_weights_follow_paths_and_batch_order(tmp_path):
    first, last = tmp_path / "a.jsonl", tmp_path / "z.jsonl"
    write_games(first, [mw_pair(201), mw_pair(202, .3, .4), mw_pair(203, .7, .4)])
    write_games(last, [mw_pair(204, worlds=0), mw_pair(205, .1, .9)])
    alias = tmp_path / "sub" / ".." / last.name
    cli = ["--out-dir", str(tmp_path), "--init-ckpt", "init.pt", "--mw-train-pairs",
           str(last), str(first), str(alias)]
    assert trainer.parse_args(cli).mw_train_weights is None
    with pytest.raises(SystemExit):
        trainer.parse_args(cli + ["--mw-train-weights", "3", ".5", "2"])
    with pytest.raises(SystemExit):
        trainer.parse_args(["--cache-dir", "cache", "--out-dir", "out", "--mw-train-weights", "1"])
    a = trainer.parse_args(cli + ["--mw-train-weights", "3", ".5", "3"])
    vocab = {"A": 1, "B": 2, "COMP": 3}
    data = trainer.load_mw_pairs(a.mw_train_pairs, vocab, TINY, trainer.FORBID,
                                 excluded_seeds={202}, weights=a.mw_train_weights)
    assert data.sample_weight.dtype == np.float32
    np.testing.assert_array_equal(data.sample_weight, [.5, .5, 3.])
    pa, pb, weight = data.batch_targets(np.array([2, 0, 2]), torch.device("cpu"))
    torch.testing.assert_close(pa, torch.tensor([.1, .8, .1]))
    torch.testing.assert_close(pb, torch.tensor([.9, .2, .9]))
    torch.testing.assert_close(weight, torch.tensor([3., .5, 3.]))
    default = trainer.load_mw_pairs(a.mw_train_pairs, vocab, TINY, trainer.FORBID, excluded_seeds={202})
    np.testing.assert_array_equal(default.p, data.p)
    np.testing.assert_array_equal(default.sample_weight, np.ones(3, dtype=np.float32))


def test_multiworld_loss_combines_source_and_delta_weights():
    a = trainer.parse_args(["--cache-dir", "cache", "--out-dir", "out", "--mw-delta-power", ".5"])
    va = torch.tensor([.2, -1., 2.], requires_grad=True)
    vb = torch.tensor([-.6, .4, .5], requires_grad=True)
    pa, pb = torch.tensor([.8, .6, .5]), torch.tensor([.2, .7, .5])
    per_pair = torch.stack([trainer.multiworld_loss(*[x[i:i+1] for x in (va, vb, pa, pb)], a)
                            for i in range(3)]).detach()
    delta = (pa - pb).abs().clamp_min(.02).sqrt()
    original = trainer.multiworld_loss(va, vb, pa, pb, a)
    torch.testing.assert_close(original, (per_pair * delta).sum() / delta.sum())
    torch.testing.assert_close(trainer.multiworld_loss(va, vb, pa, pb, a, torch.ones(3)),
                               original, rtol=0, atol=0)
    weights = torch.tensor([.5, 4., 2.])
    actual = trainer.multiworld_loss(va, vb, pa, pb, a, sample_weight=weights)
    combined = delta * weights
    torch.testing.assert_close(actual, (per_pair * combined).sum() / combined.sum())
    assert not torch.isclose(actual, original)
    actual.backward()
    assert torch.isfinite(va.grad).all() and torch.isfinite(vb.grad).all()


@pytest.fixture
def bc_checkpoint(tmp_path):
    vocab = {card: i + 1 for i, card in enumerate(("A", "B", "TAG_394", "TAG_406", "UNKNOWN_SECRET"))}
    semantic = np.zeros((len(vocab) + 1, TINY.sem_dim), dtype=np.float32)
    semantic[1:] = .25
    model = auto.AutoStoneNet(len(vocab) + 1, TINY, semantic=semantic)
    path = tmp_path / "bc" / "best.pt"
    auto.save_checkpoint(path, model, vocab, epoch=1)
    path.with_name("bc-summary.json").write_text(json.dumps(dict(best_epoch=1)))
    return path


def test_bc_checkpoint_guard(bc_checkpoint, tmp_path, monkeypatch):
    raw = torch.load(bc_checkpoint, map_location="cpu", weights_only=True)
    assert "autonet_value_meta" not in raw and "iteration" not in raw
    with pytest.raises(ValueError, match="autonet_value_meta"):
        trainer.load_initial_checkpoint(bc_checkpoint)
    checkpoint, config, vocab, semantic = trainer.load_initial_checkpoint(bc_checkpoint, allow_bc_init=True)
    assert config == TINY and vocab == raw["vocab"]
    np.testing.assert_array_equal(semantic, raw["state_dict"]["sem_emb"].numpy())
    assert checkpoint["autonet_value_meta"] == dict(initialization=trainer.INITIALIZATION, bc_init=True,
                                                   bc_summary=str(bc_checkpoint.with_name("bc-summary.json").resolve()))
    for marker in ("R5-3722", "r5_3722", "R2-TRAIN"):
        forbidden = bc_checkpoint.with_name(f"{marker}.pt")
        torch.save(raw, forbidden)
        for allow in (False, True):
            with pytest.raises(ValueError, match="Forbidden"):
                trainer.load_initial_checkpoint(forbidden, allow_bc_init=allow)
    with monkeypatch.context() as m:
        m.setattr(type(bc_checkpoint), "resolve", lambda self: tmp_path / "r2-train" / self.name)
        with pytest.raises(ValueError, match="Forbidden"):
            trainer.load_initial_checkpoint(bc_checkpoint, allow_bc_init=True)
    no_summary = tmp_path / "foreign.pt"
    torch.save(raw, no_summary)
    with pytest.raises(ValueError, match="bc-summary.json"):
        trainer.load_initial_checkpoint(no_summary, allow_bc_init=True)
    bad = bc_checkpoint.with_name("bad.pt")
    for payload, message in (
        (dict(raw, iteration=0), "iteration"),
        (dict(raw, config=dict(raw["config"], arch_version=2)), "mask version 3"),
        (dict(raw, config=dict(raw["config"], mask_eot_dead_features=False)), "mask version 3"),
        (dict(raw, config=dict(raw["config"], eot_mask_version=2)), "mask version 3"),
        (dict(raw, vocab=dict(raw["vocab"], A=0)), "vocabulary"),
        (dict(raw, state_dict=dict(raw["state_dict"], sem_emb=raw["state_dict"]["sem_emb"][:-1])),
         "semantic embeddings"),
    ):
        torch.save(payload, bad)
        with pytest.raises(ValueError, match=message):
            trainer.load_initial_checkpoint(bad, allow_bc_init=True)


def test_bc_init_cached_vocab_remap_and_stage2(bc_checkpoint, tmp_path, monkeypatch):
    _, cfg, vocab, semantic = trainer.load_initial_checkpoint(bc_checkpoint, allow_bc_init=True)
    games = [game(21), game(22, 2, "EXTRA"), game(20, 2, "VALIDATION_ONLY")]
    for g in games:
        for sample in g["EotSamples"] + g["Turn0Samples"] + g["Steps"]:
            s = sample["State"]
            s["OwnDeck"].append(dict(Id="EXTRA", Count=1))
            s["OppPlayed"] = [dict(Id="A", Count=2), dict(Id="EXTRA", Count=1)]
            s["Tokens"].append(token("EXTRA", components=("B", "EXTRA")))
        g["EventsSeat1"][1].update(SourceCardId="EXTRA", TargetCardId="A")
    source = tmp_path / "games.jsonl"
    write_games(source, games)
    embeddings = tmp_path / "embeddings.json"
    embeddings.write_text(json.dumps(dict(embeddings={"B": [0.5] * cfg.sem_dim})))
    cache, out = tmp_path / "cache", tmp_path / "stage2"
    args = ["--jsonl-files", str(source), "--embeddings", str(embeddings), "--out-dir", str(out),
            "--device", "cpu", "--no-bf16", "--epochs", "1", "--batch-size", "4", "--sot-weight", ".5"]
    prepare = trainer.parse_args(args + ["--cache-dir", str(cache)])
    assert not prepare.allow_bc_init
    cached_train, cached_val, cached_vocab, _, _ = trainer.load_datasets(prepare, cfg)
    assert "EXTRA" in cached_vocab and "EXTRA" not in vocab
    assert cached_vocab["B"] != vocab["B"]
    manifest = (cache / "meta.json").read_bytes()
    init_args = ["--init-ckpt", str(bc_checkpoint), "--allow-bc-init"]
    fresh_args = trainer.parse_args(args + init_args)
    fresh_train, fresh_val, _, _, _ = trainer.load_datasets(fresh_args, cfg, fixed_vocab=vocab,
                                                          fixed_semantic=semantic)
    cache_args = without_inputs(args) + init_args + ["--cache-dir", str(cache)]
    mw_train, mw_val = tmp_path / "mw-train.jsonl", tmp_path / "mw-val.jsonl"
    write_games(mw_train, [mw_pair(201), mw_pair(202, .2, .7)])
    write_games(mw_val, [mw_pair(101), mw_pair(102, .3, .7)])
    monkeypatch.setattr(trainer, "parse_datasets", lambda *_a, **_k: pytest.fail("re-parsed cached anchors"))
    train, val, remapped_vocab, remapped_semantic, _ = trainer.load_datasets(
        trainer.parse_args(cache_args), cfg, fixed_vocab=vocab, fixed_semantic=semantic)
    assert remapped_vocab == vocab
    np.testing.assert_array_equal(remapped_semantic, semantic)
    assert train.vocab_lut is val.vocab_lut and train.vocab_lut.dtype == np.int32
    assert train.vocab_lut[0] == 0
    for cached, remapped, fresh in ((cached_train, train, fresh_train), (cached_val, val, fresh_val)):
        assert len(remapped) == len(fresh) == len(cached)
        for i in range(len(fresh)):
            actual, expected = remapped.row(i), fresh.row(i)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
                assert actual[key].dtype == expected[key].dtype
        for packed, original in ((remapped.states, cached.states), (remapped.histories, cached.histories)):
            for key, values in packed.arrays.items():
                assert isinstance(values, np.memmap) and not values.flags.writeable
                np.testing.assert_array_equal(values, original.arrays[key])

    records = trainer.main(cache_args + ["--mw-train-pairs", str(mw_train), "--mw-val-pairs", str(mw_val),
                                        "--mw-batch-size", "2"])
    assert [r["epoch"] for r in records] == [0, 1]
    assert all(math.isfinite(records[-1][key]) for key in ("train_mw_loss", "train_bce", "eot_bce"))
    assert records[-1]["mw_n_pairs"] == 2
    last, _, last_vocab, _ = trainer.load_initial_checkpoint(out / "last.pt")
    assert last_vocab == vocab
    meta = last["autonet_value_meta"]
    assert meta["stage"] == 2 and meta["initialization"] == trainer.INITIALIZATION and meta["bc_init"] is True
    assert meta["bc_summary"] == str(bc_checkpoint.with_name("bc-summary.json").resolve())
    assert meta["init_ckpt"] == str(bc_checkpoint.resolve())
    initial = torch.load(bc_checkpoint, map_location="cpu", weights_only=True)
    assert any(not torch.equal(value, initial["state_dict"][key])
               for key, value in last["state_dict"].items() if key.startswith("value_head."))
    assert (cache / "meta.json").read_bytes() == manifest


def test_stage2_multiworld_joint_eval_hybrid(corpus, trained, tmp_path, monkeypatch):
    out, _, games = trained
    checkpoint = out / "best.pt"
    _, cfg, vocab, _ = trainer.load_initial_checkpoint(checkpoint)
    val_path = tmp_path / "mw_val.jsonl"
    write_games(val_path, [mw_pair(101), mw_pair(102, .3, .7), mw_pair(103, .52, .5)])
    train_path = tmp_path / "mw_train.jsonl.gz"
    with gzip.open(train_path, "wt", encoding="utf-8") as f:
        for pair in (mw_pair(201), mw_pair(202, .2, .7), mw_pair(203, .7, .4),
                     mw_pair(9600001), mw_pair(20), mw_pair(101), mw_pair(204, worlds=0),
                     mw_pair(205, float("nan"))):
            f.write(json.dumps(pair) + "\n")
    validation = trainer.load_mw_pairs([val_path], vocab, cfg, trainer.FORBID)
    data = trainer.load_mw_pairs([train_path], vocab, cfg, trainer.FORBID,
                                 excluded_seeds=validation.seeds | {20, 40})
    assert len(data) == 3 and data.seeds == {201, 202, 203}
    assert not data.seeds & (validation.seeds | {20, 40})
    with pytest.raises(ValueError, match="No valid MW pairs"):
        trainer.load_mw_pairs([val_path], vocab, cfg, trainer.FORBID, excluded_seeds=validation.seeds)
    raw = mw_pair(201)
    global_ids, eot_ids = auto.eot_mask_tag_ids(vocab, cfg)
    expected = auto.mask_eot_dead_features_row(auto.encode_state({"State": raw["EotStateA"]}, vocab,
                                                                 actions=False, config=cfg),
                                               version=3, strip_ids=eot_ids, global_strip_ids=global_ids)
    expected.update(auto.encode_events(raw["EotEventsA"][-cfg.max_events:], vocab))
    for key, actual in data.row(0).items():
        np.testing.assert_array_equal(actual, np.asarray(expected[key]).reshape(actual.shape))

    args, _, _ = corpus
    stage2 = tmp_path / "stage2"
    cache = tmp_path / "cache"
    trainer.main(args + ["--prepare-only", "--cache-dir", str(cache)], config=TINY)
    mw_args = ["--init-ckpt", str(checkpoint), "--mw-val-pairs", str(val_path),
               "--device", "cpu", "--no-bf16", "--mw-batch-size", "2"]
    calls = []
    original = trainer.anchor_loss

    def count_anchors(model, dataset, ix, *args):
        calls.append(dataset.kind[ix].tolist())
        return original(model, dataset, ix, *args)

    monkeypatch.setattr(trainer, "anchor_loss", count_anchors)
    with monkeypatch.context() as m:
        m.setattr(trainer, "parse_datasets", lambda *_a, **_k: pytest.fail("stage2 re-parsed cached anchors"))
        records = trainer.main(without_inputs(args) + mw_args + ["--mw-train-pairs", str(train_path),
                               "--out-dir", str(stage2), "--cache-dir", str(cache)], config=TINY)
    assert [r["epoch"] for r in records] == [0, 1, 2]
    assert len(calls) == 4 and all(len(c) == 4 and trainer.SOT not in c for c in calls)
    for r in records:
        assert r["mw_n_pairs"] == 3 and math.isfinite(r["mw_pair_mse"])
        assert 0 <= r["mw_sign_acc"] <= 1 and math.isfinite(r["mw_choice_regret_pp"])
    assert all(math.isfinite(r["train_mw_loss"]) and math.isfinite(r["train_bce"]) for r in records[1:])
    best = torch.load(stage2 / "best_mw.pt", map_location="cpu", weights_only=True)
    assert best["metrics"] == min(records, key=lambda r: (r["mw_choice_regret_pp"], r["mw_pair_mse"]))
    assert best["vocab"] == vocab and best["autonet_value_meta"]["stage"] == 2
    assert best["autonet_value_meta"]["mw_train_seeds"] == [201, 202, 203]
    assert best["autonet_value_meta"]["mw_val_seeds"] == [101, 102, 103]
    assert best["autonet_value_meta"]["init_ckpt"] == str(checkpoint.resolve())
    assert best["autonet_value_meta"]["initialization"] == trainer.INITIALIZATION
    assert best["autonet_value_meta"]["forbid_seeds"] == trainer.FORBID
    assert (stage2 / "best.pt").is_file() and (stage2 / "last.pt").is_file()
    assert [json.loads(line) for line in (stage2 / "metrics.jsonl").read_text().splitlines()] == records
    last = torch.load(stage2 / "last.pt", map_location="cpu", weights_only=True)
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert any(not torch.equal(value, initial["state_dict"][key])
               for key, value in last["state_dict"].items() if key.startswith("value_head."))

    eval_records = trainer.main(mw_args + ["--init-ckpt", str(stage2 / "best_mw.pt"), "--mw-eval-only"])
    for metric in ("mw_pair_mse", "mw_pearson_r", "mw_sign_acc", "mw_choice_regret_pp"):
        if best["metrics"][metric] is None:
            assert eval_records[0][metric] is None
        else:
            assert eval_records[0][metric] == pytest.approx(best["metrics"][metric])

    mw_only_path = tmp_path / "mw_only"
    mw_only = trainer.main(mw_args + ["--mw-train-pairs", str(train_path), "--mw-anchor-weight", "0",
                                      "--out-dir", str(mw_only_path), "--epochs", "1"])
    assert "eot_bce" not in mw_only[-1] and mw_only[-1]["train_bce"] is None
    assert not (mw_only_path / "best.pt").exists()
    assert (mw_only_path / "best_mw.pt").exists()
    only_meta = torch.load(mw_only_path / "last.pt", map_location="cpu", weights_only=True)["autonet_value_meta"]
    assert only_meta["mw_train_seeds"] == [201, 202, 203]  # Includes original Stage-1 holdout protection.
    assert len(calls) == 4

    tok = V62Tokenizer(cards={"A": [17], "B": [18], "COMP": [19], "EVENT": [20],
                              "TAG_394": [21], "TAG_406": [22]})
    base_cfg = V622Config(version="v6.2.3", vocab_size=64, d_model=32, n_heads=4, ptr_dim=8,
                          ffn_dim=48, n_reader_layers=1, n_game_layers=1, n_card_tokens=1,
                          categorical=True, max_seq_len=128, value_dropout=0.)
    base = V622Model(base_cfg)
    base_path = tmp_path / "base.pt"
    torch.save(dict(config=asdict(base_cfg), model=base.state_dict(),
                    tokenizer=dict(merges=[], cards=tok.card_tokens)), base_path)
    worker_args = SimpleNamespace(device="cpu", bf16=False, max_batch=8, tokenizer=None, raw_heads=None,
                                  v62_aux_autonet_ckpt0=str(stage2 / "best_mw.pt"),
                                  v62_aux_autonet_alpha0=1., v62_aux_autonet_turn00=False,
                                  v62_cache=False)
    worker = gpu.MixedWorker(worker_args)
    try:
        worker.add_v62(0, base_path, worker_args)
        model, wire_vocab, wire_cfg, _ = worker.slots[0]
        row = wire_row(games[0], games[0]["EotSamples"][0], wire_vocab)
        actual = worker.predict(model, len(wire_vocab), wire_cfg, 2, [row])
        aux_model, _ = auto.load_checkpoint(stage2 / "best_mw.pt", "cpu")
        aux_model.eval()
        aux_row = wire_row(games[0], games[0]["EotSamples"][0], vocab)
        aux_row = auto.mask_eot_dead_features_row(aux_row, version=3, strip_ids=eot_ids,
                                                  global_strip_ids=global_ids)
        with torch.inference_mode():
            expected = aux_model(auto.pack_states([aux_row], "cpu", config=cfg) |
                                 auto.pack_history([aux_row], "cpu"))["value_logit"].numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    finally:
        worker.close()


@pytest.mark.parametrize("alpha,turn0", [(0.5, False), (0.5, True), (1.0, False), (1.0, True)])
def test_hybrid_v622_cpu(trained, tmp_path, monkeypatch, alpha, turn0):
    out, _, games = trained
    tok = V62Tokenizer(cards={"A": [17], "B": [18], "COMP": [19], "EVENT": [20],
                              "TAG_394": [21], "TAG_406": [22], "V62_ONLY": [23]})
    cfg = V622Config(version="v6.2.3", vocab_size=64, d_model=32, n_heads=4, ptr_dim=8,
                     ffn_dim=48, n_reader_layers=1, n_game_layers=1, n_card_tokens=1,
                     categorical=True, max_seq_len=128, value_dropout=0.)
    base = V622Model(cfg)
    p = tmp_path / "v622.pt"
    torch.save(dict(config=asdict(cfg), model=base.state_dict(), tokenizer=dict(merges=[], cards=tok.card_tokens)), p)
    with torch.no_grad():
        base.value_head[-1].bias.add_(2.)
    mulligan = tmp_path / "mulligan.pt"
    torch.save(dict(config=asdict(cfg), model=base.state_dict(), tokenizer=dict(merges=[], cards=tok.card_tokens)), mulligan)
    # Give each auxiliary member a genuinely different card index order.
    second, second_vocab = auto.load_checkpoint(out / "last.pt", "cpu")
    reordered = {card: len(second_vocab) + 1 - i for card, i in second_vocab.items()}
    with torch.no_grad():
        for tensor in (second.sem_emb, second.card_delta.weight):
            tensor[1:].copy_(tensor[1:].flip(0))
    second_path = tmp_path / "reordered.pt"
    auto.save_checkpoint(second_path, second, reordered)
    args = SimpleNamespace(device="cpu", bf16=False, max_batch=8, tokenizer=None, raw_heads=None,
                           v62_aux_autonet_ckpt0=f"{out / 'best.pt'},{second_path}",
                           v62_aux_autonet_alpha0=alpha, v62_aux_autonet_turn00=turn0,
                           v62_mulligan_ckpt0=str(mulligan), v62_cache=False)
    worker = gpu.MixedWorker(args)
    try:
        worker.add_v62(0, p, args)
        model, vocab, wire_cfg, _ = worker.slots[0]
        assert isinstance(model, gpu.V622Model)
        members, _, _ = worker.aux_autonet[model]
        assert not np.array_equal(members[0][3], members[1][3])
        rows = [wire_row(games[0], games[0][key][0], vocab) for key in ("EotSamples", "Turn0Samples", "EotSamples")]
        rows[0]["played"] = np.array([vocab["V62_ONLY"]], np.int32)
        rows[0]["played_counts"] = np.array([1.], np.float32)
        rows[0]["act_ids"] = np.array([[vocab["B"], vocab["A"]]], np.int32)
        # Nonempty ID-only actions exercise remapping without activating the unused policy head.
        before = deepcopy(rows)
        with torch.inference_mode():
            base_values = np.array(worker._predict_base_value(model, rows))
            oracle = []
            for (member, size, aux_cfg, lut, tag, global_ids, eot_ids), path in zip(members, (out / "best.pt", second_path)):
                _, aux_vocab = auto.load_checkpoint(path, "cpu")
                assert lut.dtype == np.int32 and len(lut) == len(vocab)
                assert any(vocab[card] != aux_vocab[card] for card in ("A", "B"))
                assert lut[vocab["V62_ONLY"]] == lut[0] == 0
                # Independent string-based mapping, including nontrivial field shapes.
                reverse = {i: card for card, i in vocab.items()}
                expected_rows = []
                for row in rows:
                    expected = row.copy()
                    for key in ("tok_ids", "tok_comp_ids", "deck", "played", "ev_src", "ev_tgt", "act_ids"):
                        ids = row[key]
                        expected[key] = np.array([aux_vocab.get(reverse.get(int(i), ""), 0) for i in ids.flat],
                                                 np.int32).reshape(ids.shape)
                        np.testing.assert_array_equal(gpu.remap_autonet_row(row, lut)[key], expected[key])
                    expected_rows.append(expected)
                oracle.append(wire.InferenceWorker.predict(worker, member, size, aux_cfg, 2, expected_rows,
                                                            tag406_id=tag, global_strip_ids=global_ids,
                                                            eot_strip_ids=eot_ids))
            aux_values = np.mean(oracle, axis=0)
            assert base_values[1] != worker._predict_v62(model, 2, [rows[1]])[0]
        calls = []
        original = worker._predict_base_value

        def record_base(target, selected):
            calls.extend(next(i for i, r in enumerate(rows) if r is selected_row) for selected_row in selected)
            return original(target, selected)

        monkeypatch.setattr(worker, "_predict_base_value", record_base)
        actual = worker.predict(model, len(vocab), wire_cfg, 2, rows)
        expected = (1 - alpha) * base_values + alpha * aux_values
        if not turn0:
            expected[1] = base_values[1]
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        assert sorted(calls) == (list(range(3)) if alpha < 1 else ([] if turn0 else [1]))
        for row, old in zip(rows, before):
            assert row.keys() == old.keys()
            for key in row:
                np.testing.assert_array_equal(row[key], old[key])
        invalid = dict(rows[0], tok_ids=np.array([-1, len(members[0][3]), vocab["A"]], np.int32))
        remapped = gpu.remap_autonet_row(invalid, members[0][3])
        assert remapped["tok_ids"].tolist() == [0, 0, members[0][3][vocab["A"]]]
        assert invalid["tok_ids"].tolist() == [-1, len(members[0][3]), vocab["A"]]
        policy_row = dict(rows[0], act_info=np.array([[0, 1, 0, 0, 0]], np.int32),
                          act_flags=np.zeros((1, 4), np.float32))
        with torch.inference_mode():
            expected_policy = worker._predict_v62(model, 3, [policy_row])
        monkeypatch.setattr(worker, "_predict_autonet", lambda *_: pytest.fail("Auxiliary called for policy"))
        actual_policy = worker.predict(model, len(vocab), wire_cfg, 3, [policy_row])
        np.testing.assert_allclose(actual_policy[0][0], expected_policy[0][0])
        np.testing.assert_allclose(actual_policy[0][1], expected_policy[0][1])
    finally:
        worker.close()


@pytest.mark.parametrize("alpha", [None, 0., .35, 1.])
def test_hybrid_policy_cpu(tmp_path, monkeypatch, alpha):
    cards = ["A", "B", "COMP", "EVENT", "TAG_394", "TAG_406"]
    tok = V62Tokenizer(cards={card: [i + 17] for i, card in enumerate(cards + ["V62_ONLY"])})
    cfg = V622Config(version="v6.2.3", vocab_size=64, d_model=32, n_heads=4, ptr_dim=8,
                     ffn_dim=48, n_reader_layers=1, n_game_layers=1, n_card_tokens=1,
                     categorical=True, max_seq_len=128, value_dropout=0.)
    base_path = tmp_path / "v622.pt"
    base = V622Model(cfg)
    torch.save(dict(config=asdict(cfg), model=base.state_dict(), tokenizer=dict(merges=[], cards=tok.card_tokens)),
               base_path)
    first, second = tmp_path / "first.pt", tmp_path / "second.pt"
    vocabs = [{card: i + 1 for i, card in enumerate(order)} for order in (cards, cards[::-1])]
    for path, vocab in zip((first, second), vocabs):
        auto.save_checkpoint(path, auto.AutoStoneNet(len(vocab) + 1, TINY), vocab)
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "sub" / ".." / first.name
    args = SimpleNamespace(device="cpu", bf16=False, max_batch=8, tokenizer=None, raw_heads=None,
                           v62_aux_autonet_ckpt0=str(first), v62_cache=False, v62_eot_only_value=True)
    if alpha is not None:
        args.v62_aux_autonet_policy_ckpt0 = f"{alias},{second}"
        args.v62_aux_autonet_policy_alpha0 = alpha
    if alpha == .35:
        args.v62_policy_ensemble0 = str(base_path)
    loads = []
    original_load = gpu.load_checkpoint

    def record_load(path, device):
        loads.append(str(path))
        return original_load(path, device)

    monkeypatch.setattr(gpu, "load_checkpoint", record_load)
    worker = gpu.MixedWorker(args)
    try:
        worker.add_v62(0, base_path, args)
        model, vocab, wire_cfg, _ = worker.slots[0]
        assert loads == ([str(first), str(second)] if alpha else [str(first)])
        sample_game = game(21)
        sample = sample_game["EotSamples"][0]
        sample["State"]["OppPlayed"] = [dict(Id="V62_ONLY", Count=1), dict(Id="B", Count=2)]
        sample["Actions"] = [dict(ActionType=0, SourceTokenIdx=1, TargetTokenIdx=2,
                                  Position=0, ChooseOne=0, SourceCardId=src, TargetCardId=tgt,
                                  **{flag: 0 for flag in auto.ACTION_FLAGS})
                             for src, tgt in (("A", "B"), ("V62_ONLY", "EVENT"))]
        short = deepcopy(sample)
        short["Actions"] = short["Actions"][:1]
        rows = [wire_row(sample_game, item, vocab) for item in (sample, short)]
        before = deepcopy(rows)
        with torch.inference_mode():
            base_preds = worker._predict_v62(model, 1, rows)
        if alpha:
            members, actual_alpha = worker.aux_autonet_policy[model]
            assert actual_alpha == alpha
            assert members[0] is worker.aux_autonet[model][0][0]
            assert members[1][0] is not members[0][0]
            oracle = []
            for (member, size, aux_cfg, lut, tag, global_ids, eot_ids), aux_vocab in zip(members, vocabs):
                expected_rows = [wire_row(sample_game, item, aux_vocab) for item in (sample, short)]
                for row, expected in zip(rows, expected_rows):
                    remapped = gpu.remap_autonet_row(row, lut)
                    for key in ("tok_ids", "tok_comp_ids", "deck", "played", "ev_src", "ev_tgt", "act_ids"):
                        assert row[key].size
                        np.testing.assert_array_equal(remapped[key], expected[key])
                    for key in row.keys() - {"tok_ids", "tok_comp_ids", "deck", "played", "ev_src", "ev_tgt", "act_ids"}:
                        assert remapped[key] is row[key]
                with torch.inference_mode():
                    oracle.append(wire.InferenceWorker.predict(worker, member, size, aux_cfg, 1, expected_rows,
                                                                tag406_id=tag, global_strip_ids=global_ids,
                                                                eot_strip_ids=eot_ids))
            assert not np.array_equal(members[0][3], members[1][3])
        else:
            assert model not in worker.aux_autonet_policy

        def logp(logits):
            return torch.log_softmax(torch.tensor(logits, dtype=torch.float64), dim=0).numpy()

        for opcode in (1, 3):
            actual = worker.predict(model, len(vocab), wire_cfg, opcode, rows)
            wire.validate_results(actual, True)
            for i, ((value, logits), (base_value, base_logits)) in enumerate(zip(actual, base_preds, strict=True)):
                # Full auxiliary policy uses the ensemble for both outputs, bypassing the base model.
                if alpha == 1.:
                    assert value == sum(float(p[i][0]) for p in oracle) / len(oracle)
                else:
                    assert value == base_value
                assert logits.dtype == np.float32 and logits.shape == (len(rows[i]["act_ids"]),)
                if alpha:
                    expected = (1 - alpha) * logp(base_logits) + alpha * np.mean([logp(p[i][1]) for p in oracle], axis=0)
                    np.testing.assert_allclose(logits, expected, atol=1e-6)
                else:
                    np.testing.assert_array_equal(logits, base_logits)
        for row, old in zip(rows, before):
            for key in row:
                np.testing.assert_array_equal(row[key], old[key])
    finally:
        worker.close()


def test_goal60_aux_policy_fingerprint_and_forwarding(tmp_path):
    ckpt, opp, aux, second, engine, decks = [tmp_path / name for name in
                                             ("p.pt", "o.pt", "a.pt", "b.pt", "engine.dll", "decks.json")]
    for path in (ckpt, opp, aux, second, engine, decks):
        path.write_bytes(path.name.encode())
    args = ["--ckpt", str(ckpt), "--opp-ckpt", str(opp), "--out-dir", str(tmp_path / "eval"),
            "--engine-dll", str(engine), "--decks-file", str(decks), "--no-eval2x"]
    baseline = goal.parse_args(args)
    fingerprint = goal.fingerprint(baseline, [], {})
    assert "aux_autonet_policy" not in fingerprint and "aux_autonet_policy_alpha" not in fingerprint
    assert not any("aux-autonet-policy" in str(token) for token in goal.server_command(baseline, "learner"))
    disabled = goal.parse_args(args + ["--v62-aux-autonet-policy-ckpt", str(tmp_path / "missing.pt"),
                                      "--v62-aux-autonet-policy-alpha", "0"])
    assert goal.fingerprint(disabled, [], {}) == fingerprint
    assert goal.fingerprint(goal.parse_args(args + ["--v62-aux-autonet-policy-ckpt", str(aux)]), [], {}) == fingerprint
    assert goal.fingerprint(goal.parse_args(args + ["--v62-aux-autonet-policy-alpha", ".5"]), [], {}) == fingerprint
    enabled = args + ["--v62-aux-autonet-policy-ckpt", f"{aux},{second}"]
    a = goal.parse_args(enabled + ["--v62-aux-autonet-policy-alpha", ".4"])
    hybrid = goal.fingerprint(a, [], {})
    assert hybrid == dict(fingerprint, aux_autonet_policy=[dict(path=str(path.resolve()), sha256=goal.sha256_file(path))
                                                          for path in (aux, second)], aux_autonet_policy_alpha=.4)
    learner = goal.server_command(a, "learner")
    assert learner[learner.index("--v62-aux-autonet-policy-ckpt0") + 1] == f"{aux.resolve()},{second.resolve()}"
    assert learner[learner.index("--v62-aux-autonet-policy-alpha0") + 1] == "0.4"
    assert not any("aux-autonet-policy" in str(token) for token in goal.server_command(a, "opponent"))
    assert goal.fingerprint(goal.parse_args(enabled + ["--v62-aux-autonet-policy-alpha", ".5"]), [], {}) != hybrid
    second.write_bytes(b"changed")
    assert goal.fingerprint(a, [], {}) != hybrid
    for invalid in ("-0.1", "1.1", "nan", "inf"):
        with pytest.raises(SystemExit):
            goal.parse_args(enabled + ["--v62-aux-autonet-policy-alpha", invalid])


def test_goal60_hybrid_fingerprint_and_learner_only(tmp_path):
    ckpt, opp, aux, engine, decks = [tmp_path / name for name in ("p.pt", "o.pt", "a.pt", "engine.dll", "decks.json")]
    for path in (ckpt, opp, aux, engine, decks):
        path.write_bytes(path.name.encode())
    args = ["--ckpt", str(ckpt), "--opp-ckpt", str(opp), "--out-dir", str(tmp_path / "eval"),
            "--engine-dll", str(engine), "--decks-file", str(decks), "--no-eval2x"]
    a = goal.parse_args(args + ["--v62-aux-autonet-ckpt", str(aux), "--v62-aux-autonet-alpha", "1",
                               "--v62-aux-autonet-turn0"])
    fingerprint = goal.fingerprint(a, [], {})
    assert fingerprint["aux_autonet"] == [dict(path=str(aux.resolve()), sha256=goal.sha256_file(aux))]
    assert fingerprint["aux_autonet_alpha"] == 1 and fingerprint["aux_autonet_turn0"] is True
    learner = goal.server_command(a, "learner")
    assert learner[learner.index("--v62-aux-autonet-ckpt0") + 1] == str(aux.resolve())
    assert learner[learner.index("--v62-aux-autonet-alpha0") + 1] == "1.0"
    assert "--v62-aux-autonet-turn00" in learner
    assert not any("aux-autonet" in str(token) for token in goal.server_command(a, "opponent"))
    aux.write_bytes(b"changed")
    assert goal.fingerprint(a, [], {}) != fingerprint
    assert "aux_autonet" not in goal.fingerprint(goal.parse_args(args), [], {})
    with pytest.raises(SystemExit):
        goal.parse_args(args + ["--v62-aux-autonet-alpha", "0"])
