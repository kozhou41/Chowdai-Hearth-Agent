from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import torch

from exp.v62.encoder_v2 import V622Encoder, catalog, collate_steps_v2
from exp.v62.gpu_server import load_v62
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.test_v62_search_value import _make_wire_row
from exp.v62.tokenizer import V62Tokenizer
from . import train_cardid_value as trainer
from .common import FROZEN


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    yield
    torch.set_num_threads(previous)


def fixture(n_card_tokens=1):
    # A is intentionally absent from the batch, so B/C have different global/local IDs.
    tok = V62Tokenizer(cards={"A": [17], "B": [18, 19], "C": [20]})
    cfg = V622Config(version="v6.2.3", vocab_size=64, d_model=32, n_heads=4,
                     ptr_dim=8, ffn_dim=48, n_reader_layers=1, n_game_layers=1,
                     categorical=True, max_seq_len=64, n_card_tokens=n_card_tokens,
                     value_dropout=0., permute_pointers=False, q_head=True)
    enc = V622Encoder(tok, n_card_tokens=n_card_tokens, categorical=True)
    cards = ["", "B", "C"]
    row = _make_wire_row([[2, 1, 1, 0, 2]], tag_ids=(1, 2), zones=(3, 4))
    row["ev_src"][:] = 1
    row["ev_tgt"][:] = 2
    row.update(act_ids=np.array([[1, 2]], np.int32),
               act_info=np.array([[2, 0, 1, 0, 0]], np.int16),
               act_flags=np.zeros((1, 4), np.float32))
    alternate = dict(row, tok_ids=np.array([2, 1], np.int32))
    steps = [enc.encode_wire_row(r, cards) for r in (row, alternate)]
    return tok, cfg, steps


def compatible_models(n_card_tokens=1):
    tok, cfg, steps = fixture(n_card_tokens)
    base = V622Model(cfg)
    model = V622Model(replace(cfg, card_id_vocab=catalog(tok).size+1))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["card_id_delta.weight"] and not unexpected
    assert base.card_id_delta is None
    assert torch.count_nonzero(model.card_id_delta.weight) == 0
    return tok, base, model, steps


@pytest.mark.parametrize("n_card_tokens", [1, 4])
def test_zero_residual_parity(n_card_tokens):
    tok, base, model, steps = compatible_models(n_card_tokens)
    batch = collate_steps_v2(steps, tok, use_cache=True)
    local = collate_steps_v2(steps, tok, use_cache=False)
    assert not torch.equal(batch["card_gid"], local["card_gid"])
    for m in (base, model):
        m.reader.requires_grad_(False)
        m.build_card_cache(tok, allow_train=True)
        m.train()
    with torch.no_grad():
        for actual, expected in zip(model(batch, return_q=True), base(batch, return_q=True)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for m in (base, model):
            m.eval().build_card_cache(tok)
        for actual, expected in zip(model(batch, return_q=True), base(batch, return_q=True)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="cached global card IDs"):
        model(local)
    model.train()
    with pytest.raises(ValueError, match="cached global card IDs"):
        model(batch)


@pytest.mark.parametrize("n_card_tokens", [1, 4])
def test_trained_residual_cache_and_gradients(n_card_tokens):
    tok, base, model, steps = compatible_models(n_card_tokens)
    model.reader.requires_grad_(False)
    model.policy_head.requires_grad_(False)
    batch = collate_steps_v2(steps, tok, use_cache=True)
    with torch.no_grad():
        model.card_id_delta.weight.normal_(std=.5)
        # Even a malformed loaded padding row must have no effect/gradient.
        model.card_id_delta.weight[0].fill_(100.)
    model.build_card_cache(tok, allow_train=True)
    model.train()
    scores, v, q = model(batch, return_q=True)
    v.sum().backward()
    grad = model.card_id_delta.weight.grad
    assert grad is not None and grad.isfinite().all() and grad[2:].abs().sum() > 0
    assert torch.count_nonzero(grad[:2]) == 0  # Padding and absent card A.
    assert all(p.grad is None and not p.requires_grad for p in model.reader.parameters())
    assert all(p.grad is None for p in model.policy_head.parameters())
    with torch.no_grad():
        base.eval().build_card_cache(tok)
        assert not torch.equal(base(batch)[1], v)
        model.eval().build_card_cache(tok)
        for table in (model._card_scaled, model._src_scaled, model._tgt_scaled):
            assert torch.count_nonzero(table[0]) == 0
        for actual, expected in zip(model(batch, return_q=True), (scores, v, q)):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        # Static inference must only read pre-folded tensors, not the residual weight.
        expected = model(batch)[1]
        model.card_id_delta.weight.zero_()
        torch.testing.assert_close(model(batch)[1], expected, rtol=0, atol=0)


def test_cache_capacity():
    tok, cfg, _ = fixture()
    model = V622Model(replace(cfg, card_id_vocab=catalog(tok).size)).eval()
    with pytest.raises(AssertionError, match="smaller than the catalog"):
        model.build_card_cache(tok)
    model.reader.requires_grad_(False)
    with pytest.raises(AssertionError, match="smaller than the catalog"):
        model.build_card_cache(tok, allow_train=True)


def save_init(path, model, tok, legacy=False):
    config = asdict(model.config)
    if legacy:
        config.pop("card_id_vocab")
    torch.save(dict(version=model.config.version, config=config, model=model.state_dict(),
                    tokenizer_path=json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))), path)


@pytest.mark.parametrize("inferred", [False, True])
def test_load_v62_roundtrip(tmp_path, inferred):
    tok, base, model, steps = compatible_models()
    with torch.no_grad():
        model.card_id_delta.weight[2:].normal_()
    path = tmp_path / "model.pt"
    if inferred:
        torch.save(dict(model=model.state_dict(), tokenizer=dict(merges=[], cards=tok.card_tokens)), path)
    else:
        save_init(path, model, tok)
    loaded, loaded_tok = load_v62(path, None, heads=model.config.n_heads)
    assert loaded.config.card_id_vocab == catalog(tok).size+1
    for k, weight in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], weight, rtol=0, atol=0)
    model.eval().build_card_cache(tok)
    loaded.build_card_cache(loaded_tok)
    batch = collate_steps_v2(steps, tok, use_cache=True)
    with torch.no_grad():
        for actual, expected in zip(loaded(batch), model(batch)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    save_init(path, base, tok, legacy=True)
    old, _ = load_v62(path, None)
    assert old.card_id_delta is None and old.config.card_id_vocab == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bf16_static_cuda_graph():
    tok, _, model, steps = compatible_models()
    model = model.eval().to("cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        model.card_id_delta.weight[2:].normal_(std=.5)
        model.build_card_cache(tok)
        batch = collate_steps_v2(steps, tok, device="cuda", use_cache=True)
        expected = model(batch, value_only=True)[1]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model(batch, value_only=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(batch, value_only=True)[1]
        graph.replay()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_eval2x_graph_runner(monkeypatch):
    from exp.perf_stream.graph_r1 import Runner

    if torch.cuda.mem_get_info()[0] < (3 << 30) + (32 << 20):
        pytest.skip("Insufficient free GPU memory for eval2x graph runner")
    for name, value in dict(STONE_EVAL2X_GRAPH="1", STONE_EVAL2X_TIGHT="0", STONE_EVAL2X_PIN_OUTPUT="1",
                            STONE_EVAL2X_DYNAMIC_CAP="0", STONE_GRAPH_VERIFY="0").items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("STONE_GRAPH_STATS", raising=False)
    tok, _, model, steps = compatible_models()
    model.eval().to("cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        model.card_id_delta.weight[2:].normal_(std=.5)
        model.build_card_cache(tok)
    runner = Runner(model)
    with torch.inference_mode():
        for group in (steps, steps[::-1]):
            batch = collate_steps_v2(group, tok, use_cache=True)
            expected = runner.eager(batch)
            actual = runner(batch)
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a.float().cpu(), e.float().cpu(), rtol=.02, atol=.002)
    assert runner.stats["captures"] == 1
    assert runner.stats["hits"] == 2


def test_portals_imbue_rituals_and_gated_pool_weights():
    _, _, (step, _) = fixture()
    portals = ["TIME_020t2", "TIME_020t3", "TIME_020t4", "TIME_020t5", "TIME_020"]
    names = [*portals, "GLOBAL_COMPLETED_RITUALS", "GLOBAL_NZOTH_DR_POOL", "BE_017", "BE_703"]
    tok = V62Tokenizer(cards={name: [17 + i] for i, name in enumerate(names)})
    ids = catalog(tok).ids

    def row(card=None, index=None, field="entity"):
        numeric = dict(step.numeric)
        pos, dense = numeric["dense"]
        numeric["dense"] = pos, dense.copy()
        numeric["dense"][1][0, 108:116] = 0.
        if index is not None:
            numeric["dense"][1][0, index] = .5
        gids = np.zeros_like(step.card_gid)
        if card:
            gids[numeric[field][0][0]] = ids[card]
        return replace(step, numeric=numeric, card_gid=gids)

    rows = [row(card) for card in portals] + [
        row("GLOBAL_COMPLETED_RITUALS"), row(index=112), row(index=113),
        row("BE_017", 114, "deck"), row("BE_703", 114),
        row("GLOBAL_NZOTH_DR_POOL", 114), row(index=114), row("BE_017"), row("BE_703", 115)]
    enemy = row("BE_017", 114)
    positions, attrs = enemy.numeric["entity"]
    enemy.numeric["entity"] = positions, attrs.copy()
    enemy.numeric["entity"][1][0, :9] = np.eye(9)[5]
    rows.append(enemy)
    mw = dict(steps_a=[rows[-1], rows[8], rows[11], row(index=110), rows[6]],
              steps_b=[rows[8], row(), row(), row(index=110), rows[6]], weights=torch.ones(5))
    weights, _ = trainer.progress_weights(dict(steps=rows), mw, tok, 3.)
    assert weights.tolist() == [3.] * 10 + [1.] * 5
    assert mw["weights"].tolist() == [1., 3., 1., 1., 1.]


@pytest.mark.parametrize("categorical", [True, False])
def test_quest_progress_and_entity_scope(categorical):
    _, _, (step, _) = fixture()
    step.numeric["dense"][1][0, 108:116] = 0
    positions, entities = step.numeric["entity"]
    offset = 11 if categorical else 3
    attrs = np.zeros((len(positions), offset + 44), dtype=np.float32)
    attrs[0, 7 if categorical else 0] = 1. if categorical else 7/8
    step.numeric["entity"] = positions, attrs
    step.card_gid[:] = 0
    step.card_gid[0] = 42  # History, not an entity.
    assert not trainer.progress_step(step, {42})
    attrs[0, offset + 2] = 1.
    assert trainer.progress_step(step, {42})
    assert not trainer.progress_step(step, {42}, nzoth_pool_id=0)
    other = replace(step, numeric=dict(step.numeric, entity=(positions, attrs.copy())))
    other.numeric["entity"][1][0, offset + 8] = .25
    assert trainer.progress_divergent_pair(step, other, set())
    assert not trainer.progress_divergent_pair(step, other, set(), nzoth_pool_id=0)
    attrs[0, offset + 2] = 0.
    step.card_gid[positions[0]] = 42
    assert trainer.progress_divergent_pair(step, other, {42})


def test_dense_and_deck_progress_pairs():
    _, _, (a, b) = fixture()
    for step in (a, b):
        step.numeric["dense"][1][0, 108:116] = 0
        step.card_gid[:] = 0
    da, db = (s.numeric["dense"][1][0] for s in (a, b))
    for index in range(108, 114):
        da[index] = .5
        assert trainer.progress_step(a, set()) == (index not in (110, 111))
        assert trainer.progress_divergent_pair(a, b, set())
        db[index] = .5
        assert not trainer.progress_divergent_pair(a, b, set())
        da[index] = db[index] = 0
    a.card_gid[a.numeric["deck"][0][0]] = 42
    assert trainer.progress_step(a, set(), portal_ids={42})
    assert trainer.progress_divergent_pair(a, b, set(), portal_ids={42})
    db[114] = .5
    assert not trainer.progress_divergent_pair(a, b, set())
    assert trainer.progress_divergent_pair(a, b, set(), {42})


def test_progress_weights_and_losses():
    _, _, steps = fixture()
    quiet, dense = steps
    quiet.numeric["dense"][1][0, 108:116] = 0
    dense.numeric["dense"][1][0, 108:116] = 0
    dense.numeric["dense"][1][0, 111] = .25
    tok = V62Tokenizer(cards={"A": [17], "B": [18], "C": [20], "GLOBAL_COMPLETED_RITUALS": [21]})
    gid = catalog(tok).ids["GLOBAL_COMPLETED_RITUALS"]
    tagged = replace(quiet, card_gid=quiet.card_gid.copy())
    tagged.card_gid[quiet.numeric["entity"][0][0]] = gid
    train = dict(steps=[quiet, dense, tagged])
    original = torch.tensor([.5, 2., 1., 3.])
    mw = dict(steps_a=[quiet, dense, quiet, tagged], steps_b=[quiet, quiet, tagged, dense],
              weights=original)
    v, y = torch.tensor([.1, -.3, .9]), torch.tensor([1., 1., 0.])
    va, vb = torch.tensor([.2, -.2, .4, .7]), torch.zeros(4)
    pa, pb = torch.tensor([.5, .7, .4, .8]), torch.full((4,), .2)
    cli = ["--init-ckpt", "init", "--out-dir", "out", "--train-pts", "train", "--val-pt", "val",
           "--mw-pt", "pairs", "--mw-val-pt", "eval"]
    for bad in (".99", "nan", "inf"):
        with pytest.raises(SystemExit):
            trainer.parse_args(cli + ["--progress-sample-weight", bad])
    args = trainer.parse_args(cli)
    weights, mean = trainer.progress_weights(train, mw, tok, args.progress_sample_weight)
    assert weights is None and mean == 1 and mw["weights"] is original
    assert torch.equal(trainer.global_loss(v, y, weights, mean), torch.nn.functional.binary_cross_entropy_with_logits(v, y))
    baseline = trainer.multiworld_loss(va, vb, pa, pb, original, args)
    assert torch.equal(trainer.multiworld_loss(va, vb, pa, pb, mw["weights"], args), baseline)

    args = trainer.parse_args(cli + ["--progress-sample-weight", "3.5"])
    weights, mean = trainer.progress_weights(train, mw, tok, args.progress_sample_weight)
    torch.testing.assert_close(weights, torch.tensor([1., 1., 3.5]))
    assert mean == pytest.approx(5.5/3)
    # A homogeneous batch must still reflect its weight relative to the corpus.
    expected = torch.nn.functional.binary_cross_entropy_with_logits(v[2:], y[2:]) * 3.5 / mean
    torch.testing.assert_close(trainer.global_loss(v[2:], y[2:], weights[2:], mean), expected)
    expected_pairs = torch.tensor([.5, 7., 3.5, 10.5])
    torch.testing.assert_close(mw["weights"], expected_pairs)
    assert original.tolist() == [.5, 2., 1., 3.]
    weighted = trainer.multiworld_loss(va, vb, pa, pb, mw["weights"], args)
    assert not torch.equal(weighted, baseline)
    torch.testing.assert_close(weighted, trainer.multiworld_loss(va, vb, pa, pb, expected_pairs, args))


def test_seed_overlap_and_pair_metrics():
    train = dict(seeds=torch.tensor([1, 2]))
    val = dict(seeds=torch.tensor([2, 3]))
    with pytest.raises(ValueError, match="seed overlap"):
        trainer.check_seeds([train], [None, val], [])
    with pytest.raises(ValueError, match="Forbidden seed"):
        trainer.check_seeds([train], [], [(2, 2)])
    zero, one = torch.tensor([0., 0., 0.]), torch.tensor([1., -1., 0.])
    metrics = trainer.multiworld_metrics(one, zero, torch.tensor([.8, .8, .8]), torch.tensor([.2, .2, .2]))
    assert metrics["sign_acc"] == pytest.approx(.5)
    assert metrics["choice_regret_pp"] == pytest.approx(30.)
    assert metrics["pearson_r"] is None


@pytest.mark.parametrize("multiplier", [1., 3.5])
def test_tiny_two_stage_trainer(tmp_path, multiplier, capsys):
    tok, cfg, steps = fixture()
    if multiplier > 1:
        steps[0].numeric["dense"][1][0, 108:116] = 0
        steps[1].numeric["dense"][1][0, 108] = .5
    base = V622Model(cfg)
    save_init(tmp_path / "init.pt", base, tok, legacy=True)
    forbidden = 7120000
    for name, seeds in (("train1", [1, forbidden]), ("train2", [2, 3]), ("val", [10, 11])):
        torch.save(dict(steps=steps, y=torch.tensor([1., 0.]), seeds=torch.tensor(seeds)), tmp_path / f"{name}.pt")
    for name, seeds in (("mw", [4, forbidden]), ("mw_val", [20, 21]), ("extra", [30, 31])):
        torch.save(dict(steps_a=steps, steps_b=steps[::-1], p_a=torch.tensor([.8, .2]),
                        p_b=torch.tensor([.2, .8]), weights=torch.ones(2), seeds=torch.tensor(seeds),
                        n_worlds=torch.tensor([16, 16])), tmp_path / f"{name}.pt")
    out = tmp_path / "out"
    history = trainer.main(["--progress-sample-weight", str(multiplier),
                            "--init-ckpt", str(tmp_path / "init.pt"), "--out-dir", str(out),
                            "--train-pts", str(tmp_path / "train1.pt"), str(tmp_path / "train2.pt"),
                            "--val-pt", str(tmp_path / "val.pt"), "--mw-pt", str(tmp_path / "mw.pt"),
                            "--mw-val-pt", str(tmp_path / "mw_val.pt"), "--mw-val-extra-pt", str(tmp_path / "extra.pt"),
                            "--stage1-epochs", "1", "--stage2-epochs", "1", "--device", "cpu",
                            "--batch-size", "2", "--mw-batch-size", "1", "--grad-accum", "2"])
    assert [r["stage"] for r in history] == [0, 1, 2]
    summaries = [json.loads(line) for line in capsys.readouterr().out.splitlines()
                 if line.startswith('{"progress_sample_weight"')]
    expected = dict(progress_sample_weight=multiplier, progress_active_rows=1, progress_divergent_pairs=1)
    assert summaries == ([expected] if multiplier > 1 else [])
    assert history[1]["global_batches"] == 2 and history[1]["mw_batches"] == 0
    assert history[2]["global_batches"] == history[2]["mw_batches"] == 1
    assert history[2]["card_id_lr"] == pytest.approx(1e-4)
    assert history[0]["card_id_delta_max_norm"] == 0 < history[2]["card_id_delta_max_norm"]
    assert history[2]["mw_val_extra"]["pair_mse"] >= 0
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 3
    for name in ("best_mw.pt", "best_global.pt", "last.pt"):
        trained, _ = load_v62(out / name, None)
        for k, w in base.state_dict().items():
            if k.startswith(FROZEN):
                assert torch.equal(trained.state_dict()[k], w), k
        saved = torch.load(out / name, weights_only=False)
        assert saved["vlab_meta"]["seed_overlap"] == 0
        assert saved["vlab_meta"]["global_train_rows"] == 3
        assert saved["vlab_meta"]["mw_train_rows"] == 1
        if multiplier > 1:
            assert expected.items() <= saved["vlab_meta"].items()
        if name == "last.pt":
            assert saved["vlab_meta"]["epoch"] == 2
            assert torch.count_nonzero(trained.card_id_delta.weight[0]) == 0
        elif name == "best_global.pt":
            assert saved["vlab_meta"]["metrics"]["global_val"]["bce"] == min(r["global_val"]["bce"] for r in history)
        else:
            best = min((r["mw_val"]["choice_regret_pp"], r["mw_val"]["pair_mse"]) for r in history)
            metrics = saved["vlab_meta"]["metrics"]["mw_val"]
            assert (metrics["choice_regret_pp"], metrics["pair_mse"]) == best
