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


def test_tiny_two_stage_trainer(tmp_path):
    tok, cfg, steps = fixture()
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
    history = trainer.main(["--init-ckpt", str(tmp_path / "init.pt"), "--out-dir", str(out),
                            "--train-pts", str(tmp_path / "train1.pt"), str(tmp_path / "train2.pt"),
                            "--val-pt", str(tmp_path / "val.pt"), "--mw-pt", str(tmp_path / "mw.pt"),
                            "--mw-val-pt", str(tmp_path / "mw_val.pt"), "--mw-val-extra-pt", str(tmp_path / "extra.pt"),
                            "--stage1-epochs", "1", "--stage2-epochs", "1", "--device", "cpu",
                            "--batch-size", "2", "--mw-batch-size", "1", "--grad-accum", "2"])
    assert [r["stage"] for r in history] == [0, 1, 2]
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
        if name == "last.pt":
            assert saved["vlab_meta"]["epoch"] == 2
            assert torch.count_nonzero(trained.card_id_delta.weight[0]) == 0
        elif name == "best_global.pt":
            assert saved["vlab_meta"]["metrics"]["global_val"]["bce"] == min(r["global_val"]["bce"] for r in history)
        else:
            best = min((r["mw_val"]["choice_regret_pp"], r["mw_val"]["pair_mse"]) for r in history)
            metrics = saved["vlab_meta"]["metrics"]["mw_val"]
            assert (metrics["choice_regret_pp"], metrics["pair_mse"]) == best
