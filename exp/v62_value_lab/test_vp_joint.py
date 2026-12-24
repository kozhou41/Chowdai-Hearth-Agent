"""Synthetic CPU integration tests for the shared-backbone VP trainer."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2, catalog
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_pol_kl import visited_kl
from exp.v62.train_selfsearch_offline import completed_q_loss as offline_completed_q_loss
from . import train_mw_vp_joint as joint
from .common import load_pt
from .test_dual_mw import action
from .test_multiworld_train import make_tokenizer
from .test_value_lab import fixture, tiny_model


@pytest.fixture
def corpus(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(123)
        cards, _, game, sample = fixture()
        tokenizer = make_tokenizer(tmp_path, cards)
        tok = V62Tokenizer.load(tokenizer)
        cfg = replace(tiny_model(8).config, dueling_advantage=True, q_head=True,
                      canonical_hand_slot=False, vocab_size=272, max_seq_len=1024,
                      permute_pointers=True)
        model = V622Model(cfg).eval()
        encoding = {k: getattr(cfg, k) for k in (
            "n_card_tokens", "categorical", "canonical_hand_slot", "max_refs", "max_entities", "max_seq_len")}
        encoder = V622Encoder(tok, max_events=cfg.max_events, **encoding)
        alternate = deepcopy(sample)
        alternate["State"]["Dense128"][0] += 4.
        alternate["State"]["Tokens"][0]["Attrs"][0] += 4.
        value_steps = [encoder.encode_jsonl_step(game, dict(s, Actions=[])) for s in (sample, alternate)]
        pol_steps = [encoder.encode_jsonl_step(game, dict(s, Actions=acts)) for s, acts in (
            (sample, [action(0, "OOV"), action(5)]),
            (alternate, [action(0, "OOV"), action(5), action(2, "B")]))]
        with torch.no_grad():
            initial_logits = model(collate_steps_v2(pol_steps, tok))[0]
        ia = (initial_logits[:, 0] >= initial_logits[:, 1]).long()
        cat = catalog(tok)
        metadata = dict(encoding=encoding, oov={c: i for c, i in cat.ids.items() if i > cat.size})
        global_data = dict(steps=value_steps, y=torch.tensor([1., 0.]), **metadata)
        pairs = dict(p_a=torch.ones(2), p_b=torch.zeros(2), weights=torch.ones(2), **metadata)
        mw_data = dict(steps_a=value_steps, steps_b=list(reversed(value_steps)),
                       n_worlds=[4, 4], **pairs)
        pol_data = dict(steps=pol_steps, idx_a=ia, idx_b=1-ia, **pairs)
        files = {}
        for kind, data, first in (("global", global_data, 100), ("mw", mw_data, 200), ("pol", pol_data, 300)):
            for split, offset in (("train", 0), ("val", 10)):
                key = f"{kind}_{split}"
                files[key] = tmp_path / f"{key}.pt"
                torch.save(dict(data, seeds=[first+offset, first+offset+1]), files[key])
        anchor = tmp_path / "search_buf.pt"
        torch.save(dict(rows=[(s,) for s in pol_steps], **metadata), anchor)

        def checkpoint(name, m):
            path = tmp_path / name
            torch.save(dict(version=cfg.version, config=asdict(cfg), model=m.state_dict(),
                            tokenizer_path=str(tokenizer)), path)
            return path

        init = checkpoint("init.pt", model)
        ref = deepcopy(model)
        with torch.no_grad():
            ref.policy_head[-1].weight.mul_(-20.)
        ref_path = checkpoint("reference.pt", ref)
        args = ["--init-ckpt", str(init), "--device", "cpu", "--no-bf16",
                "--train-pt", str(files["global_train"]), "--val-pt", str(files["global_val"]),
                "--mw-value-pt", str(files["mw_train"]), "--mw-value-val-pt", str(files["mw_val"]),
                "--mw-pol-pt", str(files["pol_train"]), "--mw-pol-val-pt", str(files["pol_val"]),
                "--anchor-buf", str(anchor), "--batch-size", "1", "--val-batch-size", "2",
                "--global-epochs", "1", "--joint-epochs", "2", "--lr", ".0005", "--min-lr", ".0005"]
        yield dict(args=args, model=model, ref=ref, ref_path=ref_path, tok=tok,
                   pol_steps=pol_steps, pol_data=pol_data, files=files)
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("scope,blocks", [("heads", 0), ("last2", 2), ("last4", 4), ("all_game", 5)])
def test_joint_scope(scope, blocks):
    model = V622Model(replace(tiny_model(8).config, n_game_layers=5))
    joint.set_scope(model, scope)
    for name, p in model.named_parameters():
        if name.startswith(joint.JOINT_FROZEN):
            assert not p.requires_grad
        if name.startswith(("policy_head.", "value_head.", "macro_value_head.", "macro_res_scale")):
            assert p.requires_grad
    assert sum(any(p.requires_grad for p in block.parameters()) for block in model.game_blocks) == blocks
    assert model.norm.weight.requires_grad == (scope != "heads")
    for name in ("numeric", "src_card_proj", "tgt_card_proj", "ent_proj", "src_ent_proj", "tgt_ent_proj"):
        assert all(p.requires_grad == (scope == "all_game") for p in getattr(model, name).parameters())
    assert model.card_scale.requires_grad == (scope == "all_game")


def test_joint_training(corpus, tmp_path):
    out = tmp_path / "joint"
    summary = joint.main(corpus["args"] + ["--out-dir", str(out), "--max-kl-to-init", ".05",
                                          "--grad-accum", "2"])
    records = summary["epochs"]
    assert [r["phase"] for r in records] == ["init", "global", "joint", "joint"]
    assert not summary["stopped_early"]
    assert records[0]["pol_kl_ref"] == pytest.approx(0., abs=1e-7)
    assert records[0]["anchor_kl_ref"] == pytest.approx(0., abs=1e-7)
    assert records[0]["pol_eu_gain_vs_ref_pp"] == 0.
    assert records[0]["pol_top1_agree"] == 1.
    assert summary["config"]["logit_scale"] == 30.
    eligible = [r for r in records if r["pol_kl_ref"] <= .05]
    best_record = min(eligible, key=lambda r: r["criterion"])
    assert summary["best_epoch"] == best_record["epoch"]
    assert summary["best_loss"] == best_record["criterion"]
    for r in records:
        assert r["criterion"] == pytest.approx(r["val_bce"]+r["mw_val_loss"]+.1*r["pol_rank_loss"])
        assert {"val_brier", "val_auc", "mw_val_acc_w", "mw_val_eu_pp", "pol_pair_acc_w",
                "pol_pair_acc_sig", "pol_eu_pp", "anchor_kl_ref"} <= r.keys()
    assert json.loads((out / "summary.json").read_text()) == summary
    assert [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()] == records

    initial = dict(corpus["model"].named_parameters())
    best, _ = load_v62(out / "best.pt", None)
    final, _ = load_v62(out / "final.pt", None)
    for checkpoint in (best, final):
        for name, param in checkpoint.named_parameters():
            if name.startswith(joint.JOINT_FROZEN):
                assert torch.equal(param, initial[name]), name
    for prefix in ("value_head.", "policy_head.", "game_blocks.", "numeric.", "ent_proj."):
        assert any(not torch.equal(param, initial[name]) for name, param in final.named_parameters()
                   if name.startswith(prefix)), prefix
    assert load_pt(out / "best.pt")["vp_meta"]["epoch"] == summary["best_epoch"]


def test_reference_checkpoint(corpus, tmp_path):
    out = tmp_path / "reference"
    summary = joint.main(corpus["args"] + ["--ref-policy-ckpt", str(corpus["ref_path"]),
                                          "--out-dir", str(out), "--global-epochs", "0",
                                          "--joint-epochs", "0", "--max-kl-to-init", "10",
                                          "--save-best-only"])
    batch = collate_steps_v2(corpus["pol_steps"], corpus["tok"])
    with torch.no_grad():
        ref = F.log_softmax(corpus["ref"](batch)[0].float()*30., -1)
        cur = F.log_softmax(corpus["model"](batch)[0].float()*30., -1)
    valid = ref.isfinite()
    expected = (ref.exp()*(ref-cur).masked_fill(~valid, 0)).sum(-1).mean().item()
    assert expected > 1e-6
    record = summary["epochs"][0]
    assert record["pol_kl_ref"] == pytest.approx(expected, abs=1e-6)
    assert record["anchor_kl_ref"] == pytest.approx(expected, abs=1e-6)
    data = corpus["pol_data"]
    rows = torch.arange(len(data["steps"]))
    def eu(lp):
        pick = lp[rows, data["idx_a"]] >= lp[rows, data["idx_b"]]
        return torch.where(pick, data["p_a"], data["p_b"]).mean().item()*100
    assert record["pol_eu_gain_vs_ref_pp"] == pytest.approx(eu(cur)-eu(ref))
    assert summary["config"]["ref_policy_ckpt"] == str(corpus["ref_path"])
    assert summary["best_epoch"] == 0
    assert {p.name for p in out.glob("*.pt")} == {"best.pt"}
    rejected = tmp_path / "rejected"
    summary = joint.main(corpus["args"] + ["--ref-policy-ckpt", str(corpus["ref_path"]),
                                          "--out-dir", str(rejected), "--max-kl-to-init", str(expected/4),
                                          "--save-best-only"])
    assert summary["best_epoch"] is None and summary["stopped_early"]
    assert len(summary["epochs"]) == 1 and not (rejected / "best.pt").exists()


def test_kl_rail(corpus, tmp_path):
    out = tmp_path / "rail"
    summary = joint.main(corpus["args"] + ["--out-dir", str(out), "--max-kl-to-init", "1e-8",
                                          "--lr", ".005", "--min-lr", ".005", "--save-best-only"])
    assert summary["best_epoch"] == 0
    assert summary["stopped_early"]
    assert len(summary["epochs"]) == 2
    assert summary["epochs"][-1]["pol_kl_ref"] > 2.5e-8
    best, _ = load_v62(out / "best.pt", None)
    assert all(torch.equal(p, best.state_dict()[k]) for k, p in corpus["model"].state_dict().items())


@pytest.mark.parametrize("train_key,val_key", [
    ("global_train", "pol_val"), ("mw_train", "global_val"), ("pol_train", "mw_val"),
    ("pol_train", "pol_val")])
def test_seed_overlap(corpus, tmp_path, train_key, val_key):
    files = corpus["files"]
    data = load_pt(files[val_key])
    data["seeds"] = load_pt(files[train_key])["seeds"]
    torch.save(data, files[val_key])
    with pytest.raises(ValueError, match="seed overlap"):
        joint.main(corpus["args"] + ["--out-dir", str(tmp_path / "overlap")])


def test_epoch_plans(corpus, tmp_path):
    a = joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path / "plans")])
    files = corpus["files"]
    train, mw, pol = (load_pt(files[key]) for key in ("global_train", "mw_train", "pol_train"))
    anchor = dict(steps=corpus["pol_steps"])
    plans = joint.epoch_plans(a, train, mw, pol, anchor, random.Random(a.seed))
    assert [phase for phase, _ in plans] == ["global", "joint", "joint"]
    assert [kind for kind, _ in plans[0][1]] == ["global", "global", "anchor"]
    for _, plan in plans[1:]:
        assert [kind for kind, _ in plan] == ["mw", "global", "global", "policy", "anchor"]*2
        for kind in ("mw", "policy"):
            assert sorted(i for k, ix in plan if k == kind for i in ix) == [0, 1]


def test_optional_corpora(corpus, tmp_path):
    args = corpus["args"].copy()
    for flag in ("--train-pt", "--val-pt", "--anchor-buf"):
        i = args.index(flag)
        del args[i:i+2]
    out = tmp_path / "mw-only"
    summary = joint.main(args + ["--out-dir", str(out), "--global-epochs", "0",
                                 "--joint-epochs", "1", "--batch-size", "2", "--save-best-only"])
    assert len(summary["epochs"]) == 2
    for record in summary["epochs"]:
        assert "val_bce" not in record and "anchor_kl_ref" not in record
        assert record["criterion"] == pytest.approx(record["mw_val_loss"]+.1*record["pol_rank_loss"])
    assert (out / "best.pt").is_file()


@pytest.mark.parametrize("key", ["global_val", "mw_train", "pol_val"])
def test_encoding_mismatch(corpus, tmp_path, key):
    path = corpus["files"][key]
    data = load_pt(path)
    data["encoding"]["categorical"] = False
    torch.save(data, path)
    with pytest.raises(ValueError, match="encoding mismatch"):
        joint.main(corpus["args"] + ["--out-dir", str(tmp_path / "encoding")])


def add_shard(args, flag, path):
    args = args.copy()
    args.insert(args.index(flag)+2, str(path))
    return args


def second_shard(corpus, tmp_path, kind):
    data = load_pt(corpus["files"][kind+"_train"])
    data.update(p_a=torch.tensor([.2, .4]), p_b=torch.tensor([.8, .6]),
                weights=torch.tensor([2., 3.]), seeds=[400, 401] if kind == "mw" else [500, 501])
    if kind == "mw":
        data["n_worlds"] = [7, 9]
    else:
        data["idx_a"], data["idx_b"] = data["idx_b"], data["idx_a"]
    data["oov"] = {"SECOND_"+card: gid for card, gid in data["oov"].items()}
    path = tmp_path / (kind+"_second.pt")
    torch.save(data, path)
    return path, data


def test_multiworld_shards(corpus, tmp_path):
    args = corpus["args"]
    for kind, flag in (("mw", "--mw-value-pt"), ("pol", "--mw-pol-pt")):
        first = corpus["files"][kind+"_train"]
        second, raw = second_shard(corpus, tmp_path, kind)
        args = add_shard(args, flag, second)
        tok = corpus["tok"]
        data = joint.load_multiworld([first, second], tok, corpus["model"].config, policy=kind == "pol")
        original = load_pt(first)
        extra_keys = ("idx_a", "idx_b") if kind == "pol" else ("n_worlds",)
        for key in ("p_a", "p_b", "weights", "seeds", *extra_keys):
            expected = torch.cat([torch.as_tensor(part[key]) for part in (original, raw)])
            assert torch.equal(torch.as_tensor(data[key]), expected)
        for key in (("steps",) if kind == "pol" else ("steps_a", "steps_b")):
            assert len(data[key]) == 4
            checked_oov = False
            for i, (step, source) in enumerate(zip(data[key], original[key]+raw[key])):
                assert step.value_pos == source.value_pos
                for field in ("card_gid", "src_gid", "tgt_gid"):
                    expected = getattr(source, field).copy()
                    shard_oov = original["oov"] if i < len(original[key]) else raw["oov"]
                    for card, gid in shard_oov.items():
                        mask = getattr(source, field) == gid
                        expected[mask] = catalog(tok).ids[card]
                        checked_oov |= bool(mask.any())
                    assert (getattr(step, field) == expected).all()
            if key == "steps":
                assert checked_oov
    out = tmp_path / "shards"
    summary = joint.main(args + ["--out-dir", str(out), "--global-epochs", "0", "--joint-epochs", "1"])
    for kind, key in (("mw", "mw_value_pt"), ("pol", "mw_pol_pt")):
        expected = [str(corpus["files"][kind+"_train"]), str(tmp_path / (kind+"_second.pt"))]
        assert summary["config"][key] == expected
        assert load_pt(out / "final.pt")["vp_meta"][key] == expected


@pytest.mark.parametrize("tensor_shards", [(False, False), (True, True), (True, False), (False, True)])
def test_value_shard_metadata_types(corpus, tmp_path, tensor_shards):
    first = corpus["files"]["mw_train"]
    second, raw = second_shard(corpus, tmp_path, "mw")
    tok, cfg = corpus["tok"], corpus["model"].config
    for path, part, use_tensor in zip((first, second), (load_pt(first), raw), tensor_shards):
        if use_tensor:
            for key in ("seeds", "n_worlds"):
                part[key] = torch.tensor(part[key])
            torch.save(part, path)
        single = joint.load_multiworld([path], tok, cfg)
        for key in ("seeds", "n_worlds"):
            assert type(single[key]) is type(part[key])
            assert torch.equal(torch.as_tensor(single[key]), torch.as_tensor(part[key]))
    data = joint.load_multiworld([first, second], tok, cfg)
    for key, expected in (("seeds", [200, 201, 400, 401]), ("n_worlds", [4, 4, 7, 9])):
        assert isinstance(data[key], torch.Tensor if any(tensor_shards) else list)
        assert torch.equal(torch.as_tensor(data[key]), torch.tensor(expected))


@pytest.mark.parametrize("kind,flag,val_key", [("mw", "--mw-value-pt", "pol_val"),
                                               ("pol", "--mw-pol-pt", "mw_val")])
@pytest.mark.parametrize("issue", ["seed", "encoding"])
def test_later_shard_rejected(corpus, tmp_path, kind, flag, val_key, issue):
    path, data = second_shard(corpus, tmp_path, kind)
    if issue == "seed":
        data["seeds"][1] = load_pt(corpus["files"][val_key])["seeds"][1]
    else:
        data["encoding"]["categorical"] = not data["encoding"]["categorical"]
    torch.save(data, path)
    args = add_shard(corpus["args"], flag, path)
    with pytest.raises(ValueError, match="seed overlap" if issue == "seed" else "encoding mismatch"):
        joint.main(args + ["--out-dir", str(tmp_path / "rejected-shard")])


def search_buffer(corpus, path, meta_seeds=(600, 601), extra=(), **metadata):
    a, b = deepcopy(corpus["pol_steps"])
    rows = [(a, None, None, None, None, None, [.1, .8], [True, True]),
            (b, None, None, None, None, None, [.9, float("nan"), .2], [True, False, True])]
    rows.extend(extra)
    data = dict(rows=rows, meta=[dict(seed=s) for s in meta_seeds],
                encoding=corpus["pol_data"]["encoding"], oov=corpus["pol_data"]["oov"])
    data.update(metadata)
    torch.save(data, path)
    return path


def test_search_forward_and_training(corpus, tmp_path):
    path = search_buffer(corpus, tmp_path / "search-train.pt")
    held = search_buffer(corpus, tmp_path / "search-val.pt", meta_seeds=(700, 701))
    args = corpus["args"] + ["--out-dir", str(tmp_path / "search-run"), "--search-pol-buf", str(path),
                             "--search-pol-val-buf", str(held), "--search-pol-weight", ".7",
                             "--global-epochs", "0", "--joint-epochs", "1", "--batch-size", "2",
                             "--mw-soft-weight", "0", "--mw-pair-weight", "0", "--pol-rank-weight", "0",
                             "--pol-kl-weight", "0", "--anchor-kl-weight", "0", "--weight-decay", "0"]
    a = joint.parse_args(args)
    model, tok = deepcopy(corpus["model"]), corpus["tok"]
    rows, seeds = joint.load_search_rows({path}, tok, model.config)
    assert seeds == {600, 601}
    data = joint.search_dataset(rows, 0, random.Random(0))
    joint.set_scope(model, "all_game")
    model.train()
    forwards = []
    hook = model.register_forward_hook(lambda *unused: forwards.append(model.training))
    kl, logits, q, vis = joint.search_forward(model, tok, data, [0, 1], torch.device("cpu"), a, 30.)
    hook.remove()
    assert forwards == [False]
    assert vis.tolist() == [[True, True, False], [True, False, True]]
    assert q[~vis].isneginf().all()
    assert torch.isfinite(kl).all()
    (a.search_pol_weight*kl.mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.policy_head.parameters())
    assert all(p.grad is None for n, p in model.named_parameters() if n.startswith(joint.JOINT_FROZEN))

    with torch.no_grad():
        # Independent calculation using the visited-only trainer's objective and metrics.
        batch = collate_steps_v2(corpus["pol_steps"], tok)
        raw = corpus["model"](batch)[0].float()*30.
        expected_q = torch.tensor([[.1, .8, -torch.inf], [.9, -torch.inf, .2]])
        expected_vis = expected_q.isfinite()
        expected_kl = visited_kl(raw, expected_q, expected_vis, a.search_pol_tau)
        pick = raw.masked_fill(~expected_vis, -torch.inf).argmax(-1)
        regret = 100*(expected_q.max(-1).values-expected_q[torch.arange(2), pick])
    summary = joint.main(args)
    record = summary["epochs"][0]
    assert record["search_val_kl"] == pytest.approx(expected_kl.mean().item(), abs=1e-6)
    assert record["search_top1_acc"] == pytest.approx((pick == expected_q.argmax(-1)).float().mean().item())
    assert record["search_q_regret_pp"] == pytest.approx(regret.mean().item())
    assert len(summary["epochs"]) == 2
    assert all(torch.isfinite(torch.tensor(r["search_val_kl"])) for r in summary["epochs"])
    assert summary["config"]["search_pol_buf"] == [str(path)]
    assert summary["config"]["search_pol_val_buf"] == [str(held)]
    final, _ = load_v62(a.out_dir / "final.pt", None)
    original = dict(corpus["model"].named_parameters())
    assert all(torch.equal(p, original[n]) for n, p in final.named_parameters() if n.startswith(joint.JOINT_FROZEN))
    assert any(not torch.equal(p, original[n]) for n, p in final.named_parameters() if n.startswith("policy_head."))


def test_search_filter_and_oov(corpus, tmp_path):
    step = corpus["pol_steps"][0]
    extra = [(step, None, None, None, None, None, [0., 1.], [True, False]),
             (step, None, None, None, None, None, [float("inf"), 1.], [True, True])]
    first = search_buffer(corpus, tmp_path / "a.pt", meta_seeds=(600, 601, 602, 603), extra=extra)
    second = search_buffer(corpus, tmp_path / "b.pt", meta_seeds=(604, 605),
                           oov={"SEARCH_"+card: gid for card, gid in corpus["pol_data"]["oov"].items()})
    tok, cfg = corpus["tok"], corpus["model"].config
    rows, seeds = joint.load_search_rows({second, first}, tok, cfg)
    assert len(rows) == 4 and seeds == set(range(600, 606))
    assert torch.isnan(rows[1][1][1]) and not rows[1][2][1]
    original = load_pt(second)
    checked_oov = False
    for (step, _, _), raw in zip(rows[2:], original["rows"]):
        for card, gid in original["oov"].items():
            for field in ("card_gid", "src_gid", "tgt_gid"):
                mask = getattr(raw[0], field) == gid
                checked_oov |= bool(mask.any())
                assert (getattr(step, field)[mask] == catalog(tok).ids[card]).all()
    assert checked_oov
    sampled = joint.search_dataset(rows, 3, random.Random(0))
    assert len({id(s) for s in sampled["steps"]}) == 3
    assert [id(s) for s in sampled["steps"]] == [id(r[0]) for r in random.Random(0).sample(rows, 3)]
    data = load_pt(second)
    data["rows"].append((deepcopy(data["rows"][0][0]), None, None, None, None, None, [1.], [True]))
    torch.save(data, second)
    with pytest.raises(ValueError, match="Action count mismatch"):
        joint.load_search_rows({second}, tok, cfg)
    data["encoding"]["categorical"] = not cfg.categorical
    torch.save(data, second)
    with pytest.raises(ValueError, match="encoding mismatch"):
        joint.load_search_rows({second}, tok, cfg)


def test_search_replay_without_metadata(corpus, tmp_path):
    # Replay writers only declare OOV mappings, not seeds or encoding.
    directory = tmp_path / "replay"
    directory.mkdir()
    path = search_buffer(corpus, directory / "search_buf.pt")
    buf = load_pt(path)
    del buf["encoding"], buf["meta"]
    torch.save(buf, path)
    rows, seeds = joint.load_search_rows(joint.paths([directory]), corpus["tok"], corpus["model"].config)
    assert len(rows) == 2 and not seeds
    buf["rows"] = [(*r[:7], [False]*len(r[7])) for r in buf["rows"]]
    torch.save(buf, path)
    rows, _ = joint.load_search_rows({path}, corpus["tok"], corpus["model"].config)
    with pytest.raises(ValueError, match="No usable search rows"):
        joint.search_dataset(rows, 0, random.Random(0))


@pytest.mark.parametrize("metadata,expected", [
    ({}, set()),
    (dict(seeds=None, meta=None), set()),
    (dict(seeds=None, meta=[None, {}, dict(seed=None), dict(seed=42)]), {42}),
    (dict(seeds=torch.tensor([2]), meta=dict(seed=0, seeds=[3, 4])), {0, 2, 3, 4}),
    (dict(meta=dict(seed=None, seeds=None)), set()),
])
def test_buffer_seed_metadata(metadata, expected):
    rows = [(None, 700, dict(seed=None)), (None, 701), (None, 702, {})]
    assert joint.buffer_seeds(dict(rows=rows, **metadata)) == expected


@pytest.mark.parametrize("source", ["step", "row"])
@pytest.mark.parametrize("case", ["filtered_search", "subsampled_anchor"])
def test_row_seed_leakage(corpus, tmp_path, source, case):
    first = search_buffer(corpus, tmp_path / "search-train.pt")
    held = search_buffer(corpus, tmp_path / "search-val.pt", meta_seeds=(700, 701))
    args = corpus["args"] + ["--out-dir", str(tmp_path / "row-leak"), "--search-pol-buf", str(first),
                             "--search-pol-val-buf", str(held), "--search-pol-weight", "1",
                             "--search-pol-max-rows", "1", "--anchor-max-rows", "1"]
    if case == "filtered_search":
        path = first
        buf = load_pt(path)
        row = deepcopy(buf["rows"][0])
        buf["rows"].append((*row[:7], [True, False]))
        idx = len(buf["rows"]) - 1
    else:
        path = args[args.index("--anchor-buf") + 1]
        buf = load_pt(path)
        idx = 1 - random.Random(joint.parse_args(args).seed).sample(range(2), 1)[0]
    buf["seeds"] = buf["meta"] = None
    row = buf["rows"][idx]
    if source == "step":
        row[0].seed = 700
    else:
        buf["rows"][idx] = (*row, dict(seed=700))
    torch.save(buf, path)
    with pytest.raises(ValueError, match="seed overlap"):
        joint.main(args)


@pytest.mark.parametrize("case", ["path", "search_seed", "train_seed", "val_seed", "anchor_seed", "cross_path"])
def test_search_leakage(corpus, tmp_path, case):
    first = search_buffer(corpus, tmp_path / "search-train.pt")
    held = search_buffer(corpus, tmp_path / "search-val.pt", meta_seeds=(700, 701))
    if case == "path":
        # Different spelling of the same resolved path.
        (first.parent / "sub").mkdir()
        held = first.parent / "sub" / ".." / first.name
    elif case == "search_seed":
        # Seed from an unusable row in a later file must still be checked.
        step = corpus["pol_steps"][0]
        later = search_buffer(corpus, tmp_path / "later.pt", meta_seeds=(800, 801, 700),
                              extra=[(step, None, None, None, None, None, [0., 1.], [True, False])])
    elif case == "train_seed":
        search_buffer(corpus, held, meta_seeds=(700, 201))
    elif case == "val_seed":
        search_buffer(corpus, first, seeds=[311])
    elif case == "anchor_seed":
        anchor = corpus["args"][corpus["args"].index("--anchor-buf")+1]
        buf = load_pt(anchor)
        buf["meta"] = [dict(seed=700), dict(seed=800)]
        torch.save(buf, anchor)
    else:
        held = corpus["files"]["pol_train"]
    args = corpus["args"] + ["--out-dir", str(tmp_path / "leak"), "--search-pol-buf", str(first)]
    if case == "search_seed":
        args.append(str(later))
    args += ["--search-pol-val-buf", str(held), "--search-pol-weight", "1", "--search-pol-max-rows", "1"]
    with pytest.raises(ValueError, match="path overlap" if case in ("path", "cross_path") else "seed overlap"):
        joint.main(args)


@pytest.mark.parametrize("weight,count", [(0., 1), (1., 0), (1., 2)])
def test_search_schedule(corpus, tmp_path, weight, count):
    a = joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path / "plan"),
                                           "--search-pol-weight", str(weight), "--search-pol-batches", str(count)])
    train, mw, pol = (load_pt(corpus["files"][k]) for k in ("global_train", "mw_train", "pol_train"))
    anchor = dict(steps=corpus["pol_steps"])
    baseline_rng, search_rng = random.Random(a.seed), random.Random(a.seed)
    baseline = joint.epoch_plans(a, train, mw, pol, anchor, baseline_rng)
    plans = joint.epoch_plans(a, train, mw, pol, anchor, search_rng, anchor)
    if weight == 0 or count == 0:
        assert plans == baseline and baseline_rng.getstate() == search_rng.getstate()
    else:
        assert plans[0] == baseline[0]
        for _, plan in plans[1:]:
            assert [kind for kind, _ in plan] == (["mw", "global", "global", "policy", "anchor"]+ ["search_pol"]*count)*2


def test_inactive_search_training(corpus, tmp_path):
    args = corpus["args"] + ["--global-epochs", "0", "--joint-epochs", "1"]
    baseline = tmp_path / "baseline"
    joint.main(args + ["--out-dir", str(baseline)])
    held = search_buffer(corpus, tmp_path / "held.pt", meta_seeds=(700, 701),
                         oov={"HELD_"+card: gid for card, gid in corpus["pol_data"]["oov"].items()})
    missing = tmp_path / "nonexistent.pt"
    for weight, count in ((0, 1), (1, 0)):
        out = tmp_path / f"inactive-{weight}-{count}"
        summary = joint.main(args + ["--out-dir", str(out), "--search-pol-buf", str(missing),
                                     "--search-pol-val-buf", str(held), "--search-pol-max-rows", "1",
                                     "--search-pol-weight", str(weight), "--search-pol-batches", str(count)])
        assert "search_val_kl" in summary["epochs"][-1]
        prev, final = (load_pt(p / "final.pt")["model"] for p in (baseline, out))
        assert all(torch.equal(prev[k], final[k]) for k in prev)
        assert summary["config"]["mw_value_pt"] == str(corpus["files"]["mw_train"])
        assert summary["config"]["mw_pol_pt"] == str(corpus["files"]["pol_train"])


@pytest.mark.parametrize("guard,expected", [("pol", (True, False)), ("anchor", (False, True))])
def test_guard_selection(corpus, tmp_path, guard, expected):
    a = joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path / "guard"), "--kl-guard-metric", guard])
    assert joint.kl_guard(dict(pol_kl_ref=.05, anchor_kl_ref=.13), a) == expected
    assert joint.kl_guard(dict(pol_kl_ref=.125, anchor_kl_ref=.125), a) == (False, False)
    a.max_kl_to_init = 0.
    assert joint.kl_guard(dict(pol_kl_ref=.1, anchor_kl_ref=.1), a) == (False, False)


def test_anchor_guard_integration(corpus, tmp_path, monkeypatch):
    original = joint.reference_batch

    def different_drifts(data, ix, logits):
        kl, ref = original(data, ix, logits)
        if "idx_a" not in data:
            kl = kl + .2
        return kl, ref

    monkeypatch.setattr(joint, "reference_batch", different_drifts)
    args = corpus["args"] + ["--save-best-only", "--global-epochs", "0", "--joint-epochs", "1"]
    pol = joint.main(args + ["--out-dir", str(tmp_path / "pol-guard")])
    assert pol["best_epoch"] is not None and len(pol["epochs"]) == 2 and not pol["stopped_early"]
    out = tmp_path / "anchor-guard"
    anchor = joint.main(args + ["--out-dir", str(out), "--kl-guard-metric", "anchor"])
    assert anchor["best_epoch"] is None and anchor["stopped_early"] and len(anchor["epochs"]) == 1
    assert not (out / "best.pt").exists()


def test_missing_anchor_guard(corpus, tmp_path, capsys):
    args = corpus["args"].copy()
    i = args.index("--anchor-buf")
    del args[i:i+2]
    with pytest.raises(SystemExit) as exc:
        joint.parse_args(args + ["--out-dir", str(tmp_path / "guard"), "--kl-guard-metric", "anchor"])
    assert exc.value.code == 2 and "requires --anchor-buf" in capsys.readouterr().err


@pytest.mark.parametrize("flag,value", [("--search-pol-tau", "0"), ("--search-pol-tau", "nan"),
                                         ("--search-pol-weight", "-1"), ("--search-pol-batches", "-1"),
                                         ("--search-pol-max-rows", "-1")])
def test_invalid_search_args(corpus, tmp_path, flag, value):
    with pytest.raises(SystemExit) as exc:
        joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path / "invalid"), flag, value])
    assert exc.value.code == 2


@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("norm", ["none", "minmax"])
@pytest.mark.parametrize("fallback", [True, False])
def test_completed_q_matches_offline(mix, norm, fallback):
    a = SimpleNamespace(cq_use_v_mix=mix, cq_norm=norm, cq_c_visit=10., cq_c_scale=.7,
                        cq_norm_eps=.01, student_scale=3., cq_weight=1.)
    valid = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0],
                          [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    vis = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 0], [0, 0, 0, 0],
                        [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    q = torch.tensor([[.3, float("nan"), -.2, float("inf")], [-1., .5, 1., 0.],
                      [0., 1., 2., 3.], [.4, 0., 0., 0.], [0., 0., 0., 0.]])
    rng = torch.Generator().manual_seed(77)
    scores = torch.randn(q.shape, generator=rng).requires_grad_()
    ref = torch.randn(q.shape, generator=rng).masked_fill(~valid, -torch.inf)
    ref_lp = F.log_softmax((ref*a.student_scale).masked_fill(~valid.any(-1, keepdim=True), 0.), -1)
    ref_lp = ref_lp.masked_fill(~valid, -torch.inf)
    max_n, sum_n = (None, None) if fallback else (torch.tensor([8., 2., 0., 3., 0.]),
                                                torch.tensor([12., 2., 0., 3., 0.]))
    actual = joint.completed_q_loss(scores*a.student_scale, ref_lp, q, valid, vis, max_n, sum_n, a)
    expected = offline_completed_q_loss(scores, ref, q, valid, vis, max_n, sum_n, a)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert actual[:2].min() > 0 and actual[2:].eq(0).all()
    actual.sum().backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[~valid].eq(0).all() and scores.grad[2:].eq(0).all()
    assert scores.grad[0, 1] != 0  # Completed-Q trains on unvisited legal actions, too.


def test_visit_counts(corpus, tmp_path):
    path = search_buffer(corpus, tmp_path / "visits.pt", meta=[dict(visits=[7, 3]), dict(visits=np.array([5, 0, 9]))])
    tok, cfg = corpus["tok"], corpus["model"].config
    rows, _ = joint.load_search_rows({path}, tok, cfg, return_visits=True)
    assert [r[3:] for r in rows] == [(7, 10), (9, 14)]
    assert all(type(n) is int for r in rows for n in r[3:])
    dataset = joint.search_dataset(rows, 1, random.Random(2))
    assert dataset["max_n"].tolist() == [7] and dataset["sum_n"].tolist() == [10]
    buf = load_pt(path)
    for meta, expected in (
        ([dict(visits=[]), dict(visits=np.array([]))], [(0, 0), (0, 0)]),
        ([dict(visits=[7, 3, 5]), dict(visits=np.array([9]))], [(7, 15), (9, 9)]),
        (None, [(2, 2), (2, 2)]),
        ([dict(visits=[7, 3])], [(2, 2), (2, 2)]),
        (dict(visits=[7, 3]), [(2, 2), (2, 2)]),
        ([{}, None], [(2, 2), (2, 2)]),
    ):
        buf["meta"] = meta
        torch.save(buf, path)
        rows, _ = joint.load_search_rows({path}, tok, cfg, return_visits=True)
        assert [r[3:] for r in rows] == expected

    # An invalid visited action must not enter completed-Q fallback counts.
    del buf["meta"]
    buf["rows"][1][0].action_pos[1] = -1
    buf["rows"][1][7][1] = True
    buf["rows"][0][7][0] = False
    torch.save(buf, path)
    rows, _ = joint.load_search_rows({path}, tok, cfg, return_visits=True, min_visited=1)
    assert [r[3:] for r in rows] == [(1, 1), (2, 2)]


@pytest.mark.parametrize("bad_q", [float("nan"), float("inf"), -float("inf")])
def test_default_search_rejects_nonfinite_invalid_visited_q(corpus, tmp_path, bad_q):
    path = search_buffer(corpus, tmp_path / "search.pt")
    tok, cfg = corpus["tok"], corpus["model"].config
    buf = load_pt(path)
    buf["rows"][1][0].action_pos[1] = -1
    buf["rows"][1][6][1] = bad_q
    buf["rows"][1][7][1] = True
    torch.save(buf, path)
    rows, _ = joint.load_search_rows({path}, tok, cfg)
    assert len(rows) == 1 and len(rows[0]) == 3
    assert rows[0][2].tolist() == [True, True]
    rows, _ = joint.load_search_rows({path}, tok, cfg, min_visited=1)
    assert len(rows) == 2 and len(rows[1]) == 3

    buf["rows"][1][6][1] = .4
    torch.save(buf, path)
    assert len(joint.load_search_rows({path}, tok, cfg)[0]) == 2
    buf["rows"][1][7][0] = False
    torch.save(buf, path)
    assert len(joint.load_search_rows({path}, tok, cfg)[0]) == 1


@pytest.mark.parametrize("mode", ["visited_kl", "completed_q"])
def test_search_ref_kl_and_gradients(corpus, tmp_path, mode):
    path = search_buffer(corpus, tmp_path / "search.pt", meta=[dict(visits=[9, 2]), dict(visits=[6, 0, 3])])
    buf = load_pt(path)
    buf["rows"][1][0].action_pos[1] = -1
    torch.save(buf, path)
    model, tok = deepcopy(corpus["model"]), corpus["tok"]
    a = joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path / "ref"), "--search-pol-mode", mode,
                                          "--search-pol-weight", ".7", "--search-ref-kl-weight", ".4"])
    data = joint.search_dataset(joint.load_search_rows({path}, tok, model.config, return_visits=True)[0], 0, random.Random(0))
    device = torch.device("cpu")
    joint.cache_reference(corpus["ref"], tok, data, device, a, 30., 2)
    batch = collate_steps_v2(data["steps"], tok)
    with torch.no_grad():
        raw_ref = corpus["ref"](batch)[0].float()*30.
        expected_ref = F.log_softmax(raw_ref, -1)
    assert torch.equal(joint.search_reference(data, [0, 1], raw_ref), expected_ref)
    joint.set_scope(model, "all_game")
    distill, logits, q, vis, valid = joint.search_forward(model, tok, data, [0, 1], device, a, 30., return_valid=True)
    expected_kl = (expected_ref.exp()*(expected_ref-F.log_softmax(logits, -1)).masked_fill(~valid, 0.)).sum(-1).mean()
    assert expected_kl > 0
    loss = joint.search_loss(model, tok, data, [0, 1], device, a, 30.)
    assert loss.item() == pytest.approx((.7*distill.mean()+.4*expected_kl).item(), abs=1e-6)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.policy_head.parameters())
    torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.001).step()
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters() if not p.requires_grad)


def test_completed_q_training_metrics(corpus, tmp_path):
    train = search_buffer(corpus, tmp_path / "search-train.pt")
    held = search_buffer(corpus, tmp_path / "search-val.pt", meta=[dict(seed=700, visits=[7, 3]),
                                                                  dict(seed=701, visits=[5, 0, 9])])
    out = tmp_path / "cq"
    args = corpus["args"] + ["--out-dir", str(out), "--search-pol-buf", str(train),
                             "--search-pol-val-buf", str(held), "--search-pol-mode", "completed_q",
                             "--search-ref-kl-weight", ".3", "--search-pol-weight", ".7",
                             "--global-epochs", "0", "--joint-epochs", "1", "--max-kl-to-init", "1"]
    a = joint.parse_args(args)
    summary = joint.main(args)
    with torch.no_grad():
        logits = corpus["model"](collate_steps_v2(corpus["pol_steps"], corpus["tok"]))[0].float()*30.
        valid = logits.isfinite()
        q = torch.tensor([[.1, .8, -torch.inf], [.9, -torch.inf, .2]])
        vis = q.isfinite()
        expected_cq = offline_completed_q_loss(logits, logits, q, valid, vis, torch.tensor([7., 9.]),
                                               torch.tensor([10., 14.]), SimpleNamespace(**vars(a), student_scale=1., cq_weight=1.))
        expected_kl = visited_kl(logits, q, vis, a.search_pol_tau)
        good_mass = (logits.softmax(-1) * (vis & (q >= q.max(-1, keepdim=True).values-.01))).sum(-1)
    first = summary["epochs"][0]
    assert first["search_val_cq_loss"] == pytest.approx(expected_cq.mean().item(), abs=1e-6)
    assert first["search_val_kl"] == pytest.approx(expected_kl.mean().item(), abs=1e-6)
    assert first["search_good_mass"] == pytest.approx(good_mass.mean().item(), abs=1e-6)
    assert len(summary["epochs"]) == 2
    assert all(0 <= r["search_good_mass"] <= 1 and math.isfinite(r["search_val_cq_loss"]) for r in summary["epochs"])
    original = dict(corpus["model"].named_parameters())
    final, _ = load_v62(out / "final.pt", None)
    assert all(torch.equal(p, original[n]) for n, p in final.named_parameters() if n.startswith(joint.JOINT_FROZEN))


def test_visited_kl_good_mass(corpus, tmp_path):
    held = search_buffer(corpus, tmp_path / "search-val.pt")
    args = corpus["args"] + ["--out-dir", str(tmp_path / "visited"), "--search-pol-val-buf", str(held),
                             "--global-epochs", "0", "--joint-epochs", "1"]
    with torch.no_grad():
        logits = corpus["model"](collate_steps_v2(corpus["pol_steps"], corpus["tok"]))[0].float()*30.
        q = torch.tensor([[.1, .8, -torch.inf], [.9, -torch.inf, .2]])
        good = q.isfinite() & (q >= q.max(-1, keepdim=True).values - .01)
        expected = (logits.softmax(-1)*good).sum(-1).mean().item()
    record = joint.main(args)["epochs"][0]
    assert record["search_good_mass"] == pytest.approx(expected)
    assert "search_val_cq_loss" not in record


def test_ref_only_search_training(corpus, tmp_path):
    path = search_buffer(corpus, tmp_path / "train.pt")
    held = search_buffer(corpus, tmp_path / "held.pt", meta_seeds=(700, 701))
    out = tmp_path / "ref-only"
    args = corpus["args"] + ["--out-dir", str(out), "--ref-policy-ckpt", str(corpus["ref_path"]),
                             "--search-pol-buf", str(path), "--search-pol-val-buf", str(held),
                             "--search-ref-kl-weight", ".8", "--global-epochs", "0", "--joint-epochs", "1",
                             "--mw-soft-weight", "0", "--mw-pair-weight", "0", "--pol-rank-weight", "0",
                             "--pol-kl-weight", "0", "--anchor-kl-weight", "0", "--weight-decay", "0",
                             "--max-kl-to-init", "10"]
    a = joint.parse_args(args)
    assert a.search_pol_mode == "visited_kl" and a.search_pol_weight == 0.
    assert (a.cq_c_visit, a.cq_c_scale, a.cq_use_v_mix, a.cq_norm, a.cq_norm_eps) == (10., 1., True, "none", .01)
    summary = joint.main(args)
    assert len(summary["epochs"]) == 2
    assert summary["epochs"][-1]["pol_kl_ref"] < summary["epochs"][0]["pol_kl_ref"]
    final, _ = load_v62(out / "final.pt", None)
    before = dict(corpus["model"].named_parameters())
    assert any(not torch.equal(p, before[n]) for n, p in final.named_parameters() if n.startswith("policy_head."))


@pytest.mark.parametrize("flag,value", [("--cq-c-visit", "-1"), ("--cq-c-visit", "inf"),
                                         ("--cq-c-scale", "0"), ("--cq-c-scale", "nan"),
                                         ("--cq-norm-eps", "0"), ("--cq-norm-eps", "inf"),
                                         ("--search-ref-kl-weight", "-1"), ("--search-ref-kl-weight", "nan"),
                                         ("--turn0-val-weight", "-1"), ("--turn0-val-weight", "inf"),
                                         ("--turn0-batches", "-1")])
def test_invalid_upgrade_args(corpus, tmp_path, flag, value):
    with pytest.raises(SystemExit):
        joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path), flag, value])


def turn0_buffer(corpus, path, seeds=(800, 801), labels=(1., 0.), **metadata):
    steps = deepcopy(corpus["pol_steps"])
    buf = dict(turn0=list(zip(steps, labels)), meta=dict(turn0=[dict(seed=s) for s in seeds]),
               encoding=corpus["pol_data"]["encoding"], oov=corpus["pol_data"]["oov"])
    buf.update(metadata)
    torch.save(buf, path)
    return path


def test_turn0_load_and_oov(corpus, tmp_path):
    directory = tmp_path / "values"
    for name in ("a", "b"):
        (directory / name).mkdir(parents=True)
    first = turn0_buffer(corpus, directory / "a" / "val_buf.pt")
    second = turn0_buffer(corpus, directory / "b" / "val_buf.pt", seeds=(802, 803), labels=(.5, .7),
                          oov={"TURN0_"+card: gid for card, gid in corpus["pol_data"]["oov"].items()})
    buf = load_pt(second)
    buf["turn0"][0][0].seed = 804
    buf["turn0"][1] = (*buf["turn0"][1], dict(seed=805))
    buf["meta"]["eot"] = [dict(seed=806)]
    buf["seeds"] = [807]
    torch.save(buf, second)
    tok, cfg = corpus["tok"], corpus["model"].config
    assert joint.turn0_paths([directory, first]) == {first.resolve(), second.resolve()}
    data, seeds = joint.load_turn0_rows(joint.turn0_paths([directory]), tok, cfg)
    torch.testing.assert_close(data["y"], torch.tensor([1., 0., .5, .7]))
    assert seeds == set(range(800, 808))
    checked = False
    for i, path in enumerate((first, second)):
        raw = load_pt(path)
        for step, row in zip(data["steps"][2*i:2*i+2], raw["turn0"]):
            for card, gid in raw["oov"].items():
                for field in ("card_gid", "src_gid", "tgt_gid"):
                    mask = getattr(row[0], field) == gid
                    checked |= bool(mask.any())
                    assert (getattr(step, field)[mask] == catalog(tok).ids[card]).all()
    assert checked
    buf["encoding"]["categorical"] = not cfg.categorical
    torch.save(buf, second)
    with pytest.raises(ValueError, match="encoding mismatch"):
        joint.load_turn0_rows({second}, tok, cfg)


@pytest.mark.parametrize("label", [-.1, 1.1, 1.+1e-8, float("nan"), float("inf"), [1.]])
def test_turn0_invalid_labels(corpus, tmp_path, label):
    path = turn0_buffer(corpus, tmp_path / "invalid.pt", labels=(label, label))
    with pytest.raises(ValueError, match="Invalid turn0 labels"):
        joint.load_turn0_rows({path}, corpus["tok"], corpus["model"].config)


@pytest.mark.parametrize("case", ["global_val", "mw_val", "pol_val", "search_val", "turn0",
                                  "global_train", "mw_train", "pol_train", "anchor", "search_train"])
def test_turn0_path_overlap(corpus, tmp_path, case):
    args = corpus["args"] + ["--out-dir", str(tmp_path / "overlap")]
    if case in ("search_train", "search_val"):
        path = search_buffer(corpus, tmp_path / "search.pt")
        args += ["--search-pol-buf" if case == "search_train" else "--search-pol-val-buf", str(path)]
    elif case == "anchor":
        path = args[args.index("--anchor-buf")+1]
    elif case == "turn0":
        path = turn0_buffer(corpus, tmp_path / "val_buf.pt")
        args += ["--turn0-val-buf", str(path.parent)]
    else:
        path = corpus["files"][case]
    flag = "--turn0-val-buf" if case.endswith("_val") else "--turn0-val-eval-buf"
    with pytest.raises(ValueError, match="path overlap"):
        joint.main(args + [flag, str(path)])


@pytest.mark.parametrize("case", ["global_val", "mw_val", "pol_val", "search_val", "turn0",
                                  "global_train", "mw_train", "pol_train", "anchor", "search_train"])
def test_turn0_seed_overlap(corpus, tmp_path, case):
    args = corpus["args"] + ["--out-dir", str(tmp_path / "seed-overlap")]
    if case in ("search_train", "search_val"):
        path = search_buffer(corpus, tmp_path / "search.pt", meta_seeds=(900, 901))
        args += ["--search-pol-buf" if case == "search_train" else "--search-pol-val-buf", str(path)]
        seed = 900
    elif case == "anchor":
        path = args[args.index("--anchor-buf")+1]
        buf = load_pt(path)
        buf["rows"][0][0].seed = seed = 900
        torch.save(buf, path)
    elif case == "turn0":
        seed = 900
        path = turn0_buffer(corpus, tmp_path / "turn0-train.pt", seeds=(900, 901))
        args += ["--turn0-val-buf", str(path)]
    else:
        seed = load_pt(corpus["files"][case])["seeds"][0]
    # Check a row seed even when the metadata declares distinct seeds.
    path = turn0_buffer(corpus, tmp_path / "turn0-other.pt")
    buf = load_pt(path)
    buf["turn0"][1][0].seed = seed
    torch.save(buf, path)
    flag = "--turn0-val-buf" if case.endswith("_val") else "--turn0-val-eval-buf"
    with pytest.raises(ValueError, match="seed overlap"):
        joint.main(args + [flag, str(path)])


@pytest.mark.parametrize("weight,count", [(0., 2), (1., 0), (1., 2)])
def test_turn0_schedule(corpus, tmp_path, weight, count):
    a = joint.parse_args(corpus["args"] + ["--out-dir", str(tmp_path), "--turn0-val-weight", str(weight),
                                          "--turn0-batches", str(count)])
    train, mw, pol = (load_pt(corpus["files"][k]) for k in ("global_train", "mw_train", "pol_train"))
    anchor = dict(steps=corpus["pol_steps"])
    rng, base_rng = random.Random(5), random.Random(5)
    baseline = joint.epoch_plans(a, train, mw, pol, anchor, base_rng)
    plans = joint.epoch_plans(a, train, mw, pol, anchor, rng, turn0_train=train)
    assert plans[0] == baseline[0]
    if not (weight and count):
        assert plans == baseline and rng.getstate() == base_rng.getstate()
    else:
        for _, jobs in plans[1:]:
            assert [kind for kind, _ in jobs] == (["mw", "global", "global", "policy", "anchor"]+["turn0"]*count)*2
    a.search_ref_kl_weight = 1.
    plans = joint.epoch_plans(a, train, mw, pol, anchor, random.Random(5), search_pol=anchor)
    assert all(sum(kind == "search_pol" for kind, _ in jobs) == 2 for _, jobs in plans[1:])


def test_turn0_training_and_metrics(corpus, tmp_path, monkeypatch):
    train = turn0_buffer(corpus, tmp_path / "turn0-train.pt", labels=(1., 1.))
    held = turn0_buffer(corpus, tmp_path / "turn0-val.pt", seeds=(810, 811))
    data = load_pt(train)
    for step, _ in data["turn0"]:
        step.seed = 820
    torch.save(data, train)
    calls = []
    original_value_logits = joint.value_logits

    def observe(model, tok, steps, device):
        logits = original_value_logits(model, tok, steps, device)
        if all(getattr(s, "seed", None) == 820 for s in steps):
            calls.append((model.training, model.reader.training))
        return logits

    monkeypatch.setattr(joint, "value_logits", observe)
    args = corpus["args"] + ["--global-epochs", "1", "--joint-epochs", "1", "--batch-size", "2",
                             "--turn0-val-buf", str(train), "--turn0-val-eval-buf", str(held),
                             "--turn0-batches", "1", "--global-val-weight", "0", "--mw-soft-weight", "0",
                             "--mw-pair-weight", "0", "--pol-rank-weight", "0", "--pol-kl-weight", "0",
                             "--anchor-kl-weight", "0", "--weight-decay", "0", "--max-kl-to-init", "1"]
    out = tmp_path / "turn0-run"
    summary = joint.main(args + ["--out-dir", str(out), "--turn0-val-weight", ".8"])
    assert calls == [(True, False)]
    a = joint.parse_args(args + ["--out-dir", str(out)])
    initial = joint.predict(corpus["model"], corpus["tok"], corpus["pol_steps"], torch.device("cpu"), 2)
    expected = joint.global_metrics(initial, torch.tensor([1., 0.]))
    for k, v in expected.items():
        assert summary["epochs"][0]["turn0_val_"+k] == pytest.approx(v)
    for record in summary["epochs"]:
        assert record["criterion"] == pytest.approx(record["val_bce"]+record["mw_val_loss"]+a.pol_select_weight*record["pol_rank_loss"])
    assert summary["epochs"][0]["turn0_val_bce"] == summary["epochs"][1]["turn0_val_bce"]
    final, _ = load_v62(out / "final.pt", None)
    before = dict(corpus["model"].named_parameters())
    assert any(not torch.equal(p, before[n]) for n, p in final.named_parameters() if n.startswith("value_head."))
    assert all(torch.equal(p, before[n]) for n, p in final.named_parameters() if n.startswith(joint.JOINT_FROZEN))
    final_pred = joint.predict(final, corpus["tok"], corpus["pol_steps"], torch.device("cpu"), 2)
    assert final_pred.mean() > initial.mean()
    assert summary["epochs"][-1]["turn0_val_bce"] == pytest.approx(joint.global_metrics(final_pred, torch.tensor([1., 0.]))["bce"])


@pytest.mark.parametrize("kind,flag,weight_flag", [("mw", "--mw-value-pt", "--mw-value-shard-weights"),
                                                  ("pol", "--mw-pol-pt", "--mw-pol-shard-weights")])
def test_shard_weights(corpus, tmp_path, kind, flag, weight_flag):
    first = corpus["files"][kind+"_train"]
    second, raw = second_shard(corpus, tmp_path, kind)
    cfg, tok = corpus["model"].config, corpus["tok"]
    args = add_shard(corpus["args"], flag, second) + ["--out-dir", str(tmp_path / "weighted")]
    for weights in ([1.], [1., 2., 3.], [-1., 2.], [0., 0.], [float("nan"), 1.], [1., float("inf")]):
        with pytest.raises(SystemExit):
            joint.parse_args(args + [weight_flag, *map(str, weights)])
        with pytest.raises(ValueError, match="Shard weights"):
            joint.load_multiworld([first, second], tok, cfg, policy=kind == "pol", shard_weights=weights)
    single = joint.load_multiworld([first], tok, cfg, policy=kind == "pol", shard_weights=[.5])
    assert torch.equal(single["weights"], load_pt(first)["weights"]*.5)
    data = joint.load_multiworld([first, second], tok, cfg, policy=kind == "pol", shard_weights=[0., 2.5])
    assert torch.equal(data["weights"], torch.cat([torch.zeros(2), raw["weights"]*2.5]))
    summary = joint.main(args + [weight_flag, "0", "2.5", "--global-epochs", "0", "--joint-epochs", "1"])
    assert summary["config"][weight_flag[2:].replace("-", "_")] == [0., 2.5]
