"""Synthetic integration tests for the decoupled multiworld pipeline."""

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
from itertools import count
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exp.v62 import eval_live
from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2, catalog
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.tokenizer import V62Tokenizer
from . import audit_dual_labels as audit, collect_multiworld_train as collector, train_mw_policy as train
from .common import load_pt, restore_oov
from .test_multiworld_train import make_tokenizer
from .test_value_lab import fixture, tiny_model


def test_eval_argument_server_and_report(tmp_path, monkeypatch, capsys):
    base = ["eval-v6", "--ckpt", "p.pt", "--out-dir", str(tmp_path), "--device", "cpu"]
    assert eval_live.parse_args(base).opp_value_ckpt is None
    with pytest.raises(SystemExit):
        eval_live.parse_args(base + ["--opp-value-ckpt", "v.pt"])
    assert "--opp-value-ckpt requires --opp-is-v62" in capsys.readouterr().err
    a = eval_live.parse_args(base + ["--opp-is-v62", "--opp-value-ckpt", "v.pt"])
    commands = []

    class Proc:
        def poll(self):
            return None if not getattr(self, "stopped", False) else 0

        def wait(self, timeout=None):
            self.stopped = True

    def popen(cmd, **kw):
        commands.append(cmd)
        kw["stdout"].write(b"READY 1234\n")
        kw["stdout"].flush()
        return Proc()

    monkeypatch.setattr(eval_live.sp, "Popen", popen)
    monkeypatch.setattr(eval_live, "control_rpc", lambda *args: None)
    with eval_live.server(a, 0) as port:
        assert port == 1234
    cmd = commands[0]
    assert cmd[cmd.index("--v62-value-ckpt1")+1] == Path("v.pt")
    assert "--legacy-ckpt1" not in cmd
    a.opp_value_ckpt = None
    with eval_live.server(a, 1):
        pass
    assert "--v62-value-ckpt1" not in commands[1]


def test_eval_matchup_cache(tmp_path, monkeypatch):
    ckpt, value = tmp_path / "p.pt", tmp_path / "v.pt"
    ckpt.write_bytes(b"policy")
    value.write_bytes(b"value")
    a = eval_live.parse_args(["eval-v6", "--ckpt", str(ckpt), "--out-dir", str(tmp_path),
                              "--opp-is-v62", "--first", "9000000", "--seeds", "1",
                              "--local-servers", "1", "--local-slots", "1"])

    @contextmanager
    def server(*args):
        yield 1234

    monkeypatch.setattr(eval_live, "server", server)
    clock = count(100)
    monkeypatch.setattr(eval_live.time, "time", lambda: next(clock))
    monkeypatch.setattr(eval_live, "rollout", lambda *args, **kw: ({"errors": 0}, None, {1: {"x": 1}}))
    monkeypatch.setattr(eval_live, "verify", lambda *args, **kw: None)
    monkeypatch.setattr(eval_live, "compact", lambda *args, **kw: {1: {"x": 1}})
    monkeypatch.setattr(eval_live, "stats", lambda *args, **kw: dict(games=1, overall=.5, S1=.5, S2=.5,
                             draws=1, avg_turns=10., learner_MFD_pct=None, opp_MFD_pct=None, errors=0))
    eval_live.evaluate(a)
    shard = tmp_path / "shards/9000000.json"
    meta = json.loads(shard.read_bytes())
    assert meta["opp_value_ckpt"] is None
    del meta["opp_value_ckpt"], meta["opp_value_ckpt_sha256"]
    shard.write_text(json.dumps(meta), encoding="utf-8")
    eval_live.evaluate(a)  # legacy cache without either new field
    a.opp_value_ckpt = value
    with pytest.raises(ValueError, match="Different matchup"):
        eval_live.evaluate(a)
    shard.unlink()
    eval_live.evaluate(a)
    meta = json.loads(shard.read_bytes())
    assert meta["opp_value_ckpt_sha256"] == hashlib.sha256(b"value").hexdigest()
    assert f"对手价值模型：{value}" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    value.write_bytes(b"different")
    with pytest.raises(ValueError, match="Different matchup"):
        eval_live.evaluate(a)


def test_eval_main_resolves_opponent_value(tmp_path, monkeypatch):
    ckpt = tmp_path / "model.pt"
    ckpt.touch()
    value = tmp_path / "value.pt"
    a = eval_live.parse_args(["eval-v6", "--ckpt", str(ckpt), "--out-dir", str(tmp_path),
                              "--opp-is-v62", "--opp-value-ckpt", str(value)])
    monkeypatch.setattr(eval_live, "parse_args", lambda: a)
    results = []
    monkeypatch.setattr(eval_live, "evaluate", lambda args: results.append(args.opp_value_ckpt))
    with pytest.raises(FileNotFoundError):
        eval_live.main()
    value.touch()
    eval_live.main()
    assert results == [value.resolve()]


def action(kind, card="A"):
    return dict(ActionType=kind, SourceTokenIdx=-1, TargetTokenIdx=-1, SourceCardId=card,
                TargetCardId="", Position=0, ChooseOne=0, HasTarget=False, TargetIsOwnHero=False,
                TargetIsEnemyHero=False, IsMinionPlayWithBoard=False)


def make_row():
    cards, _, game, sample = fixture()
    row = dict(PairId="a", Seed=8000000, Seat=1, Turn=2, Stratum="pure_vs_best_alt",
               EotStateA=sample["State"], EotStateB=sample["State"],
               EotEventsA=game["EventsSeat1"], EotEventsB=game["EventsSeat1"],
               DivValid=True, DivState=sample["State"], DivEvents=game["EventsSeat1"],
               DivActions=[action(0, "OOV"), action(5)], ActionIdxA=0, ActionIdxB=1,
               DivStepIndex=1, IsGreedyA=False, IsGreedyB=True, ValA=.2, ValB=.1,
               PolicyLogitA=-.2, PolicyLogitB=.3, PolicyTop1Idx=1,
               Replicates=[dict(W=i, OwnWinA=1., OwnWinB=0., ErrorA=None, ErrorB=None) for i in (0, 2, 3)])
    row["Replicates"][1]["ErrorB"] = "failed"
    return cards, row


def test_pack_mask_defaults():
    assert collector.parse_args(["pack", "--inputs", "a.jsonl", "--out-pt", "x.pt"]).mask_mode == "legacy"
    assert collector.parse_args(["pack-dual", "--inputs", "a.jsonl", "--out-value-pt", "x.pt",
                                 "--out-policy-pt", "y.pt"]).mask_mode == "legacy"


@pytest.mark.parametrize("replay_mode", [None, "replan", "strict"])
def test_collect_sampling_options(tmp_path, monkeypatch, replay_mode):
    dummy = tmp_path / "dummy"
    dummy.touch()
    monkeypatch.setattr(collector, "DOTNET", dummy)
    monkeypatch.setattr(collector.subprocess, "Popen", lambda *args, **kw: object())
    monkeypatch.setattr(collector, "_ready_port", lambda *args: 1234)
    monkeypatch.setattr(collector, "_stop_process", lambda *args: None)
    commands = []

    def run(cmd, **kw):
        commands.append(cmd)
        Path(next(arg[4:] for arg in cmd if str(arg).startswith("out="))).touch()
        kw["stdout"].write(b'{"pairs": 1, "aa_mismatches": 0, "replicate_errors": 0}\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(collector.subprocess, "run", run)
    base = ["collect", "--out-dir", str(tmp_path), "--engine-dll", str(dummy), "--ckpt", str(dummy)]
    keys = ("sample_mode", "min_own_turn", "max_own_turn", "turn_late_bias")
    args = collector.parse_args(base)
    assert all(getattr(args, key) is None for key in keys)
    assert args.replay_mode is None
    collector.collect(args)
    assert not any(str(arg).split("=", 1)[0] in keys for arg in commands[-1])
    assert not any(str(arg).startswith("replay_mode=") for arg in commands[-1])
    args = collector.parse_args(base + ["--sample-mode", "scheduled", "--min-own-turn", "1",
                                       "--max-own-turn", "5", "--turn-late-bias", "0"] +
                                (["--replay-mode", replay_mode] if replay_mode is not None else []))
    assert tuple(getattr(args, key) for key in keys) == ("scheduled", 1, 5, 0.)
    assert args.replay_mode == replay_mode
    collector.collect(args)
    assert {"sample_mode=scheduled", "min_own_turn=1", "max_own_turn=5", "turn_late_bias=0.0"} <= set(commands[-1])
    assert [arg for arg in commands[-1] if str(arg).startswith("replay_mode=")] == (
        [] if replay_mode is None else [f"replay_mode={replay_mode}"])
    assert collector.parse_args(base + ["--sample-mode", "legacy"]).sample_mode == "legacy"
    with pytest.raises(SystemExit):
        collector.parse_args(base + ["--sample-mode", "invalid"])
    with pytest.raises(SystemExit):
        collector.parse_args(base + ["--replay-mode", "invalid"])


@pytest.mark.parametrize("flags,message", [
    (["--min-own-turn", "0"], "min-own-turn"),
    (["--max-own-turn", "0"], "max-own-turn"),
    (["--min-own-turn", "5", "--max-own-turn", "4"], "max-own-turn"),
    (["--turn-late-bias", "-1"], "turn-late-bias"),
    (["--turn-late-bias", "nan"], "turn-late-bias"),
    (["--turn-late-bias", "inf"], "turn-late-bias"),
])
def test_collect_sampling_validation(tmp_path, flags, message):
    args = collector.parse_args(["collect", "--out-dir", str(tmp_path), *flags])
    with pytest.raises(ValueError, match=message):
        collector.collect(args)


@pytest.mark.parametrize("dual", [False, True])
def test_pack_sampling_metadata(tmp_path, dual):
    cards, row = make_row()
    tokenizer = make_tokenizer(tmp_path, cards)
    src, vp, pp = (tmp_path / name for name in ("pairs.jsonl", "value.pt", "policy.pt"))
    rows = [dict(row, Seat=2, Turn=10, OwnTurn=6),
            dict(row, PairId="b", Seed=8000001, Seat=2, Turn=8, DivValid=False),
            dict(row, PairId="c", Seed=8000002, Turn=7)]
    src.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    base = ["--inputs", str(src), "--tokenizer", str(tokenizer), "--max-events", "8"]
    collector.main(["pack-dual", *base, "--out-value-pt", str(vp), "--out-policy-pt", str(pp)] if dual
                   else ["pack", *base, "--out-pt", str(vp)])
    value = load_pt(vp)
    torch.testing.assert_close(value["seats"], torch.tensor([2, 2, 1], dtype=torch.int32))
    torch.testing.assert_close(value["own_turns"], torch.tensor([6, 4, 4], dtype=torch.int32))
    if dual:
        policy = load_pt(pp)
        assert policy["pair_ids"] == ["a", "c"]
        torch.testing.assert_close(policy["seats"], torch.tensor([2, 1], dtype=torch.int32))
        torch.testing.assert_close(policy["own_turns"], torch.tensor([6, 4], dtype=torch.int32))
        coverage = audit.main(["--policy-pt", str(pp)])["sampling_coverage"]
        assert coverage == dict(seat_counts={"1": 1, "2": 1}, seat2_frac=.5, own_turn_hist={"4": 1, "6": 1},
                                own_turn_1_4_frac=.5, own_turn_ge_5_frac=.5, game_turn_ge_10_frac=.5)


def test_pack_dual(tmp_path):
    cards, row = make_row()
    tokenizer = make_tokenizer(tmp_path, cards)
    src, vp, pp = (tmp_path / name for name in ("pairs.jsonl", "value.pt", "policy.pt"))
    other = dict(row, PairId="b", Seed=8000001, DivValid=False)
    src.write_text(json.dumps(row)+"\n"+json.dumps(other), encoding="utf-8")
    base = ["--inputs", str(src), "--tokenizer", str(tokenizer), "--max-events", "8", "--weight-mode", "valid_worlds"]
    args = ["pack-dual", *base, "--out-value-pt", str(vp), "--out-policy-pt", str(pp)]
    summary = collector.main(args)
    assert summary["pairs"] == 2 and summary["policy_pairs"] == 1
    value, pol = load_pt(vp), load_pt(pp)
    assert value["mask_mode"] == "legacy"
    assert pol["pair_ids"] == ["a"] and pol["weights"].tolist() == [2.]
    assert pol["idx_a"].tolist() == [0] and pol["idx_b"].tolist() == [1]
    np.testing.assert_equal(pol["world_wins_a"].numpy(), [[1, np.nan, np.nan, 1]])
    np.testing.assert_equal(pol["world_wins_b"].numpy(), [[0, np.nan, np.nan, 0]])
    legacy = tmp_path / "legacy.pt"
    collector.main(["pack", *base, "--mask-mode", "legacy", "--out-pt", str(legacy)])
    assert value.keys() == load_pt(legacy).keys() and value["oov"] == load_pt(legacy)["oov"]
    tok = V62Tokenizer.load(tokenizer)
    cat = catalog(tok)
    # Simulate an OOV already discovered by a different shard at the same local ID.
    cat.ids["OTHER"] = len(cat.rows)
    cat.rows.append(tok.encode_text("OTHER"))
    restore_oov(pol, tok)
    assert cat.ids["OOV"] != pol["oov"]["OOV"]
    direct = V622Encoder(tok, max_events=8, **collector.ENCODING).encode_jsonl_step(
        {"EventsSeat1": row["DivEvents"]}, dict(Seat=1, Turn=2, EventCursor=len(row["DivEvents"]),
                                                 State=row["DivState"], Actions=row["DivActions"]))
    actual, expected = (collate_steps_v2([step], tok) for step in (pol["steps"][0], direct))
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert len(value["steps_a"][0].action_pos) == 0
    assert len(pol["steps"][0].action_pos) == 2
    for changes, message in ((dict(ActionIdxB=0), "divergence action"), (dict(ActionIdxA=2), "divergence action"),
                             (dict(AaMismatch=True), "A/A mismatch"), (dict(Seed=5400000), "Forbidden seed"),
                             (dict(Replicates=row["Replicates"]*2), "duplicate world")):
        src.write_text(json.dumps(dict(row, **changes)), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            collector.main(args)
    src.write_text(json.dumps(row)+"\n"+json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate pair"):
        collector.main(args)
    args = collector.parse_args(["collect", "--engine-dll", "custom.dll", "--policy-logit-scale0", "0",
                                 "--pair-policy", "dual", "--no-capture-div"])
    assert (args.engine_dll, args.policy_logit_scale0, args.pair_policy, args.capture_div) == (Path("custom.dll"), 0., "dual", False)


def test_audit_labels(tmp_path):
    wa = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, .5, .5, .5], [.5, .5, 1, .5]])
    wb = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, .5, .5, .5], [.5, .5, .5, .5]])
    full = audit.split_half(wa, wb)
    expected = np.corrcoef([1, -1, .5, 0], [1, -1, 0, .25])[0, 1]
    assert full["pearson_r"] == pytest.approx(expected)
    assert full["spearman_brown"] == pytest.approx(2*expected/(1+expected))
    assert full["thresholds"][">0"]["sign_agree_all"] == .75
    assert full["thresholds"][">0"]["sign_agree_decisive"] == 1.
    assert full["thresholds"][">=0.25"]["n"] == 3
    assert full["thresholds"][">=0.375"]["fraction"] == .5
    anti = audit.split_half(np.array([[1, 0], [0, 1]]), np.array([[0, 1], [1, 0]]))
    assert anti["pearson_r"] == -1 and anti["spearman_brown"] is None
    data = dict(p_a=[1, 0, .75, .5], p_b=[0, 1, .25, .5], n_worlds=[4]*4,
                strata=["top2", "top2", "macro_close", "macro_close"], div_step_idx=[0, 0, 1, 2],
                idx_a=[0]*4, idx_b=[1]*4, pol_top1_idx=[0, 2, 0, 0], pol_logit_a=[1]*4,
                pol_logit_b=[0]*4, val_a=[0, 0, 0, 1], val_b=[1, 1, 1, 0],
                world_wins_a=wa, world_wins_b=wb, turns=[2, 8, 10, 20])
    pt, out = tmp_path / "policy.pt", tmp_path / "audit.json"
    torch.save(data, pt)
    result = audit.main(["--policy-pt", str(pt), "--out-json", str(out)])
    assert json.loads(out.read_text()) == result
    m = result["telemetry"]
    assert m["p0_weighted_pair_acc"] == .6 and m["v0_weighted_pair_acc"] == .4
    assert m["p0_eu_vs_random_pp"] == 6.25 and m["v0_eu_vs_random_pp"] == -6.25
    assert m["p0_headroom_pp"] == 25 and m["v0_headroom_pp"] == 37.5
    assert m["p0_top1_in_pair_frac"] == .75 and m["p0_v0_disagree_count"] == 3
    assert m["v0_wins_frac"] == pytest.approx(1/3)
    assert result["div_step_idx_0"] == result["div_step_idx_ge_1"] == 2
    assert result["by_stratum"]["top2"]["p0_headroom_pp"] == 50
    assert result["sampling_coverage"] == dict(seat_counts=None, seat2_frac=None,
             own_turn_hist={"1": 1, "4": 1, "5": 1, "10": 1}, own_turn_1_4_frac=.5,
             own_turn_ge_5_frac=.5, game_turn_ge_10_frac=.5)
    assert list(result["sampling_coverage"]["own_turn_hist"]) == ["1", "4", "5", "10"]
    assert result["split_half_by_phase"] == dict(early_own_turn_le_4=audit.split_half(wa[:2], wb[:2]),
                                                mid_late_own_turn_ge_5=audit.split_half(wa[2:], wb[2:]))
    _, row = make_row()
    raw = tmp_path / "pairs.jsonl"
    raw.write_text(json.dumps(row), encoding="utf-8")
    result = audit.main(["--inputs", str(raw)])
    assert result["valid_divergence_pairs"] == 1
    assert result["split_half_by_phase"]["early_own_turn_le_4"] == result["split_half"]
    assert result["split_half_by_phase"]["mid_late_own_turn_ge_5"] is None


def test_audit_jsonl_sampling_coverage(tmp_path):
    _, row = make_row()
    rows = [dict(row, Seat=1, Turn=11, OwnTurn=4, DivValid=False), dict(row, Seat=2, Turn=2),
            dict(row, Seat=2, Turn=10), dict(row, Seat=2, Turn=21)]
    for i, r in enumerate(rows):
        r["Replicates"] = [dict(W=w, OwnWinA=float(i % 2 == 0), OwnWinB=float(i % 2 == 1)) for w in range(4)]
    raw = tmp_path / "pairs.jsonl"
    raw.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    data = audit.from_jsonl([str(raw)])
    assert data["seats"] == [1, 2, 2, 2]
    assert data["turns"] == [11, 2, 10, 21]
    assert data["own_turns"] == [4, 1, 5, 11]
    result = audit.audit(data)
    assert result["sampling_coverage"] == dict(seat_counts={"1": 1, "2": 3}, seat2_frac=.75,
             own_turn_hist={"1": 1, "4": 1, "5": 1, "11": 1}, own_turn_1_4_frac=.5,
             own_turn_ge_5_frac=.5, game_turn_ge_10_frac=.75)
    wa, wb = data["world_wins_a"], data["world_wins_b"]
    assert result["split_half_by_phase"] == dict(early_own_turn_le_4=audit.split_half(wa[:2], wb[:2]),
                                                mid_late_own_turn_ge_5=audit.split_half(wa[2:], wb[2:]))


@pytest.mark.parametrize("scope,blocks", [("policy_head", 0), ("last2", 2), ("last4", 4), ("all_game", 5)])
def test_policy_scope(scope, blocks):
    model = V622Model(replace(tiny_model(8).config, n_game_layers=5))
    train.set_scope(model, scope)
    assert all(p.requires_grad for p in model.policy_head.parameters())
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(train.POLICY_FROZEN))
    assert sum(any(p.requires_grad for p in block.parameters()) for block in model.game_blocks) == blocks
    assert model.norm.weight.requires_grad == (scope != "policy_head")
    assert model.card_scale.requires_grad == (scope == "all_game")


def test_policy_training(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(123)
        cards, row = make_row()
        tokenizer = make_tokenizer(tmp_path, cards)
        tok = V62Tokenizer.load(tokenizer)
        cfg = replace(tiny_model(8).config, dueling_advantage=True, canonical_hand_slot=False,
                      vocab_size=272, max_seq_len=1024, permute_pointers=False)
        model = V622Model(cfg).eval()
        enc = V622Encoder(tok, max_events=8, **collector.ENCODING)
        steps = [enc.encode_jsonl_step({"EventsSeat1": row["DivEvents"]}, dict(Seat=1, Turn=2,
                  EventCursor=len(row["DivEvents"]), State=row["DivState"], Actions=acts))
                 for acts in (row["DivActions"], row["DivActions"]+[action(2, "B")])]
        with torch.no_grad():
            logits = model(collate_steps_v2(steps, tok))[0]
        ia = (logits[:, 0] >= logits[:, 1]).long()  # choose the initially lower-scored action
        ib = 1-ia
        initial = tmp_path / "init.pt"
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                        tokenizer_path=str(tokenizer)), initial)
        cat = catalog(tok)
        data = dict(steps=steps, idx_a=ia, idx_b=ib, p_a=torch.ones(2), p_b=torch.zeros(2),
                    weights=torch.ones(2), seeds=[8000000, 8000001], encoding=collector.ENCODING,
                    oov={c: i for c, i in cat.ids.items() if i > cat.size})
        tp, vp, ap = (tmp_path / n for n in ("train.pt", "val.pt", "search_buf.pt"))
        torch.save(data, tp)
        torch.save(dict(data, seeds=[8100000, 8100001]), vp)
        torch.save(dict(rows=[(s,) for s in steps], oov=data["oov"]), ap)
        args = ["--init-ckpt", str(initial), "--train-pt", str(tp), "--val-pt", str(vp),
                "--device", "cpu", "--no-bf16", "--train-scope", "policy_head", "--epochs", "8",
                "--lr", ".003", "--min-lr", ".003", "--ref-kl-weight", "0", "--anchor-buf", str(ap),
                "--anchor-kl-weight", "0", "--batch-size", "2", "--save-best-only"]
        good = tmp_path / "good"
        summary = train.main(args + ["--out-dir", str(good), "--max-kl-to-init", "10"])
        assert summary["config"]["logit_scale"] == 30.
        assert summary["best_epoch"] > 0 and summary["epochs"][-1]["val_pair_acc_w"] == 1.
        assert summary["epochs"][0]["val_pair_acc_w"] == 0.
        assert summary["epochs"][-1]["val_eu_gain_vs_init_pp"] == 100.
        assert "anchor_kl_init" in summary["epochs"][-1]
        best, _ = load_v62(good / "best.pt", None)
        for name, p in model.named_parameters():
            if name.startswith(train.POLICY_FROZEN):
                assert torch.equal(p, dict(best.named_parameters())[name]), name
        with torch.no_grad():
            pred = best(collate_steps_v2(steps, tok))[0]*30
        assert torch.all(pred[torch.arange(2), ia] > pred[torch.arange(2), ib])
        tight = tmp_path / "tight"
        rail = train.main(args + ["--out-dir", str(tight), "--max-kl-to-init", "0.0000001"])
        assert rail["stopped_early"] and rail["best_epoch"] == 0 and len(rail["epochs"]) == 2
        assert not train.eligible(rail["epochs"][-1], SimpleNamespace(max_kl_to_init=1e-7))
        initial_best, _ = load_v62(tight / "best.pt", None)
        assert all(torch.equal(v, initial_best.state_dict()[k]) for k, v in model.state_dict().items())
        torch.save(data, vp)
        with pytest.raises(ValueError, match="seed overlap"):
            train.main(args + ["--out-dir", str(tmp_path / "overlap")])
    finally:
        torch.set_num_threads(old_threads)
