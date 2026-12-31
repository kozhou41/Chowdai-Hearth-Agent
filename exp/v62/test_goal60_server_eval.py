import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exp.v62 import gpu_server as gpu
from exp.v62 import goal60_eval as goal


def row(i=0, kind="m", actions=2):
    return dict(id=i, ev_src=[1] if kind == "e" else [], played=[1] if kind == "t" else [],
                tok_zone=[6 if kind == "z" else 3], act_ids=list(range(actions)),
                act_info=[], act_flags=[])


def worker():
    w = object.__new__(gpu.MixedWorker)
    w.encoders = {m: None for m in ("p", "p2", "v", "v2", "m", "m2")}
    w.value_models = {}
    w.v62_eot_only_value = False
    return w


@pytest.mark.parametrize("opcode", [1, 3])
def test_policy_weighting_with_scaled_logits(opcode, monkeypatch):
    w = worker()
    w.policy_ensembles = {"p": [("p", .25), ("p2", .75)]}
    w.eot_mask_modes = {}
    w.v62_cache = None
    w.v62_eot_mask = True
    w.eval2x_group = w.eval2x_graph = w.eval2x_packed = False
    w.device = torch.device("cpu")
    w.dtype = torch.float32
    w.v62_limit = 32
    w.mw_encoder = None

    class Model:
        def __init__(self, value, logits):
            self.value, self.logits = value, logits

        def __call__(self, batch):
            return torch.tensor([self.logits] * len(batch["idx"])), torch.tensor([self.value] * len(batch["idx"]))

    class Encoder:
        def encode_wire_row(self, r, cards):
            return SimpleNamespace(value_pos=r["id"])

    monkeypatch.setattr(gpu, "collate_steps", lambda steps: {"idx": torch.arange(len(steps))})
    p, p2 = Model(2., [1., 3.]), Model(6., [5., -1.])
    w.encoders = {p: (Encoder(), [], False, [], [], 2., None),
                  p2: (Encoder(), [], False, [], [], 4., None)}
    w.policy_ensembles = {p: [(p, .25), (p2, .75)]}
    result = w.predict(p, 0, None, opcode, [row(0), row(1, actions=1)])
    for value, _ in result:
        assert value == pytest.approx(5.)
        assert value.dtype == np.float32
    np.testing.assert_allclose(result[0][1], [15.5, -1.5])
    np.testing.assert_allclose(result[1][1], [15.5])
    assert result[0][1].dtype == np.float32


def test_value_weighting_and_turn0_routing():
    w = worker()
    w.policy_ensembles = {"p": [("p", .5), ("p2", .5)]}
    w.value_ensembles = {"p": [("v", .25), ("v2", .75)]}
    w._predict_v62 = lambda model, op, rows: [dict(p=0., p2=2., v=4., v2=8., m=10., m2=14.)[model]
                                               + r["id"] for r in rows]
    rows = [row(i, kind) for i, kind in enumerate("emztm")]
    assert w.predict("p", 0, None, 2, rows) == [7, 8, 9, 10, 11]
    w.v62_eot_only_value = True
    assert w.predict("p", 0, None, 2, rows) == [7, 2, 9, 10, 5]
    w.mulligan_ensembles = {"p": [("m", .5), ("m2", .5)]}
    for enabled in (True, False):
        w.v62_eot_only_value = enabled
        assert w.predict("p", 0, None, 2, rows) == [7, 13, 9, 10, 16]
    w.value_ensembles = {}
    w.value_models = {"p": "v"}
    assert w.predict("p", 0, None, 2, rows) == [4, 13, 6, 7, 16]
    w.value_models = {}
    assert w.predict("p", 0, None, 2, rows) == [0, 13, 2, 3, 16]


def test_single_checkpoint_backward_compatibility():
    w = worker()  # No ensemble attributes at all, as in older tests.
    w._predict_v62 = lambda model, op, rows: [(model, op, r["id"]) for r in rows]
    rows = [row(0), row(1, "e")]
    for opcode in (1, 2, 3):
        assert w.predict("p", 0, None, opcode, rows) == [("p", opcode, 0), ("p", opcode, 1)]
    w.value_models = {"p": "v"}
    assert w.predict("p", 0, None, 2, rows) == [("v", 2, 0), ("v", 2, 1)]
    w.v62_eot_only_value = True
    assert w.predict("p", 0, None, 2, rows) == [("p", 2, 0), ("v", 2, 1)]


@pytest.mark.parametrize("mask,q,scale,dueling,shared", [
    ("legacy", False, 1., False, True),
    ("keep_curr_turn", False, 1., False, False),
    ("legacy", True, 1., False, False),
    ("legacy", False, 2., False, False),
    ("legacy", False, 0., False, True),
    ("legacy", False, 0., True, False),
])
def test_shared_v62_checkpoint_registration(tmp_path, monkeypatch, mask, q, scale, dueling, shared):
    w = worker()
    w.encoders = {}
    w.eot_mask_modes = {}
    w.policy_ensembles = {}
    w.value_ensembles = {}
    w.mulligan_ensembles = {}
    w.slots = {}
    w.v62_eot_mask = True
    policy = tmp_path / "p.pt"
    common = tmp_path / "vp3.pt"
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "sub" / ".." / common.name
    loads, registrations = [], []

    class Model:
        config = SimpleNamespace(dueling_advantage=dueling)
        q_head = object()

    def load(path, *_, **kwargs):
        loads.append(Path(path).resolve())
        return Model(), SimpleNamespace(card_tokens={Path(path).name})

    def register(model, tok, cards, masks, use_q, scale):
        registrations.append(model)
        w.encoders[model] = (tok, use_q, gpu.effective_policy_scale(model, use_q, scale))

    monkeypatch.setattr(gpu, "load_v62", load)
    monkeypatch.setattr(gpu, "V622Model", Model)
    monkeypatch.setattr(w, "_register_v62", register)
    args = SimpleNamespace(tokenizer=None, raw_heads=None, v62_policy_ensemble0=f"{policy},{common}",
                           v62_value_ensemble0=f"{alias},{common}", v62_value_mask_modes0=f"{mask},{mask}",
                           use_q_head0=q, policy_logit_scale0=scale)
    w.add_v62(0, policy, args)
    anchor = w.slots[0][0]
    policy_model = w.policy_ensembles[anchor][1][0]
    value_model = w.value_ensembles[anchor][0][0]
    assert w.policy_ensembles[anchor][0][0] is anchor
    assert w.value_ensembles[anchor][1][0] is value_model
    assert (policy_model is value_model) == shared
    assert w.eot_mask_modes[policy_model] == "legacy"
    assert w.eot_mask_modes[value_model] == mask
    assert w.encoders[value_model][1:] == (False, 1.)
    assert loads.count(common.resolve()) == (1 if shared else 2)
    assert loads.count(policy.resolve()) == 1
    assert len(registrations) == len(set(registrations)) == len(loads)

    # Single value and mulligan members use the same cache, scoped to this slot.
    args.v62_value_ensemble0 = args.v62_value_mask_modes0 = None
    args.v62_value_ckpt0 = alias
    args.v62_mulligan_ckpt0 = str(common)
    w.add_v62(0, policy, args)
    new_anchor = w.slots[0][0]
    new_policy_model = w.policy_ensembles[new_anchor][1][0]
    single_value = w.value_models[new_anchor]
    assert new_anchor is not anchor
    assert single_value is w.mulligan_ensembles[new_anchor][0][0]
    assert (new_policy_model is single_value) == (not q and (scale == 1. or scale == 0. and not dueling))


@pytest.mark.parametrize("slot", [0, 1])
def test_aux_autonet_policy_requires_v62_slot(monkeypatch, slot):
    monkeypatch.setattr(gpu.sys, "argv", ["gpu_server.py", "--device", "cpu",
                                        f"--legacy-ckpt{slot}", "legacy.pt",
                                        f"--v62-aux-autonet-policy-ckpt{slot}", "aux.pt",
                                        f"--v62-aux-autonet-policy-alpha{slot}", ".5"])
    monkeypatch.setattr(gpu, "MixedWorker", lambda *_: pytest.fail("Invalid arguments must not load models"))
    with pytest.raises(SystemExit, match="2"):
        gpu.main()


@pytest.mark.parametrize("bad_logits", [[1.], [1., float("nan")], [[1., 2.]]])
def test_aux_autonet_policy_rejects_bad_logits(monkeypatch, bad_logits):
    w = worker()
    w._predict_v62 = lambda *_: [(np.float32(.2), np.array([3., 4.], dtype=np.float32))]
    w.aux_autonet_policy = {"p": ([("aux", 2, None, np.arange(2), 0, (), ())], .5)}
    monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", lambda *_, **__: [(0., bad_logits)])
    with pytest.raises(ValueError, match="action count mismatch|Nonfinite policy logit"):
        w.predict("p", 2, None, 1, [row()])


@pytest.mark.parametrize("opcode", [1, 3])
def test_aux_autonet_policy_stable_weighted_ensemble(monkeypatch, opcode):
    w = worker()
    w.policy_ensembles = {"p": [("p", .25), ("p2", .75)]}
    base_logits = {"p": [10000., 10003.], "p2": [-10004., -10000.]}
    aux_logits = {"a": [-10000., -10010.], "b": [10020., 10000.]}
    alpha = .4
    rows = [row(actions=2), row(actions=0)]
    w._predict_v62 = lambda model, op, rows: [(np.float32(2. if model == "p" else 6.),
                                               np.asarray(base_logits[model][:len(r["act_ids"])], np.float32))
                                              for r in rows]
    w.aux_autonet_policy = {"p": ([(m, 2, None, np.arange(2), 0, (), ()) for m in aux_logits], alpha)}

    def predict(_, model, size, cfg, op, rows, **kwargs):
        assert op == opcode
        return [(100., np.asarray(aux_logits[model][:len(r["act_ids"])], np.float32)) for r in rows]

    monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", predict)
    result = w.predict("p", 2, None, opcode, rows)
    base = .25 * torch.tensor(base_logits["p"]) + .75 * torch.tensor(base_logits["p2"])
    expected = (1 - alpha) * base.log_softmax(0) + alpha * torch.stack(
        [torch.tensor(logits).log_softmax(0) for logits in aux_logits.values()]).mean(0)
    assert result[0][0] == result[1][0] == 5.
    np.testing.assert_allclose(result[0][1], expected.numpy(), atol=1e-6)
    assert result[1][1].shape == (0,)
    gpu.wire.validate_results(result, True)


def test_registration_and_member_mask_modes(monkeypatch):
    w = worker()
    w.encoders = {}
    w.eot_mask_modes = {}
    w.policy_ensembles = {}
    w.value_ensembles = {}
    w.mulligan_ensembles = {}
    w.slots = {}
    w.v62_eot_mask = True
    w.v62_cache = None
    w.eval2x_fast_mask = False
    w.eval2x_group = w.eval2x_graph = w.eval2x_packed = False
    w.device = torch.device("cpu")
    w.dtype = torch.float32
    w.v62_limit = 32

    class Model:
        def __call__(self, batch):
            return None, batch["value"]

    class Encoder:
        def encode_wire_row(self, r, cards):
            return SimpleNamespace(value_pos=0, value=r["masked_value"])

    loaded = {}

    def load(path, *_, **kwargs):
        name = Path(path).name
        model = Model()
        loaded[name] = model
        return model, SimpleNamespace(card_tokens={name})

    def register(model, tok, cards, masks, use_q, scale):
        w.encoders[model] = Encoder(), cards, use_q, *masks, scale, None

    monkeypatch.setattr(gpu, "load_v62", load)
    monkeypatch.setattr(w, "_register_v62", register)
    monkeypatch.setattr(gpu, "collate_steps", lambda steps: {"value": torch.tensor([s.value for s in steps])})
    modes = []

    def mask(r, global_ids, strip_ids, mode):
        modes.append(mode)
        return dict(r, masked_value={"legacy": 1., "keep_curr_turn": 3., "none": 5.}[mode])

    w._mask_v62_eot_row = mask
    a = SimpleNamespace(tokenizer=None, raw_heads=None, v62_policy_ensemble0="p,p2",
                        v62_policy_weights0="1,3", v62_value_ensemble0="v,v2",
                        v62_value_weights0="1,3", v62_value_mask_modes0="keep_curr_turn,none",
                        v62_mulligan_ckpt0="m,m2", v62_eot_mask_mode0="legacy")
    w.add_v62(0, Path("p"), a)
    p = loaded["p"]
    assert set(w.encoders) == set(loaded.values())
    assert w.policy_ensembles[p] == [(loaded["p"], .25), (loaded["p2"], .75)]
    assert w.value_ensembles[p] == [(loaded["v"], .25), (loaded["v2"], .75)]
    assert set(w.slots[0][1]) >= set(loaded)
    assert w.predict(p, 0, None, 2, [row(0, "e"), row(1)]) == [4.5, 1.0]
    assert modes == ["legacy", "legacy", "keep_curr_turn", "none"]


@pytest.mark.parametrize("spec", ["1", "1,0", "1,-2", "1,nan", "1,inf", "1,", ""])
def test_invalid_weights(spec):
    with pytest.raises(ValueError):
        gpu.ensemble_weights(["a", "b"], spec)


def test_ensemble_configuration_validation():
    assert gpu.ensemble_weights(["a", "b"]) == [.5, .5]
    assert gpu.ensemble_weights(["a", "b"], "1e308,1e308") == [.5, .5]
    assert gpu.ensemble_mask_modes(["a", "b"], None, "legacy") == ["legacy", "legacy"]
    for modes in ("none", "none,bogus"):
        with pytest.raises(ValueError):
            gpu.ensemble_mask_modes(["a", "b"], modes, "legacy")


def test_learner_flag_merging():
    base = dict(flag.split("=") for flag in goal.SEARCH_R12)
    merged = dict(flag.split("=") for flag in goal.merge_learner_flags(
        ["rollout_k=32", "gumbel_m=16", "ev_prior_lambda=0", "prior_temp=0.5", "include_privileged=0"]))
    assert merged == dict(base, rollout_k="32", gumbel_m="16", ev_prior_lambda="0", prior_temp="0.5")
    assert "opp_rollout_k=16" in goal.OPP_FLAGS
    assert "opp_gumbel_m=12" in goal.OPP_FLAGS


@pytest.mark.parametrize("flag", ["include_privileged=1", "INCLUDE_PRIVILEGED=1", "opp_rollout_k=32",
                                  "OPP_gumbel_m=7", "zero_search=0", "zero_search_foo=1", "model=x",
                                  "mull_draws=8", "invalid"])
def test_forbidden_learner_flag(flag):
    with pytest.raises(ValueError):
        goal.merge_learner_flags([flag])


def test_isolated_engine_learner_flags(tmp_path):
    overrides = """two_layer=1 ev_two_layer=1 deck_plans=runs/test.json plan_scale=0.35 threat_eval=1
defense_fallback=1 blunder_guards=1 trailing_hp=1 intent_search=1 plan_eval=1 reply_mode=ev_reply_crn
reply_top=4 reply_w=3 reply_nodes=48 reply_blend=0.5 reply_beta=0.25 reply_gate=threat trunc_plies=1
trunc_worlds=6 trunc_rollout_k=2 trunc_temp=0.1 trunc_lethal_k=64 trunc_margin=0.15 beam_w=16
beam_boost_w=20 beam_branch=6 beam_top_k=12 mull_draws=32""".split()
    isolated = tmp_path / "goal60-search" / "Experiment.dll"
    isolated_v2 = tmp_path / "goal60-search-v2" / "Experiment.dll"
    legacy = tmp_path / "fasterstone-sparse-search-1218" / "Experiment.dll"
    assert goal.is_isolated_engine(isolated)
    assert goal.is_isolated_engine(isolated_v2)
    assert not goal.is_isolated_engine(legacy)
    merged = dict(flag.split("=", 1) for flag in goal.merge_learner_flags(overrides, isolated_engine=True))
    assert all(merged[key] == value for key, value in (flag.split("=", 1) for flag in overrides))
    for flag in overrides:
        if flag.split("=", 1)[0] in goal.ISOLATED_LEARNER_KEYS | {"mull_draws"}:
            with pytest.raises(ValueError, match="cannot be isolated"):
                goal.merge_learner_flags([flag])
    for flag in ("opp_mull_draws=32", "opp_reply_mode=beam", "include_privileged=1", "zero_search=0", "model=x"):
        with pytest.raises(ValueError):
            goal.merge_learner_flags([flag], isolated_engine=True)
    pinned = dict(flag.split("=", 1) for flag in goal.opponent_flags(isolated))
    assert pinned == {**dict(flag.split("=", 1) for flag in goal.OPP_FLAGS),
                      "opp_reply_mode": "none", "opp_mull_draws": "16"}
    assert goal.opponent_flags(isolated_v2) == goal.opponent_flags(isolated)
    assert goal.opponent_flags(legacy) == goal.OPP_FLAGS

    args = ["--ckpt", "p.pt", "--out-dir", "out", "--learner-flag", "mull_draws=32",
            "--learner-flag", "ev_two_layer=1", "--engine-dll"]
    assert goal.parse_args([*args, str(isolated)]).engine_dll == isolated
    assert goal.parse_args([*args, str(isolated_v2)]).engine_dll == isolated_v2
    with pytest.raises(SystemExit):
        goal.parse_args([*args, str(legacy)])


def summary(count=1, swap=False):
    return dict(games=count * 2, errors=0, include_privileged=0, opp_cfg=dict(goal.SEARCH), swap_decks=swap)


def test_frozen_opponent_verification():
    good = summary()
    goal.verify_shard_summary(good, 1)
    goal.verify_shard_summary(dict(good, mull_draws=32, opp_mull_draws=16), 1)
    goal.verify_shard_summary(dict(good, mull_draws=16), 1)
    for changes in (dict(opp_mull_draws=32), dict(mull_draws=32), dict(mull_draws=16, opp_mull_draws=8)):
        with pytest.raises(ValueError, match="opponent mulligan draws"):
            goal.verify_shard_summary(dict(good, **changes), 1)
    goal.verify_shard_summary(dict(good, opp_cfg={**goal.SEARCH, **goal.GATE_DEFAULTS}), 1)
    for key, value in (("RolloutK", 32), ("GumbelM", 16), ("ExactLethal", False), ("PriorTemp", .5)):
        with pytest.raises(ValueError, match="opponent config"):
            goal.verify_shard_summary(dict(good, opp_cfg={**goal.SEARCH, key: value}), 1)
    for changes in (dict(include_privileged=1), dict(errors=1), dict(games=1), dict(zero_search=True)):
        with pytest.raises(ValueError):
            goal.verify_shard_summary(dict(good, **changes), 1)
    goal.verify_shard_summary(dict(good, errors=1, games=1), 1, 1)


def game(seed, seat, swap, result):
    return dict(Seed=seed, Seat=seat, Swap=swap, Primary="B" if swap else "A", Opponent="A" if swap else "B",
                Winner=seat if result == 1 else 0 if result == .5 else 3 - seat,
                Turns=8, TurnsSeat1=4, TurnsSeat2=4, MissedFreeDamageSeat1=1, MissedFreeDamageSeat2=2)


def test_paired_comparison_and_resume(tmp_path):
    folder = tmp_path / "shards"
    folder.mkdir()
    baseline, current = {}, {}
    for seed in (100, 101):
        for swap in (False, True):
            rows = {}
            for seat in (1, 2):
                key = seed, seat, int(swap)
                old = 0 if seed == 100 else 1
                rows[key] = game(*key, old)
                change = not swap and ((seed == 100 and seat == 1) or (seed == 101 and seat == 2))
                current[key] = game(*key, 1 - old if change else old)
            baseline.update(rows)
            meta = goal.shard_record({"test": "baseline"}, (seed, 1, swap), summary(swap=swap), rows, 1, 2)
            goal.save(folder / f"{seed}_s{int(swap)}.json", meta)
    assert goal.load_comparison(tmp_path) == baseline
    result = goal.paired_comparison(current, goal.load_comparison(tmp_path))
    assert result == dict(common_games=8, common_seeds=2, delta_pp=0, ci95_pp=pytest.approx([-49, 49]),
                          gains=1, losses=1, ties=6, mcnemar_p=1, S1_pp=25, S2_pp=-25)
    current[(102, 1, 0)] = game(102, 1, 0, 1)
    assert goal.paired_comparison(current, baseline) == result
    path = folder / "100_s0.json"
    meta = json.loads(path.read_bytes())
    with pytest.raises(ValueError, match="fingerprint"):
        goal.verify_record(meta, (100, 1, False), 0, {"test": "different"})
    meta["rows"][0]["Winner"] = 1
    goal.save(path, meta)
    with pytest.raises(ValueError, match="Corrupt shard"):
        goal.load_comparison(tmp_path)


def test_eval2x_environment(tmp_path):
    plan = tmp_path / "queue_plan.json"
    env = {"MW_FAST_ENCODER": "1", "STONE_EVAL2X_GRAPH": "1", "PYTHONPATH": str(tmp_path),
           "STONE_EVAL2X_NATIVE_ENCODER": str(tmp_path / "missing.pyd")}
    goal.save(plan, {"arms": {"one": {"environment": env}}})
    assert goal.eval2x_environment(True, plan) == {k: v for k, v in env.items() if k != "STONE_EVAL2X_NATIVE_ENCODER"}
    assert goal.eval2x_environment(False, plan) == {}


def test_complete_resume_reports_without_starting_servers(tmp_path, monkeypatch):
    ckpt, opp, value, engine, decks = [tmp_path / name for name in ("p.pt", "o.pt", "v.pt", "engine.dll", "decks.json")]
    for path in (ckpt, opp, value, engine, decks):
        path.write_bytes(path.name.encode())
    out = tmp_path / "eval"
    a = goal.parse_args(["--ckpt", str(ckpt), "--opp-ckpt", str(opp), "--out-dir", str(out),
                         "--v62-value-ensemble", str(value), "--v62-value-mask-modes0", "none",
                         "--engine-dll", str(engine), "--decks-file", str(decks), "--first", "100",
                         "--seeds", "2", "--no-eval2x", "--compare-dir", str(out)])
    matchup = goal.fingerprint(a, goal.merge_learner_flags(a.learner_flag), {})
    folder = out / "shards"
    folder.mkdir(parents=True)
    for swap in (False, True):
        rows = {(seed, seat, int(swap)): game(seed, seat, int(swap), seat == 1)
                for seed in (100, 101) for seat in (1, 2)}
        meta = goal.shard_record(matchup, (100, 2, swap), summary(2, swap), rows, 1, 5)
        goal.save(folder / f"100_s{int(swap)}.json", meta)
    monkeypatch.setattr(goal, "server", lambda *_: pytest.fail("Resume must not launch a server"))
    result = goal.evaluate(a)
    assert result["stats"]["overall"] == .5
    assert result["stats"]["wall_s"] == 4
    assert result["cross_stats"]["complete_seeds"] == 2
    assert result["paired"][str(out.resolve())]["delta_pp"] == 0
    assert result["per_deck"]["Primary/Own deck"]["A"]["games"] == 4
    assert (out / "REPORT.md").is_file()
    assert (out / "summary.json").is_file()
    value.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="fingerprint"):
        goal.evaluate(a)
def test_v7_preset_is_pinned_and_slot_isolated(tmp_path, monkeypatch):
    a = goal.parse_args(["--ckpt", str(tmp_path / "learner.pt"), "--out-dir", str(tmp_path), "--opp-preset", "v7",
                         "--learner-flag", "mull_draws=7", "--learner-flag", "rollout_k=3"])
    baseline = goal.V7_BASELINE
    assert len(baseline["checkpoints"]) == 8
    flags = goal.opponent_flags(a.engine_dll, opp_preset="v7")
    assert "opp_mull_draws=32" in flags and "opp_rollout_k=48" in flags
    assert len(flags) == 29 and all(f.startswith("opp_") for f in flags)
    assert all(goal.is_isolated_engine(tmp_path / name / "Experiment.dll")
               for name in ("goal60-search-next", "v7-fixes", "v8-build"))
    opp = goal.server_command(a, "opponent")
    assert "--v62-eot-only-value" in opp and "--v62-aux-autonet-turn01" in opp
    assert "--legacy-ckpt1" not in opp and "--v62-ckpt0" not in opp
    for key, expected in {"--v62-aux-autonet-alpha1": "0.7", "--v62-aux-autonet-policy-alpha1": "0.15",
                          "--v62-eot-mask-mode1": "legacy", "--policy-logit-scale1": "0.0"}.items():
        assert opp[opp.index(key) + 1] == expected
    for key, count in {"--v62-policy-ensemble1": 3, "--v62-value-ensemble1": 3,
                       "--v62-aux-autonet-ckpt1": 2, "--v62-aux-autonet-policy-ckpt1": 1}.items():
        assert len(opp[opp.index(key) + 1].split(",")) == count
    for key in ("policy", "value"):
        flag = f"--v62-{key}-weights1"
        assert gpu.ensemble_weights(baseline[f"{key}_ensemble"], opp[opp.index(flag) + 1]) == baseline[f"{key}_weights"]
    learner = goal.server_command(a, "learner")
    assert "--v62-ckpt1" not in learner and "--v62-eot-only-value" not in learner
    assert "--v62-aux-autonet-policy-ckpt0" not in learner
    assert "mull_draws=7" in goal.merge_learner_flags(a.learner_flag, isolated_engine=True)

    actual = dict(errors=0, games=2, opp_cfg=goal.V7_SEARCH, mull_draws=7, opp_mull_draws=32)
    goal.verify_shard_summary(actual, 1, opp_preset="v7")
    for changed in (dict(actual, opp_mull_draws=7), dict(actual, opp_cfg=dict(goal.V7_SEARCH, QNorm="none")),
                    {k: v for k, v in actual.items() if k != "opp_mull_draws"}):
        with pytest.raises(ValueError, match="opponent"):
            goal.verify_shard_summary(changed, 1, opp_preset="v7")

    pins = {Path(e["path"]).resolve(): e["sha256"] for e in baseline["checkpoints"].values()}
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda path, strict=False: resolve(path))
    monkeypatch.setattr(goal, "sha256_file", lambda p: pins.get(p, "c" * 64))
    matchup = goal.fingerprint(a, [], {})
    assert matchup["opp_baseline"] == baseline and matchup["opp_preset"] == "v7"
    assert matchup["opp_ckpt"]["sha256"] == baseline["checkpoints"]["base"]["sha256"]
    pins[Path(baseline["checkpoints"]["aux_policy_bc"]["path"]).resolve()] = "changed"
    with pytest.raises(ValueError, match="v7 checkpoint SHA256 mismatch"):
        goal.fingerprint(a, [], {})

