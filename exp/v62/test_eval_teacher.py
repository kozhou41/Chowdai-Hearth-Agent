import hashlib

import pytest

if __package__:
    from . import eval_teacher as t
else:
    import eval_teacher as t


def args(*extra):
    return t.parse_args(["--ckpt", "model.pt", "--out-dir", "run", *extra])


def summary():
    cfg = {**t.live.SEARCH, **t.live.GATE_DEFAULTS}
    return dict(learner_cfg=cfg.copy(), opp_cfg=cfg.copy(), games=2, errors=0, record=False,
                swap_decks=False, mull_draws=16, gate_random_triggered=0)


@pytest.mark.parametrize("mode", ["search", "pure"])
def test_flags_and_validation(mode):
    a = args("--opp-mode", mode, "--rollout-k", "64", "--gumbel-m", "24", "--ev-worlds", "24",
             "--ev-max-per-root", "1", "--ev-keep-policy-top", "1", "--prior-temp", "1.5")
    flags = t.flags(a)
    assert set(t.live.OPP if mode == "search" else t.live.OPP_PURE) <= set(flags)
    assert {"rollout_k=64", "gumbel_m=24", "record=0", "ev_worlds=24", "opp_ev_worlds=12",
            "opp_ev_max_per_root=0", "opp_ev_keep_policy_top=0", "ev_rerank_rollout=1"} <= set(flags)
    assert len({x.split("=")[0] for x in flags}) == len(flags)
    s = summary()
    s["learner_cfg"].update(RolloutK=64, GumbelM=24, EvWorlds=24, EvMaxPerRoot=1,
                            EvKeepPolicyTop=True, PriorTemp=1.5)
    if mode == "pure":
        s["opp_cfg"] = {**t.live.POLICY, **t.live.GATE_DEFAULTS}
    t.verify_teacher(s, a, 1)


@pytest.mark.parametrize("field", ["RolloutK", "EvWorlds", "opp_cfg", "record", "errors"])
def test_invalid_summary(field):
    s = summary()
    t.verify_teacher(s, args(), 1)
    if field in s["learner_cfg"]:
        s["learner_cfg"][field] = 99
    elif field == "opp_cfg":
        s[field]["EvPriorLambda"] = .002
    elif field == "errors":
        s.update(errors=1, games=1)
    else:
        s["record"] = True
    with pytest.raises(ValueError):
        t.verify_teacher(s, args(), 1)


def test_value_checkpoint_identity(tmp_path, capsys):
    with pytest.raises(SystemExit):
        args("--v62-eot-only-value")
    assert "--v62-eot-only-value requires --value-ckpt" in capsys.readouterr().err

    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    value = tmp_path / "value.pt"
    value.write_bytes(b"value")
    base = ["--ckpt", str(model), "--opp-ckpt", str(model), "--engine-dll", str(model)]
    default = args(*base)
    assert default.value_ckpt is None and default.v62_eot_only_value is False
    legacy = t.shard_identity(default)
    assert legacy.keys().isdisjoint({"value_ckpt", "value_ckpt_sha256", "v62_eot_only_value"})
    for flags in ([], ["--v62-eot-only-value"]):
        identity = t.shard_identity(args(*base, "--value-ckpt", str(value), *flags))
        assert identity == dict(legacy, value_ckpt=str(value.resolve()),
                                value_ckpt_sha256=hashlib.sha256(b"value").hexdigest(),
                                v62_eot_only_value=bool(flags))
        with pytest.raises(ValueError, match="value_ckpt"):
            t.check_identity(identity, legacy)


@pytest.mark.parametrize("field", ["learner_budget", "ckpt_sha256", "engine_dll_sha256"])
def test_identity(field):
    identity = dict(learner_budget=t.budget(args()), ckpt_sha256="a", engine_dll_sha256="b")
    t.check_identity(identity.copy(), identity)
    other = t.budget(args("--q-agg", "mean")) if field == "learner_budget" else "c"
    with pytest.raises(ValueError, match=field):
        t.check_identity({**identity, field: other}, identity)


def test_reply_none_preserves_budget_and_flags():
    a = args("--reply-mode", "none", "--trunc-worlds", "9")
    assert t.budget(a) == t.budget(args()) == t.BUDGET
    assert t.flags(a) == t.flags(args())
    assert not any(f.startswith(("reply_", "trunc_")) for f in t.flags(a))


def test_trunc_crn_rejects_rerank():
    with pytest.raises(SystemExit):
        args("--reply-mode", "trunc_crn", "--ev-rerank-top", "1")


@pytest.mark.parametrize("option,value", [
    ("reply-top", "0"), ("trunc-plies", "0"), ("trunc-worlds", "0"), ("trunc-rollout-k", "0"),
    ("reply-blend", "-0.1"), ("reply-blend", "1.1"), ("trunc-margin", "-0.1"),
    ("trunc-margin", "1.1"), ("trunc-temp", "-0.1"),
])
def test_trunc_crn_bounds(option, value):
    with pytest.raises(SystemExit):
        args("--reply-mode", "trunc_crn", "--ev-rerank-top", "0", "--" + option, value)


@pytest.mark.parametrize("mode", ["search", "pure"])
def test_trunc_crn(mode):
    base = ("--opp-mode", mode, "--ev-rerank-top", "0")
    a = args(*base, "--reply-mode", "trunc_crn")
    reply = dict(reply_mode="trunc_crn", reply_top=4, reply_blend=1.0, trunc_plies=2,
                 trunc_worlds=6, trunc_rollout_k=1, trunc_opp="self", trunc_temp=0.0, trunc_margin=0.0)
    assert t.budget(a) == dict(t.BUDGET, ev_rerank_top=0, **reply)
    expected = set(t.flags(args(*base))) | {f"{k}={v}" for k, v in reply.items()}
    expected.update({"reply_gate=always", "opp_reply_mode=none", "ev_rerank_top=0", "ev_rerank_rollout=0"})
    flags = t.flags(a)
    assert set(flags) == expected
    assert len({f.split("=", 1)[0] for f in flags}) == len(flags)
    s = summary()
    if mode == "pure":
        s["opp_cfg"] = {**t.live.POLICY, **t.live.GATE_DEFAULTS}
    s["learner_cfg"]["EvRerankTop"] = 0
    t.verify_teacher(s, a, 1)
    s["learner_cfg"]["EvRerankTop"] = 1
    with pytest.raises(ValueError, match="learner_cfg"):
        t.verify_teacher(s, a, 1)


def test_swapped_slices():
    games = {
        (1, 2, 1): dict(Seat=2, Swap=1, Primary="other", Opponent="脏牧", Winner=2),
        (2, 2, 1): dict(Seat=2, Swap=1, Primary="脏牧", Opponent="other", Winner=1),
    }
    slices = t.slice_stats(games)
    assert slices["OwnC5"] == slices["OwnC5_S2"] == dict(games=1, overall=1)
    assert slices["OppC5"] == dict(games=1, overall=0)


def test_slices_and_paired_ci(tmp_path):
    games = {(seed, seat, 0): dict(Seed=seed, Seat=seat, Primary="脏牧", Opponent="other",
                                  Winner=seat if seed == 1 else 3 - seat)
             for seed in (1, 2, 3) for seat in (1, 2)}
    slices = t.slice_stats(games)
    assert slices["OwnC5_S2"] == slices["S2"] == dict(games=3, overall=1 / 3)
    assert slices["OppC5"]["games"] == 0
    folder = tmp_path / "shards"
    folder.mkdir()
    rows = [dict(r, Winner=0 if r["Seed"] == 1 else r["Winner"])
            for r in games.values() if r["Seed"] != 3]
    t.live.save(folder / "1.json", dict(rows=rows))
    # Two seed means (+50, 0 pp), not four independent observations.
    paired = t.paired_vs_ref(games, tmp_path)
    assert paired == dict(games=4, seeds=2, delta_pp=25, ci95_pp=pytest.approx([-24, 74]))
