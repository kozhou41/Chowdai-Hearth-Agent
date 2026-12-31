from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

from exp.v62 import goal60_eval as goal


def make_file(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(name.encode())
    return path


def file_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture(params=["r5-3722", "v7"])
def evaluation(request, tmp_path, monkeypatch):
    preset = request.param
    learner = make_file(tmp_path, "learner.pt")
    engine = make_file(tmp_path, "v7-fixes/Experiment.dll" if preset == "v7" else "bin/Experiment.dll")
    decks = make_file(tmp_path, "decks.json")
    cli = ["--ckpt", str(learner), "--out-dir", str(tmp_path / "out"), "--opp-preset", preset,
           "--engine-dll", str(engine), "--decks-file", str(decks)]
    if preset == "v7":
        baseline = deepcopy(goal.V7_BASELINE)
        for key in baseline["checkpoints"]:
            baseline["checkpoints"][key] = file_record(make_file(tmp_path, f"v7/{key}.pt"))
        monkeypatch.setattr(goal, "V7_BASELINE", baseline)
        opponent = Path(baseline["checkpoints"][baseline["ckpt"]]["path"])
    else:
        opponent = make_file(tmp_path, "r5.pt")
        cli += ["--opp-ckpt", str(opponent)]
    return cli, dict(ckpt=file_record(learner), engine_dll=file_record(engine),
                     decks_file=file_record(decks), opp_ckpt=file_record(opponent))


def test_v71_frozen_reply_budget_is_distinct_from_live():
    baseline = goal.V71_BASELINE
    assert "opp_reply_top=4" in baseline["opponent_flags"]
    assert baseline["live_advisor_defaults"]["reply_top"] == 2
    summary = dict(games=2, errors=0, opp_mull_draws=64, opp_cfg=dict(goal.V71_SEARCH, ReplyTop=4))
    goal.verify_shard_summary(summary, 1, opp_preset="v71")
    summary["opp_cfg"]["ReplyTop"] = 2
    with pytest.raises(ValueError, match="Unexpected frozen opponent config"):
        goal.verify_shard_summary(summary, 1, opp_preset="v71")


def test_default_fingerprint_is_unchanged(evaluation):
    cli, files = evaluation
    a = goal.parse_args(cli)
    for bucket in ("sot", "turn0"):
        assert getattr(a, f"v62_aux_autonet_{bucket}_ckpt") is None
        assert getattr(a, f"v62_aux_autonet_{bucket}_alpha") is None
    flags, env = ["rollout_k=42"], {"STONE_EVAL2X_LEGACY": "1"}
    expected = dict(**files, value_ckpt=None, policy_ensemble=[], policy_weights=[], value_ensemble=[],
                    value_weights=[], value_mask_modes=[], mulligan_ensemble=[], mulligan_weights=[],
                    eot_only_value=False, eot_mask_mode="legacy", policy_logit_scale=0.0, learner_flags=flags,
                    primary_decks="all", primary_decks_file=None, cross_decks=True, eval2x=True,
                    eval2x_environment=env)
    if a.opp_preset == "v7":
        expected.update(opp_preset="v7", opp_baseline=goal.V7_BASELINE,
                        opponent_flags=goal.V7_BASELINE["opponent_flags"])
    else:
        expected.update(opponent_flags=goal.OPP_FLAGS)
    assert goal.fingerprint(a, flags, env) == expected


def test_explicit_route_options_only_are_forwarded_and_fingerprinted(evaluation, tmp_path):
    cli, _ = evaluation
    first = make_file(tmp_path, "sot.pt")
    second = make_file(tmp_path, "other.pt")
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "sub" / ".." / first.name
    plain = goal.parse_args(cli)
    tuned = goal.parse_args(cli + ["--v62-aux-autonet-sot-ckpt", f"{first},{second},{alias}",
                                  "--v62-aux-autonet-turn0-alpha", "0"])
    default_command = goal.server_command(plain, "learner")
    assert goal.server_command(tuned, "learner") == default_command + [
        "--v62-aux-autonet-sot-ckpt0", f"{first},{second},{first}", "--v62-aux-autonet-turn0-alpha0", "0.0",
    ]
    plain_fingerprint = goal.fingerprint(plain, [], {})
    explicit = dict(aux_autonet_sot=[file_record(first), file_record(second), file_record(first)],
                    aux_autonet_turn0_alpha=0.0)
    before = goal.fingerprint(tuned, [], {})
    assert before == dict(plain_fingerprint, **explicit)
    first.write_bytes(b"updated checkpoint")
    after = goal.fingerprint(tuned, [], {})
    assert goal.digest_json(before) != goal.digest_json(after)
    assert after["aux_autonet_sot"] == [file_record(first), file_record(second), file_record(first)]

    legacy_flags = ["--v62-aux-autonet-ckpt", str(second), "--v62-aux-autonet-alpha", "0.47"]
    legacy = goal.parse_args(cli + legacy_flags)
    fallback = goal.parse_args(cli + legacy_flags + ["--v62-aux-autonet-sot-alpha", "1",
                                                    "--v62-aux-autonet-turn0-ckpt", str(first)])
    assert goal.server_command(fallback, "learner") == goal.server_command(legacy, "learner") + [
        "--v62-aux-autonet-sot-alpha0", "1.0", "--v62-aux-autonet-turn0-ckpt0", str(first),
    ]
    assert goal.fingerprint(fallback, [], {}) == dict(goal.fingerprint(legacy, [], {}), aux_autonet_sot_alpha=1.0,
                                                     aux_autonet_turn0=[file_record(first)])


def test_turn0_inherits_alpha_without_legacy_checkpoint(evaluation, tmp_path):
    cli, _ = evaluation
    checkpoint = make_file(tmp_path, "turn0.pt")
    plain = goal.parse_args(cli)
    plain_command = goal.server_command(plain, "learner")
    plain_fingerprint = goal.fingerprint(plain, [], {})
    digests = set()
    for alpha in (0.37, 0.81):
        tuned = goal.parse_args(cli + ["--v62-aux-autonet-turn0-ckpt", str(checkpoint),
                                      "--v62-aux-autonet-alpha", str(alpha)])
        assert goal.server_command(tuned, "learner") == plain_command + [
            "--v62-aux-autonet-alpha0", str(alpha), "--v62-aux-autonet-turn0-ckpt0", str(checkpoint),
        ]
        fingerprint = goal.fingerprint(tuned, [], {})
        assert fingerprint == dict(plain_fingerprint, aux_autonet_alpha=alpha,
                                   aux_autonet_turn0=[file_record(checkpoint)])
        digests.add(goal.digest_json(fingerprint))
    assert len(digests) == 2


def test_frozen_opponent_commands_unchanged(evaluation, tmp_path):
    cli, _ = evaluation
    plain = goal.parse_args(cli)
    tuned = goal.parse_args(cli + ["--v62-aux-autonet-sot-ckpt", str(tmp_path / "sot.pt"),
                                  "--v62-aux-autonet-sot-alpha", ".8",
                                  "--v62-aux-autonet-turn0-ckpt", str(tmp_path / "turn0.pt"),
                                  "--v62-aux-autonet-turn0-alpha", ".1"])
    expected = [goal.PYTHON, goal.EXP / "v62/gpu_server.py", "--port", "0", "--device", "cuda", "--bf16",
                "--max-batch", "128", "--coalesce-ms", "0.5"]
    if plain.opp_preset == "v7":
        pins = goal.V7_BASELINE["checkpoints"]

        def members(names):
            return ",".join(pins[name]["path"] for name in names.split())

        expected += ["--v62-ckpt1", pins["base"]["path"],
                     "--v62-policy-ensemble1", members("base policy_vp4 policy_ss4"),
                     "--v62-policy-weights1", "0.45,0.35,0.2",
                     "--v62-value-ensemble1", members("base value_f5 value_mw"),
                     "--v62-value-weights1", "0.4,0.3,0.3",
                     "--v62-value-mask-modes1", "legacy,legacy,legacy",
                     "--v62-eot-only-value", "--v62-eot-mask-mode1", "legacy",
                     "--v62-aux-autonet-ckpt1", members("aux_value_bc aux_value_s2"),
                     "--v62-aux-autonet-alpha1", "0.7", "--v62-aux-autonet-turn01",
                     "--v62-aux-autonet-policy-ckpt1", pins["aux_policy_bc"]["path"],
                     "--v62-aux-autonet-policy-alpha1", "0.15", "--policy-logit-scale1", "0.0"]
    else:
        expected += ["--legacy-ckpt1", plain.opp_ckpt.resolve()]
    assert goal.server_command(tuned, "opponent") == goal.server_command(plain, "opponent") == expected


@pytest.mark.parametrize("flags,message", [
    (["--v62-aux-autonet-turn0-alpha", ".25"], "Positive --v62-aux-autonet-turn0-alpha requires"),
    (["--v62-aux-autonet-sot-alpha", "nan"], "--v62-aux-autonet-sot-alpha: AutoNet alpha must be in [0, 1]"),
    (["--v62-aux-autonet-sot-ckpt", "s.pt,,t.pt"], "--v62-aux-autonet-sot-ckpt: Empty item"),
])
def test_goal60_early_route_validation(flags, message, tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        goal.parse_args(["--ckpt", "learner.pt", "--out-dir", str(tmp_path), *flags])
    assert message in capsys.readouterr().err
