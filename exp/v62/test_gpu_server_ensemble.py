from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pytest
import torch

from exp.v62 import gpu_server as gpu


def save_v62(path, **metadata):
    path.parent.mkdir(parents=True)
    cfg = gpu.V62Config(vocab_size=272, d_model=16, n_heads=1, n_layers=1, ffn_dim=32)
    state = gpu.V62RawPolicyModel(cfg).state_dict()
    torch.save(dict(config=cfg, model=state, **metadata), path)


@pytest.fixture
def stale_member(tmp_path):
    member = tmp_path / "checkpoints" / "v7" / "policy_ss4" / "final.pt"
    save_v62(member, tokenizer_path=str(tmp_path / "old" / "tokenizer.json"))
    return member


def test_policy_member_reuses_inline_anchor_tokenizer(stale_member):
    anchor = stale_member.parent.parent / "base" / "best.pt"
    save_v62(anchor, tokenizer={"cards": {"ANCHOR": [42]}})
    args = SimpleNamespace(device="cpu", max_batch=None, bf16=False, tokenizer=None, raw_heads=None,
                           v62_policy_ensemble0=f"{anchor},{stale_member}")
    worker = gpu.MixedWorker(args)
    try:
        worker.add_v62(0, anchor, args)
        base = worker.slots[0][0]
        member, _ = worker.policy_ensembles[base][1]
        assert member is not base
        assert worker.encoders[member][0].tokenizer is worker.encoders[base][0].tokenizer
    finally:
        worker.close()


def test_standalone_member_finds_release_tokenizer(stale_member):
    gpu.V62Tokenizer(cards={"RELEASE": [42]}).save(stale_member.parent.parent / "tokenizer.json")
    _, tok = gpu.load_v62(stale_member, None)
    assert tok.card_tokens == {"RELEASE": (42,)}


def test_missing_explicit_tokenizer_does_not_fall_back(stale_member):
    gpu.V62Tokenizer().save(stale_member.parent / "tokenizer.json")
    missing = stale_member.parent / "missing.json"
    with pytest.raises(FileNotFoundError) as exc:
        gpu.load_v62(stale_member, missing, fallback_tokenizer=gpu.V62Tokenizer())
    assert Path(exc.value.filename) == missing


def row(i, bucket):
    meta = {"turn0": [], "eot": [[6, 1, 0, 0, 0]], "sot": [[6, 0, 0, 0, 0]]}[bucket]
    return dict(id=i, ev_src=[1] * len(meta), ev_meta=meta, played=[], tok_zone=[3], act_ids=[])


def routing_worker(auxiliary=None, **overrides):
    worker = object.__new__(gpu.MixedWorker)
    worker.encoders = {"base": None}
    worker.aux_autonet = {"base": auxiliary} if auxiliary else {}
    worker.aux_autonet_value_routes = {"base": overrides} if overrides else {}
    calls = []

    def base(_, rows):
        calls.append(("base", [r["id"] for r in rows]))
        return [np.float32(-0.71 + .013 * r["id"]) for r in rows]

    def aux(members, rows):
        calls.append((members, [r["id"] for r in rows]))
        start = {"legacy": .81, "sot": 1.32, "turn0": -1.72}[members[0]]
        return np.asarray([start + .009 * r["id"] for r in rows], dtype=np.float32)

    worker._predict_base_value = base
    worker._predict_autonet = aux
    return worker, calls


@pytest.mark.parametrize("meta,expected", [
    ([], False), ([[6, 1]], True), ([[6, 0]], False), ([[6, 2]], False), ([[5, 1]], False),
    ([[6, 1], [6, 0]], False), ([[6, 1], [1, 1]], False), ([[1, 1], [6, 1]], True),
])
def test_exact_last_event_eot(meta, expected):
    assert gpu.is_eot({"ev_meta": np.asarray(meta, dtype=np.uint8)}) is expected


def test_eot_coerces_last_event_fields_to_int():
    assert gpu.is_eot({"ev_meta": [["6", "1"]]}) is True
    assert gpu.is_eot({"ev_meta": [["6", "2"]]}) is False


def test_turn0_precedes_eot_and_interleaved_rows_use_exact_routes():
    worker, calls = routing_worker((("legacy",), .23, True), sot=(("sot",), 1.0), turn0=(("turn0",), .61))
    rows = [row(i, kind) for i, kind in enumerate(("sot", "turn0", "eot", "turn0", "sot", "eot"))]
    # With Turn0's true wire fields, even stale EOT metadata cannot change the route.
    rows[1]["ev_meta"] = [[6, 1]]
    actual = worker.predict("base", 0, None, 2, rows)
    assert calls == [(("sot",), [0, 4]), (("turn0",), [1, 3]), (("legacy",), [2, 5]), ("base", [1, 2, 3, 5])]

    expected = []
    for r, start, alpha in zip(rows, [1.32, -1.72, .81, -1.72, 1.32, .81], [1., .61, .23, .61, 1., .23]):
        v = np.asarray([start + .009 * r["id"]], dtype=np.float32)
        b = np.asarray([-.71 + .013 * r["id"]], dtype=np.float32)
        expected.append((v if alpha == 1. else (1. - alpha) * b + alpha * v)[0])
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32))


def test_pure_sot_shares_auxiliary_batch_but_never_runs_base():
    legacy = ("legacy",)
    worker, calls = routing_worker((legacy, .37, False), sot=(legacy, 1.0), turn0=((), 0.0))
    rows = [row(i, kind) for i, kind in enumerate(("eot", "sot", "turn0", "sot", "eot"))]
    results = worker.predict("base", 0, None, 2, rows)
    assert calls == [("base", [2]), (legacy, [0, 1, 3, 4]), ("base", [0, 4])]
    np.testing.assert_array_equal([results[1], results[3]], np.asarray([.819, .837], dtype=np.float32))
    base = np.asarray([-.71, -.658], dtype=np.float32)
    aux = np.asarray([.81, .846], dtype=np.float32)
    np.testing.assert_array_equal([results[0], results[4]], .63 * base + .37 * aux)


@pytest.mark.parametrize("bucket,index", [("turn0", 0), ("sot", 1)])
def test_explicit_zero_disables_legacy_auxiliary_for_bucket(bucket, index):
    legacy = ("legacy",)
    worker, calls = routing_worker((legacy, 1., True), **{bucket: ((), 0.)})
    rows = [row(0, "turn0"), row(1, "sot"), row(2, "eot")]
    results = worker.predict("base", 0, None, 2, rows)
    assert calls == [("base", [index]), (legacy, [i for i in range(3) if i != index])]
    assert results[index] == np.float32(-.71 + .013 * index)


@pytest.mark.parametrize("legacy_turn0", [False, True])
@pytest.mark.parametrize("alpha", [.37, 1.0])
def test_legacy_batches_and_float32_arithmetic_are_unchanged(legacy_turn0, alpha):
    legacy = ("legacy",)
    worker, calls = routing_worker((legacy, alpha, legacy_turn0))
    rows = [row(i, kind) for i, kind in enumerate(("sot", "turn0", "eot", "turn0", "sot"))]
    selected = [0, 1, 2, 3, 4] if legacy_turn0 else [0, 2, 4]
    actual = worker.predict("base", 0, None, 2, rows)
    assert calls == (([] if legacy_turn0 else [("base", [1, 3])]) + [(legacy, selected)]
                     + ([("base", selected)] if alpha < 1. else []))
    base = np.asarray([-.71 + .013 * i for i in range(len(rows))], dtype=np.float32)
    aux = np.asarray([.81 + .009 * i for i in selected], dtype=np.float32)
    expected = base.copy()
    expected[selected] = aux if alpha == 1. else (1. - alpha) * base[selected] + alpha * aux
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint32), expected.view(np.uint32))

    # An explicit override identical to the legacy route should not split the batch either.
    worker.aux_autonet_value_routes = {"base": {"sot": (legacy, alpha)}}
    old_calls = calls[:]
    calls.clear()
    np.testing.assert_array_equal(np.asarray(worker.predict("base", 0, None, 2, rows)).view(np.uint32),
                                  expected.view(np.uint32))
    assert calls == old_calls


@pytest.mark.parametrize("opcode", [1, 3])
@pytest.mark.parametrize("member_count", [1, 2])
@pytest.mark.parametrize("ensemble", [False, True])
def test_pure_autonet_policy_skips_base(monkeypatch, opcode, member_count, ensemble):
    worker, calls = routing_worker()
    members = [(i, 4, SimpleNamespace(), np.array([0, i + 2]), i, (), ()) for i in range(member_count)]
    worker.aux_autonet_policy = {"base": (members, 1.0)}
    if ensemble:
        worker.policy_ensembles = {"base": [("base", 1.0)]}
    rows = [dict(row(0, "turn0"), act_ids=[[1, 0], [0, 1]]), dict(row(1, "eot"), act_ids=[[1, 1]])]
    predictions = [[(.2, [1., 3.]), (-.4, [5.])], [(.8, [4., -1.]), (.2, [-2.])]]

    def unexpected(*args):
        pytest.fail("Pure AutoNet policy must not run base inference")

    def predict(_, model, size, cfg, op, remapped, **kwargs):
        assert op == opcode and kwargs["_wire_batch"] is False
        assert remapped[0]["act_ids"][0, 0] == model + 2
        calls.append(model)
        return predictions[model]

    worker._predict_v62 = worker._predict_ensemble = unexpected
    monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", predict)
    results = worker.predict("base", 0, None, opcode, rows)
    assert calls == list(range(member_count))
    for r, (value, logits), votes in zip(rows, results, zip(*predictions[:member_count]), strict=True):
        assert value == pytest.approx(np.mean([v for v, _ in votes]))
        expected = np.mean([gpu.policy_log_softmax(lg, len(r["act_ids"])) for _, lg in votes], axis=0)
        assert logits.dtype == np.float32
        np.testing.assert_allclose(logits, expected)


def test_pure_autonet_policy_preserves_turn0_and_eot_value_routes():
    legacy = ("legacy",)
    worker, calls = routing_worker((legacy, .65, False), turn0=(legacy, 1.0))
    worker.aux_autonet_policy = {"base": (legacy, 1.0)}
    results = worker.predict("base", 0, None, 2, [row(0, "turn0"), row(1, "eot")])
    assert calls == [(legacy, [0, 1]), ("base", [1])]
    assert results[0] == np.float32(.81)
    assert results[1] == pytest.approx(.35 * (-.71 + .013) + .65 * (.81 + .009))


def test_policy_opcodes_ignore_value_routes():
    worker, calls = routing_worker(sot=(("sot",), 1.), turn0=(("turn0",), 1.))
    rows = [row(0, "sot"), row(1, "turn0")]
    worker._predict_v62 = lambda model, opcode, rs: [(model, opcode, r["id"]) for r in rs]
    for opcode in (1, 3):
        assert worker.predict("base", 0, None, opcode, rows) == [("base", opcode, 0), ("base", opcode, 1)]
    assert not calls


def server_args(monkeypatch, *flags):
    class Parsed(Exception):
        pass

    def capture(args):
        raise Parsed(args)

    monkeypatch.setattr(gpu.sys, "argv", ["gpu_server.py", "--device", "cpu", *flags])
    monkeypatch.setattr(gpu.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(gpu, "MixedWorker", capture)
    with pytest.raises(Parsed) as result:
        gpu.main()
    return result.value.args[0]


def test_server_cli_defaults_and_fallbacks(monkeypatch):
    args = server_args(monkeypatch, "--v62-ckpt0", "base.pt")
    for slot in ("0", "1"):
        for bucket in ("sot", "turn0"):
            assert getattr(args, f"v62_aux_autonet_{bucket}_ckpt{slot}") is None
            assert getattr(args, f"v62_aux_autonet_{bucket}_alpha{slot}") is None
        assert gpu.resolve_autonet_value_routes(args, [], .5, slot) == {}

    args = server_args(monkeypatch, "--v62-ckpt0", "base.pt", "--v62-policy-ensemble1", "p.pt",
                       "--v62-aux-autonet-ckpt0", "a.pt,a.pt,b.pt", "--v62-aux-autonet-alpha0", ".42",
                       "--v62-aux-autonet-sot-alpha0", ".81", "--v62-aux-autonet-turn0-ckpt0", "t.pt",
                       "--v62-aux-autonet-sot-ckpt1", "s.pt", "--v62-aux-autonet-turn0-alpha1", "0")
    assert gpu.resolve_autonet_value_routes(args, gpu.csv_items(args.v62_aux_autonet_ckpt0), .42, "0") == {
        "sot": (["a.pt", "a.pt", "b.pt"], .81), "turn0": (["t.pt"], .42),
    }
    assert gpu.resolve_autonet_value_routes(args, [], .5, "1") == {"sot": (["s.pt"], 1.0), "turn0": ([], 0.0)}


@pytest.mark.parametrize("flags,message", [
    (("--legacy-ckpt0", "base.pt", "--v62-aux-autonet-sot-alpha0", "0"), "require a v6.2 policy in slot 0"),
    (("--v62-ckpt0", "base.pt", "--v62-aux-autonet-turn0-ckpt1", "t.pt"), "require a v6.2 policy in slot 1"),
    (("--v62-ckpt1", "base.pt", "--v62-aux-autonet-sot-alpha1", ".7"),
     "Positive --v62-aux-autonet-sot-alpha1 requires"),
    (("--v62-ckpt0", "base.pt", "--v62-aux-autonet-turn0-ckpt0", "t.pt,"),
     "--v62-aux-autonet-turn0-ckpt0: Empty item"),
    *[
        (("--v62-ckpt0", "base.pt", "--v62-aux-autonet-turn0-alpha0", alpha),
         "--v62-aux-autonet-turn0-alpha0: AutoNet alpha must be in [0, 1]")
        for alpha in ("nan", "inf", "1.01", "-0.01")
    ],
])
def test_server_cli_rejects_invalid_routes(monkeypatch, capsys, flags, message):
    monkeypatch.setattr(gpu.sys, "argv", ["gpu_server.py", "--device", "cpu", *flags])
    with pytest.raises(SystemExit, match="2"):
        gpu.main()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("spec", ["", " ", ",a.pt", "a.pt,", "a.pt, ,b.pt"])
def test_legacy_value_strict_csv(monkeypatch, spec):
    with pytest.raises(SystemExit, match="2"):
        server_args(monkeypatch, "--legacy-ckpt0", "p.pt", "--legacy-value-ckpt0", spec)


@pytest.mark.parametrize("flags", [
    (), ("--legacy-ckpt1", "other.pt"), ("--v62-ckpt0", "base.pt"),
    ("--legacy-ckpt0", "p.pt", "--v62-policy-ensemble0", "base.pt"),
    ("--legacy-ckpt0", "p.pt", "--v62-value-ckpt0", "base.pt"),
    ("--legacy-ckpt0", "p.pt", "--v62-aux-autonet-ckpt0", "aux.pt"),
])
def test_legacy_value_requires_matching_legacy_slot(monkeypatch, flags):
    with pytest.raises(SystemExit, match="2"):
        server_args(monkeypatch, *flags, "--legacy-value-ckpt0", "value.pt")


def test_eval2x_legacy_shared_and_split_cli(monkeypatch):
    learner = ["--legacy-ckpt0", "policy.pt", "--legacy-value-ckpt0", " a.pt, b.pt "]
    opponent = ["--v62-ckpt1", "base.pt", "--v62-policy-ensemble1", "p.pt,q.pt",
                "--v62-value-ensemble1", "x.pt,y.pt", "--v62-eot-only-value",
                "--v62-aux-autonet-ckpt1", "aux.pt", "--v62-aux-autonet-turn01"]
    for flags in (learner + opponent, learner, opponent):
        args = server_args(monkeypatch, *flags)
        assert args.legacy_value_ckpt0 == (["a.pt", "b.pt"] if learner[0] in flags else None)
        assert args.v62_policy_ensemble1 == ("p.pt,q.pt" if opponent[0] in flags else None)
    args = server_args(monkeypatch, "--legacy-ckpt1", "p.pt", "--legacy-value-ckpt1", "v.pt")
    assert args.legacy_value_ckpt1 == ["v.pt"]


@pytest.mark.parametrize("paths,expected", [([], [9, 10]), (["a.pt"], [-4, -3]), (["a.pt", "b.pt"], [1, 2])])
def test_legacy_value_routing_and_vocab(monkeypatch, tmp_path, paths, expected):
    monkeypatch.chdir(tmp_path)
    Path("p.pt").touch()
    vocabs = {"p.pt": {"A": 1, "B": 2, "TAG_406": 3},
              "a.pt": {"TAG_406": 1, "A": 2}, "b.pt": {"B": 1, "TAG_406": 2, "A": 3}}
    scores = {"p.pt": 9, "a.pt": -4, "b.pt": 6}
    calls, loads = [], []

    def load(path, device, **kwargs):
        assert device.type == "cpu" and kwargs["eot_mask_version"] == 3
        name = Path(getattr(path, "name", path)).name
        loads.append(name)
        model = torch.nn.Identity()
        model.name = name
        model.config = gpu.AutoConfig(comp_role_vocab=9 if name == "b.pt" else 8,
                                      mask_eot_dead_features=True, eot_mask_version=3)
        return model, vocabs[name]

    def predict(_, model, size, cfg, opcode, rows, **kwargs):
        calls.append((model.name, opcode, len(rows)))
        assert not model.training and size == len(vocabs[model.name])
        if model.name != "p.pt":
            assert opcode == 2 and kwargs["tag406_id"] == vocabs[model.name]["TAG_406"]
            assert (kwargs["global_strip_ids"], kwargs["eot_strip_ids"]) == gpu.wire.eot_mask_tag_ids(
                vocabs[model.name], cfg)
            ids = [2, 0, 1, 0] if model.name == "a.pt" else [3, 1, 2, 0]
            for r in rows:
                np.testing.assert_array_equal(r["tok_ids"], ids)
                np.testing.assert_array_equal(r["tok_comp_ids"], [ids[:2]])
                np.testing.assert_array_equal(r["tok_comp_roles"], [[2 if model.name == "a.pt" else 8, 1]])
                np.testing.assert_array_equal(r["ev_src"], [ids[1]])
        return [scores[model.name] + r["id"] for r in rows]

    monkeypatch.setattr(gpu.wire, "load_checkpoint", load)
    monkeypatch.setattr(gpu, "load_checkpoint", load)
    monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", predict)
    worker = gpu.MixedWorker(SimpleNamespace(device="cpu", max_batch=8, bf16=False))
    try:
        worker.add_legacy(0, "p.pt", paths, 3)
        policy, vocab, cfg, *_ = worker.slots[0]
        assert vocab == vocabs["p.pt"] and not worker.encoders
        assert loads == ["p.pt", *paths]
        rows = [dict(id=i, tok_ids=[1, 2, 3, 0], tok_comp_ids=[[1, 2]],
                     tok_comp_roles=[[8, 1]], ev_src=[2]) for i in range(2)]
        for op in (1, 3):
            assert worker.predict(policy, len(vocab), cfg, op, rows) == [9, 10]
        np.testing.assert_array_equal(worker.submit(worker.slots[0], 2, rows), expected)
        assert calls == [("p.pt", 1, 2), ("p.pt", 3, 2)] + [(p, 2, 2) for p in paths or ["p.pt"]]
        assert rows[0]["tok_ids"] == [1, 2, 3, 0] and rows[0]["tok_comp_roles"] == [[8, 1]]
        worker.reload(0, "p.pt", eot_mask_version=3)
        assert worker.submit(worker.slots[0], 2, rows) == [9, 10]
    finally:
        worker.close()


def test_eval2x_legacy_values_stay_on_legacy_lane():
    worker = object.__new__(gpu.MixedWorker)
    worker.encoders = {"opponent": object()}
    worker.legacy_values = {"learner": ["value"]}
    worker.eval2x_legacy = True
    calls = []

    def lane(index):
        return SimpleNamespace(submit=lambda slot, op, rows: calls.append((index, slot[0], op)))

    worker.eval2x_lanes = [lane(0), lane(1)]
    for model in ("learner", "opponent"):
        for op in (1, 2):
            worker.submit((model,), op, [{}])
    assert calls == [(0, "learner", 3), (0, "learner", 2), (1, "opponent", 3), (1, "opponent", 2)]


def test_add_v62_rejects_override_without_v62_policy():
    worker = object.__new__(gpu.MixedWorker)
    args = SimpleNamespace(v62_aux_autonet_turn0_ckpt0="turn0.pt")
    with pytest.raises(ValueError, match="require a v6.2 policy in slot 0"):
        worker.add_v62(0, None, args)


def test_auxiliary_checkpoint_loads_once_per_slot_without_deduping_votes(monkeypatch, tmp_path):
    common, second = tmp_path / "aux.pt", tmp_path / "second.pt"
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "sub" / ".." / common.name
    loads, votes = [], []

    class AuxModel:
        config = SimpleNamespace(arch_version=3)

        def __init__(self, value):
            self.value = value

        def eval(self):
            return self

    def load(checkpoint, device):
        assert device.type == "cpu"
        path = Path(checkpoint).resolve()
        loads.append(path)
        return AuxModel(3. if path == common else 0.), {"": 0}

    def predict(_, model, size, cfg, opcode, rows, **kwargs):
        assert opcode == 2
        votes.append(model)
        return [model.value] * len(rows)

    monkeypatch.setattr(gpu, "load_checkpoint", load)
    monkeypatch.setattr(gpu, "load_v62", lambda *_, **kwargs: (object(), SimpleNamespace(card_tokens={})))
    monkeypatch.setattr(gpu.wire, "eot_mask_tag_ids", lambda *_: ((), ()))
    monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", predict)
    worker = object.__new__(gpu.MixedWorker)
    worker.encoders, worker.slots, worker.eot_mask_modes = {}, {}, {}
    worker.aux_autonet, worker.aux_autonet_value_routes, worker.aux_autonet_policy = {}, {}, {}
    worker.device = torch.device("cpu")
    worker.v62_eot_mask = True
    monkeypatch.setattr(worker, "_register_v62", lambda model, *_: worker.encoders.update({model: None}))
    args = SimpleNamespace(tokenizer=None, raw_heads=None)
    for slot in (0, 1):
        setattr(args, f"v62_aux_autonet_ckpt{slot}", f"{common},{alias},{second}")
        setattr(args, f"v62_aux_autonet_sot_alpha{slot}", 1.)
        setattr(args, f"v62_aux_autonet_turn0_ckpt{slot}", str(alias))
        setattr(args, f"v62_aux_autonet_policy_ckpt{slot}", f"{second},{alias}")
        setattr(args, f"v62_aux_autonet_policy_alpha{slot}", .2)
        worker.add_v62(slot, tmp_path / "base.pt", args)
        base = worker.slots[slot][0]
        legacy, _, _ = worker.aux_autonet[base]
        sot, alpha = worker.aux_autonet_value_routes[base]["sot"]
        turn0, turn0_alpha = worker.aux_autonet_value_routes[base]["turn0"]
        policy, _ = worker.aux_autonet_policy[base]
        assert alpha == 1. and turn0_alpha == .5
        assert len(sot) == 3 and all(a is b for a, b in zip(sot, legacy))
        assert legacy[0] is legacy[1] is turn0[0] is policy[1]
        assert legacy[2] is policy[0]
        assert worker.predict(base, 0, None, 2, [row(0, "sot")]) == [2.]
        assert votes[-3:] == [member[0] for member in legacy]
    assert loads == [common, second, common, second]


@torch.inference_mode()
def test_autonet_v4_wire_token_missing_from_v62(monkeypatch):
    from v62.tokenizer import V62Tokenizer
    from exp.v62.test_v62_search_value import _make_wire_row

    token = "GLOBAL_RAFAAM_PROGRESS"
    tok = V62Tokenizer(cards={"A": [17]})
    model = gpu.V622Model(gpu.V622Config(
        vocab_size=64, d_model=32, n_heads=4, ptr_dim=8, ffn_dim=48,
        n_reader_layers=1, n_game_layers=1, categorical=True, max_seq_len=64)).eval()
    aux = torch.nn.Identity()
    aux.config = gpu.AutoConfig()
    v4 = {"": 0, token: 1, "A": 2}
    monkeypatch.setattr(gpu, "load_v62", lambda *_, **kwargs: (model, tok))
    monkeypatch.setattr(gpu, "load_checkpoint", lambda *_: (aux, v4))
    args = SimpleNamespace(device="cpu", max_batch=1, bf16=False, v62_cache=False,
                           tokenizer=None, raw_heads=None, v62_aux_autonet_ckpt0="v4.pt",
                           v62_aux_autonet_policy_ckpt0="v4.pt", v62_aux_autonet_policy_alpha0=.5)
    worker = gpu.MixedWorker(args)
    try:
        worker.add_v62(0, Path("base.pt"), args)
        vocab = worker.slots[0][1]
        wire_id = vocab[token]
        encoder, *_, lookup = worker.encoders[model]
        assert wire_id > 0 and token not in tok.card_tokens
        assert lookup[0][wire_id] == 0 and lookup[0].max() <= encoder.catalog.size
        members = worker.aux_autonet[model][0]
        assert members[0][3][wire_id] == v4[token] != 0

        r = _make_wire_row([], tag_ids=[wire_id], zones=[3])
        r.update(deck=[wire_id], act_ids=[[wire_id, 0]], act_info=[[1, 1, 0, 0, 0]], act_flags=[[0] * 4])
        batch = gpu.encode_wire_batch_v2([r], encoder, *lookup)
        assert not batch["card_gid"].any() and not batch["src_gid"].any()
        worker.mw_encoder = gpu.MWEncoder(verify=True)
        base = worker._predict_v62(model, 3, [r])
        assert worker.mw_encoder.stats["verified_calls"] == 1

        def predict(_, target, size, cfg, opcode, rows, **kwargs):
            assert target is aux and rows[0]["tok_ids"][0] == v4[token]
            assert rows[0]["act_ids"][0, 0] == v4[token]
            return [.25] if opcode == 2 else [(.25, np.zeros(1))]

        monkeypatch.setattr(gpu.wire.InferenceWorker, "predict", predict)
        assert worker._predict_autonet(members, [r])[0] == .25
        blended = worker._blend_autonet_policy(base, *worker.aux_autonet_policy[model], 3, [r])
        assert blended[0][0] == base[0][0] and np.isfinite(blended[0][1]).all()
    finally:
        worker.close()
