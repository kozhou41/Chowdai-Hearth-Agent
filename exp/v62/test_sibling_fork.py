"""CPU-only checks for the sibling harness."""

import json
import zlib
from collections import Counter

import pytest

import torch

from exp.v62 import sibling_fork as sf


# Encoding tests

@pytest.fixture
def tiny_model():
    from exp.v62.model_v2 import V622Config, V622Model
    from exp.v62.tokenizer import V62Tokenizer
    from exp.v62.encoder_v2 import V622Encoder

    tok = V62Tokenizer(cards={"public": [11], "other": [12]})
    model = V622Model(V622Config(d_model=32, n_heads=2, n_reader_layers=1,
                                  n_game_layers=1, ffn_dim=64, ptr_dim=16)).eval()
    model.build_card_cache(tok)
    return model, V622Encoder(tok)


def _eot():
    state = dict(Dense128=[1.] * 128, Tokens=[], OwnDeck=[dict(Id="public", Count=1)],
                 OppPlayed=[])
    end = dict(EventType=6, IsOwn=1, TargetSide=0, TurnStep=2, Turn=6)
    return dict(Seat=1, EventCursor=900, State=state, Events=[end], Hash="eot")


@pytest.mark.parametrize("tail", [[], [dict(EventType=5, IsOwn=1)], [dict(EventType=6, IsOwn=0)]])
def test_masked_step_requires_own_end(tail):
    eot = _eot()
    eot["Events"] = eot["Events"] + tail if tail else []
    with pytest.raises(ValueError, match="own end-turn"):
        sf.masked_step(None, eot)


def test_value_feature_cached_parity(tiny_model):
    from exp.v62.encoder_v2 import collate_steps_v2

    model, enc = tiny_model
    eot = _eot()
    steps = [sf.masked_step(enc, eot)]
    eot["State"]["OwnDeck"].append(dict(Id="other", Count=2))
    steps.append(sf.masked_step(enc, eot))
    batch = collate_steps_v2(steps, enc.tokenizer, use_cache=True)
    assert "card_bpe_ids" not in batch
    norm = []
    hook = model.norm.register_forward_hook(lambda _, inputs, output: norm.append(output))
    with torch.inference_mode():
        _, expected = model(batch, value_only=True)
        hook.remove()
        h, v0 = sf.extract_value_feat(model, batch)
        assert h.shape == (2, 32)
        assert torch.equal(h, norm[0][torch.arange(2), batch["value_pos"]])
        assert torch.equal(v0, expected)
        assert torch.equal(v0, model.value_head(h.unsqueeze(1)).flatten())


def test_mixed_jsonl_skips_non_own_end(tmp_path, tiny_model):
    bad = _eot()
    bad["Events"].append(dict(EventType=13, IsOwn=False))
    row = dict(Seed=1, Seat=1, Swap=False, Turn=6, Ordinal=0, DeckA="a", DeckB="b",
               Scope="full_line_eot", Stratum="test", IsRandomA=False, IsRandomB=False,
               EotA=_eot(), EotB=_eot(), LastEventOwnEndA=True, LastEventOwnEndB=False,
               OwnWinA=0., OwnWinB=1.)
    rows = [row, dict(row, EotA=bad), dict(row, EotA=bad, EotB=bad), row]
    source, dest = tmp_path / "pairs.jsonl", tmp_path / "shard.pt"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    meta = sf.encode_jsonl(source, dest, *tiny_model, batch_size=2)
    shard = torch.load(dest, map_location="cpu", weights_only=True)
    assert meta[1]["last_event_own_end_a"] is False
    assert meta[1]["last_event_own_end_b"] is True
    assert [sf.exclusion(m) for m in meta] == [None, "non_eot", "non_eot", None]
    for side, valid in (("a", [True, False, False, True]), ("b", [True, True, False, True])):
        logits = shard["v0_" + side]
        assert torch.isfinite(logits).tolist() == valid
        assert torch.isnan(logits[~torch.tensor(valid)]).all()
        assert shard["h_" + side].any(dim=1).tolist() == valid
    report = sf.pilot_summary(meta, [Counter() for _ in range(5)], 1, 0)
    assert report["non_own_end_eot"] == 2


def test_masked_tail_and_shard(tmp_path, tiny_model):
    from dataclasses import asdict

    model, enc = tiny_model
    eot = _eot()
    step = sf.masked_step(enc, eot)
    dense = step.numeric["dense"][1][0]
    assert dense[76] == 0 and dense[107] == 0
    assert eot["State"]["Dense128"][76] == 1
    row = dict(EotA=eot, EotB=eot, OwnWinA=0., OwnWinB=1., PathA="a", PathB="b")
    source, dest = tmp_path / "pairs.jsonl", tmp_path / "shard.pt"
    source.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, EotB=None, OwnWinB=None)))
    ckpt = tmp_path / "tiny.pt"
    torch.save(dict(model=model.state_dict(), config=asdict(model.config),
                    tokenizer=dict(cards={"public": [11], "other": [12]})), ckpt)
    sf.main(["encode-jsonl", "--device", "cpu", "--ckpt", str(ckpt),
             "--jsonl", str(source), "--out", str(dest), "--batch-size", "2"])
    shard = torch.load(dest, map_location="cpu", weights_only=True)
    assert shard["h_a"].shape == (2, 32) and shard["h_a"].dtype == torch.float16
    assert torch.equal(shard["h_a"][0], shard["h_b"][0])
    assert shard["d"][0] == 1 and torch.isnan(shard["d"][1])
    assert not shard["metadata"][1]["has_eot_b"]


def test_capture_dry_run(tmp_path, capsys):
    sf.main(["capture", "--dry-run", "--ckpt", "missing.pt", "--out-dir", str(tmp_path),
             "--seeds", "65", "--first", "12"])
    cmd = json.loads(capsys.readouterr().out)
    assert len(cmd["chunks"]) == 2
    assert "seeds=64" in cmd["chunks"][0]
    assert "first=76" in cmd["chunks"][1] and "seeds=1" in cmd["chunks"][1]
    assert not list(tmp_path.iterdir())



def test_mock_capture_bounded_chunks(tmp_path, monkeypatch, tiny_model):
    from contextlib import nullcontext
    from types import SimpleNamespace

    row = dict(Seed=0, Seat=1, Swap=0, Turn=4, Ordinal=0, DeckA="x", DeckB="y",
               Scope="full_line_eot", Stratum="aa_check", IsRandomA=False, IsRandomB=False,
               LastEventOwnEndA=True, LastEventOwnEndB=True,
               Error=None, EotA=_eot(), EotB=_eot(), OwnWinA=1., OwnWinB=1.)
    checks = []

    def reserve(path):
        checks.append(path)
        return SimpleNamespace(free=10.5 * 2**30)

    def mock_run(cmd, **kwargs):
        opts = dict(arg.split("=", 1) for arg in cmd[2:])
        first = int(opts["first"])
        assert int(opts["seeds"]) == 1
        assert len(checks) == first + 1
        sf.Path(opts["out"]).write_text(json.dumps(dict(row, Seed=first, AaMismatch=bool(first))))
        summary = dict(pairs=1, errors=0, aa_mismatches=first, observer_parity_mismatches=0)
        return SimpleNamespace(returncode=0, stdout=json.dumps(summary).encode())

    monkeypatch.setattr(sf, "local_server", lambda a: nullcontext(123))
    monkeypatch.setattr(sf, "load_extractor", lambda a: tiny_model)
    monkeypatch.setattr(sf.subprocess, "run", mock_run)
    monkeypatch.setattr(sf.shutil, "disk_usage", reserve)
    sf.main(["capture", "--ckpt", "missing.pt", "--out-dir", str(tmp_path),
             "--seeds", "2", "--chunk-seeds", "1", "--audit-raw-roots", "1"])
    report = json.loads((tmp_path / "pilot_summary.json").read_text())
    assert report["exact_match_rate_det"] == .5 and report["aa_mismatches"] == 1
    assert report["usable_roots"] == 1 and report["roots"] == 2
    assert len(list(tmp_path.glob("shard-*.pt"))) == 2
    assert list(tmp_path.rglob("*.jsonl")) == [tmp_path / "audit.jsonl"]
    assert len((tmp_path / "audit.jsonl").read_text().splitlines()) == 1




# Residual tests


def test_zero_init_and_swap_symmetry():
    gen = torch.Generator().manual_seed(122)
    h = torch.randn(16, 2, 7, generator=gen)
    v0 = torch.randn(16, 2, generator=gen)
    for intercept in (False, True):
        delta = sf.Residual(7, intercept)(h)
        assert torch.equal(delta, torch.zeros_like(v0))
        assert torch.equal(v0 + delta, v0)
    delta = torch.randn(16, 2, generator=gen)
    z = torch.rand(16, 2, generator=gen)
    d = z[:, 1] - z[:, 0]
    loss = sf.paired_loss(v0, delta, z, d)
    swapped = sf.paired_loss(v0.flip(1), delta.flip(1), z.flip(1), -d)
    torch.testing.assert_close(loss, swapped)


def _shard(seeds, d):
    rows = [dict(seed=s, seat=1, swap=0, turn=9, ordinal=0, path_a="A", path_b="B",
                 scope="full_line_eot", has_eot_a=True, has_eot_b=True, error=None,
                 last_event_own_end_a=True, last_event_own_end_b=True,
                 in_finalists_b=True, stratum="ev_best") for s in seeds]
    zeros = torch.zeros(len(seeds))
    return dict(metadata=rows, h_a=zeros[:, None].half(), h_b=zeros[:, None].half(),
                v0_a=zeros, v0_b=zeros, z_a=(1 - d) / 2, z_b=(1 + d) / 2, d=d)


def test_seed_isolation_and_unequal_replicates(tmp_path):
    seeds = list(range(120))
    for i in range(2):
        shard = _shard(seeds, torch.ones(len(seeds)))
        for row in shard["metadata"]:
            row["seat"] = i + 1
        torch.save(shard, tmp_path / f"seat{i}.pt")
    torch.save(_shard([0, 0, 0], -torch.ones(3)), tmp_path / "repeats.pt")
    splits, _ = sf.load_roots(tmp_path)
    assert len(splits) == 3
    for name, data in splits.items():
        for row in data["metadata"]:
            bucket = zlib.crc32(str(row["seed"]).encode()) % 100
            assert name == ("train" if bucket < 70 else "val" if bucket < 85 else "test")
    group = splits[sf.seed_split(0)]
    assert group["replicates"][:2].tolist() == [4, 1]
    assert group["d"][:2].tolist() == [-.5, 1.]
    assert group["d"][:2].mean().item() == .25


def test_utility_accounts_for_ties_and_seed_clusters():
    # Per-root utility [0, 0, 1, 1, -1]; seed totals [0, 2, -1].
    p = torch.tensor([[.5, .5], [.6, .3], [.4, .6], [.3, .7], [.2, .8]])
    u = sf.paired_utility(p, torch.tensor([1., 1., 1., 1., -1.]), [5, 5, 7, 7, 8])
    assert u["mean"] == pytest.approx(.2)
    se = (1.5 * (.4**2 + 1.6**2 + 1.2**2))**.5 / 5
    assert u["se"] == pytest.approx(se)
    assert u["ci90"] == pytest.approx([.2 - 1.644853627 * se, .2 + 1.644853627 * se])
    assert sf.clustered([1., 1.], [5, 5])["ci90"] is None


@pytest.mark.parametrize("side", ["a", "b"])
def test_exclusion_requires_strict_own_end(side):
    row = _shard([5], torch.ones(1))["metadata"][0]
    key = "last_event_own_end_" + side
    del row[key]
    assert sf.exclusion(row) == "non_eot"
    for row[key] in (False, 1, "true"):
        assert sf.exclusion(row) == "non_eot"


def test_clustered_utility_metrics():
    seeds = [5, 5, 7]
    d = torch.tensor([1., -1., .5])
    v0 = torch.tensor([[0., 1.], [0., 1.], [1., 0.]])
    data = dict(metadata=_shard(seeds, d)["metadata"], d=d, v0=v0, h=-2 * v0,
                z=torch.stack(((1 - d) / 2, (1 + d) / 2), dim=1))
    report = sf.test_metrics(torch.nn.Identity(), data)
    assert report["old_utility"] == sf.clustered([1., -1., 0.], seeds)
    assert report["utility_gain_vs_old"] == sf.clustered([-1., 1., .5], seeds)
    assert report["oracle_in_pair_gain"] == sf.clustered([1., 0., .5], seeds)


def test_exclusions_before_aggregation(tmp_path):
    shard = _shard([5] * 5, torch.ones(5))
    ok, terminal, diverged, error, first = shard["metadata"]
    terminal.update(has_eot_a=False, terminal_during_force_a=True)
    diverged.update(has_eot_b=False, diverged_during_force_b=True)
    error.update(error="timeout")
    first.update(scope="first_action_only")
    shard["v0_b"][1:] = float("nan")
    torch.save(shard, tmp_path / "invalid.pt")
    groups, excluded = sf.load_roots(tmp_path)
    assert excluded == dict(terminal=1, diverged=1, error=1, non_eot=1)
    assert groups[sf.seed_split(5)]["metadata"] == [ok]
    assert groups[sf.seed_split(5)]["replicates"].tolist() == [1]


@pytest.mark.parametrize("signal", [True, False])
def test_fit_holdout(tmp_path, signal):
    gen = torch.Generator().manual_seed(982)
    n = 7500
    x = torch.randint(2, (n,), generator=gen).float() * 2 - 1
    d = x if signal else torch.randint(2, (n,), generator=gen).float() * 2 - 1
    shard = _shard(range(n), d)
    # A constant training feature shifts only on held-out seeds.
    shift = torch.tensor([float(sf.seed_split(i) != "train") for i in range(n)])
    shard["h_a"] = torch.stack((-x, shift), 1).half()
    shard["h_b"] = torch.stack((x, shift), 1).half()
    torch.save(shard, tmp_path / "shard.pt")
    sf.main(["fit", "--data-dir", str(tmp_path)])
    report = json.loads((tmp_path / "fit_report.json").read_text())
    model = torch.load(tmp_path / "residual.pt", map_location="cpu", weights_only=True)
    assert model["mean"].tolist() == [0., 0.]
    assert model["std"].tolist() == pytest.approx([1., 1e-5])
    assert report["intercept"]["utility"]["mean"] == 0.
    linear = report["linear"]
    if signal:
        assert linear["utility"]["mean"] > .4
        assert linear["paired_mse"]["improvement"]["mean"] > 0
        assert linear["passed"]
    else:
        assert abs(linear["utility"]["mean"]) < .05
        assert not linear["passed"]
