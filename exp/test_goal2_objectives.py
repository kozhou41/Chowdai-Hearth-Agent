"""Goal 2 offline training and paired evaluation regressions."""
import ast
import json
import math
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import pytest
import torch
from torch.nn import functional as F

import train_autostone as trainer
import eval_autostone as evaluator
import eval_paired_crossed as duel
from autostone_objectives import action_q_loss, crn_loss, fair_metrics
from test_autostone_nn_dedup import mock_evaluator
from test_autostone_profile import WORKER
from test_autostone_shards import generate


requires_worker = pytest.mark.skipif(not (WORKER.is_file() and trainer.DEFAULT_DOTNET.is_file()),
                                     reason="Requires the Release build of Experiment.dll and .NET")


@requires_worker
@pytest.mark.parametrize("fair", [False, True], ids=["rollout", "fair-label"])
def test_nested_binary_prefix_and_jsonl_parity(tmp_path, mock_evaluator, monkeypatch, fair):
    _, url, _ = mock_evaluator
    mode = "fair-label" if fair else "rollout"
    args = (("fixture=1", "n_worlds=2", "max_candidates=2", "sample_turn=random") if fair else
            (f"model={url}/0", "deterministic_search=1", "nn_dedup=1", "slim_wire=1",
             "rollout_k=8", "gumbel_m=3", "lethal_k=0", "mull_draws=1", "reply_mode=none"))
    args += ("workers=2", "async_batch=1", "async_games=8")
    first, second = [tmp_path / f"rollout-{i}.bin" for i in (1, 2)]
    start = 6880000 if fair else 6942101
    for path in (first, first.with_suffix(".jsonl")):
        generate(path, mode, *args, f"first={start}", "seeds=1")
    generate(second, mode, *args, f"first={start + 1}", "seeds=8" if fair else "seeds=7")
    expected = trainer.load_indexed_games(trainer.index_shard_records(first.with_suffix(".jsonl"), fair=fair))

    def reject_json(*args, **kwargs):
        pytest.fail("Reading HPSH must never parse JSONL")

    monkeypatch.setattr(trainer.json, "loads", reject_json)
    prefixes = [trainer.index_shard_records([second, first], fair=fair, nested_limit=n) for n in (1, 4, 16)]
    assert prefixes[0] == prefixes[1][:1] and prefixes[1] == prefixes[2][:4]
    assert prefixes[2] == trainer.index_shard_records(tmp_path, fair=fair, nested_limit=16)
    records = trainer.load_indexed_games(prefixes[2])
    keys = [(row["Seed"], row["Seat"]) for row in records]
    assert len(set(keys)) == len(keys) == 16
    assert set(keys[:1]) < set(keys[:4]) < set(keys)
    for n in (-1, 0, 100):
        with pytest.raises(ValueError, match="nested-limit"):
            trainer.index_shard_records(first, fair=fair, nested_limit=n)

    config = trainer.AutoConfig(mask_eot_dead_features=True, eot_mask_version=3)
    if fair:
        for a, b in zip(records, expected):
            assert [c["Outcomes"] for c in a["Candidates"]] == [c["Outcomes"] for c in b["Candidates"]]
            assert all(c["EndpointState"]["Tokens"] for c in a["Candidates"])
    else:
        train, val = trainer.index_offline_games([(tmp_path, None)], nested_limit=4)
        assert train == prefixes[1] and not val
        packed = trainer.pack_action_q(records[:len(expected)], {}, "cpu", config)
        reference = trainer.pack_action_q(expected, {}, "cpu", config)
        assert packed[1] and packed[4] and packed[2].dtype == torch.float64
        torch.testing.assert_close(packed, reference, rtol=0, atol=0)


@pytest.mark.parametrize("bad_seed", [-1, 7_000_000])
def test_offline_indexes_reject_locked_seed_beyond_prefix(tmp_path, bad_seed):
    path = tmp_path / "rollout-test.jsonl"
    path.write_text("".join(json.dumps(dict(Seed=s, Winner=1, EotSamples=[{}])) + "\n"
                            for s in (1, bad_seed)), encoding="utf-8")
    for index in (lambda: trainer.index_shard_records(path, nested_limit=1),
                  lambda: trainer.index_offline_games([(tmp_path, None)], nested_limit=1),
                  lambda: trainer.index_value_games([path], 10, nested_limit=1)):
        with pytest.raises(ValueError, match="7000000"):
            index()
    path.write_text(json.dumps({"seed": bad_seed, "root_state": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="7000000"):
        trainer.index_shard_records(path, fair=True)


def tiny_data(directory):
    """32 independent binary rankings. One-hot features identify states, not winners."""
    torch.manual_seed(123)
    config = trainer.AutoConfig(emb_dim=16, sem_dim=8, d_model=32, n_heads=4, ffn_dim=48,
                                history_layers=1, state_layers=1, policy_hidden=64, value_hidden=64,
                                use_omniscient_critic=False, use_delta_head=True, delta_arch=2,
                                history_mode="none")
    init = directory / "init.pt"
    trainer.save_checkpoint(init, trainer.AutoStoneNet(1, config), {})
    roots, games = [], []
    choices = np.random.default_rng(121).permutation([0, 1] * 16)
    for i, chosen in enumerate(choices.tolist()):
        def state(index):
            token = dict(CardId="", Zone=1, Slot=1, Attrs=[float(index % 2), float(i / 32)])
            return dict(OwnDeck=[], OppPlayed=[], Tokens=[token], Dense128=[0.] * index + [8.], Turn=3)

        root = state(64 + i)
        candidates = [dict(EndpointState=state(i * 2 + j), DeltaEvents=[], Outcomes=[int(j == chosen)] * 4)
                      for j in range(2)]
        roots.append(dict(Seed=i + 1, Seat=1, RootState=root, RootEvents=[], Candidates=candidates))
        actions = [dict(ActionType=a, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                        **dict.fromkeys(trainer.ACTION_FLAGS, False)) for a in (1, 5, 2)]
        step = dict(Seat=1, State=root, Actions=actions, SearchVisits=[2, 2, 0],
                    SearchQ=[1. - chosen, float(chosen), 100.])
        games.append(dict(Seed=i + 1, Seat=1, Winner=1 + chosen, Steps=[step],
                          EotSamples=[dict(Seat=1, State=root)]))
    fair, rollout = directory / "fair.jsonl", directory / "rollout.jsonl"
    for path, records in ((fair, roots), (rollout, games)):
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return init, fair, rollout


def run_training(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [trainer.__file__, *map(str, argv)])
    return trainer.main()


def assert_prefetch_parity(tmp_path, monkeypatch, mode, init, data, *options):
    def train(workers):
        out = tmp_path / f"workers-{workers}"
        run_training(monkeypatch, mode, "--init", init, "--data", data, "--out", out, "--device", "cpu",
                     "--prefetch-workers", workers, "--max-steps", 5, "--train-dropout", .1, *options)
        log = [json.loads(line) for line in next(out.glob("*-log.jsonl")).read_text().splitlines()]
        assert [r["step"] for r in log] == [1, 2, 3, 4, 5] and log[-1]["epoch"] > 1
        if mode == "action-q-ft":
            assert all("policy_loss" in r and "vf_loss" in r for r in log)
        settings = torch.load(out / "last.pt", weights_only=True)["settings"]
        assert "prefetch_workers" not in settings
        weights = torch.load(out / "final.pt", weights_only=True)["state_dict"]
        return log, settings, weights

    expected, settings, weights = train(0)
    actual, prefetched_settings, prefetched_weights = train(2)
    assert actual == expected
    assert prefetched_settings == settings
    torch.testing.assert_close(prefetched_weights, weights, rtol=0, atol=0)
    return settings


@pytest.mark.parametrize("mode", ["action-q-ft", "delta-crn-ft"])
def test_prefetch_matches_synchronous_training(tmp_path, monkeypatch, mode):
    init, fair, rollout = tiny_data(tmp_path)
    crn = mode == "delta-crn-ft"
    if not crn:
        # A skipped batch consumes a position in the shuffle without advancing the optimizer.
        lines = rollout.read_text().splitlines()
        lines[0] = json.dumps(dict(Seed=1, Seat=1, Winner=1, Steps=[], EotSamples=[]))
        rollout.write_text("\n".join(lines) + "\n")
    batch = ("--batch-roots", 2) if crn else ("--batch-games", 1)
    settings = assert_prefetch_parity(tmp_path, monkeypatch, mode, init, fair if crn else rollout,
                                      "--nested-limit", 5, *batch)
    if not crn:
        assert settings["midgame_turn"] == "3"
        assert settings["midgame_vf_weight"] == settings["midgame_policy_weight"] == "1.0"


@requires_worker
def test_prefetch_weighted_hpsh_rollout(tmp_path, monkeypatch, mock_evaluator):
    init, _, _ = tiny_data(tmp_path)
    _, url, _ = mock_evaluator
    path = tmp_path / "rollout.bin"
    generate(path, "rollout", f"model={url}/0", "first=6942101", "seeds=1", "workers=1",
             "deterministic_search=1", "nn_dedup=1", "slim_wire=1", "rollout_k=8", "gumbel_m=3",
             "lethal_k=0", "mull_draws=1", "reply_mode=none")
    settings = assert_prefetch_parity(tmp_path, monkeypatch, "action-q-ft", init, path, "--batch-games", 1,
                                      "--midgame-turn", 3, "--midgame-vf-weight", 2., "--midgame-policy-weight", 1.5)
    assert settings["midgame_vf_weight"] == "2.0" and settings["midgame_policy_weight"] == "1.5"


def test_rank_order_and_invalid_prefix(tmp_path):
    paths = []
    for name, ranks in (("a", [3, 1]), ("b", [2, 0])):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(dict(NestedRank=i, Seed=i + 1, Winner=1, EotSamples=[{}])) + "\n"
                                for i in ranks))
        paths.append(path)
    assert [e.seed for e in trainer.index_shard_records(paths, nested_limit=3)] == [1, 2, 3]
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps(dict(NestedRank=0, Seed=10, Winner=1, EotSamples=[{}])))
    train, held = trainer.index_value_games(paths, 10, val_paths=[val], nested_limit=2)
    assert [e.seed for e in train] == [1, 2] and [e.seed for e in held] == [10]
    paths[1].write_text(paths[1].read_text().replace('"Seed": 1, "Winner": 1', '"Seed": 1, "Winner": -1'))
    with pytest.raises(ValueError, match="prefix"):
        trainer.index_shard_records(paths, nested_limit=1)


@pytest.mark.parametrize("mode", ["bc", "value-ft", "delta-ft", "exit"])
def test_existing_offline_step_controls(tmp_path, monkeypatch, mode):
    from test_train_autostone import DeltaFineTuningTest
    init, fair, data = tiny_data(tmp_path)
    games = []
    for seed in (1, 2, 3, 20, 40):
        game = DeltaFineTuningTest.game(seed, trajectory=True)
        game["Winner"] = 2 if seed == 40 else 1
        game["Steps"][0].update(SearchQ=[.7, .3], SearchVisits=[4, 2], RootValueLogit=0.)
        game["Turn0Samples"] = game["EotSamples"]
        games.append(game)
    data.write_text("".join(json.dumps(g) + "\n" for g in games))
    options = ["--init", init]
    if mode == "bc":
        emb, config = tmp_path / "emb.json", tmp_path / "config.json"
        emb.write_text(json.dumps(dict(embeddings={"CARD": [0.] * 8})))
        config.write_text(json.dumps(torch.load(init, weights_only=True)["config"]))
        options = ["--embeddings", emb, "--config", config, "--expert-dirs", data, "--epochs", 1]
    elif mode == "exit":
        options.extend(["--offline-dirs", data, "--update-epochs", 1])
    elif mode == "value-ft":
        options.extend(["--data-dirs", data, "--epochs", 1])
    else:
        options.extend(["--data", data, "--epochs", 1, "--batch-groups", 1])
    out = tmp_path / mode
    run_training(monkeypatch, mode, *options, "--out", out, "--device", "cpu", "--batch-games", 1,
                 "--max-steps", 3, "--nested-limit", 2, "--train-dropout", 0, "--eval-every", 2,
                 "--val-fair", fair)
    log = list(map(json.loads, (out / "fair-log.jsonl").read_text().splitlines()))
    assert [r["step"] for r in log] == [2, 3] and all(r["roots"] == 32 for r in log)
    state = torch.load(out / "final.pt", weights_only=True)
    assert state["step"] == 3 and state["epoch"] == 2
    assert state["config"]["dropout"] == state["config"]["value_dropout"] == 0


@pytest.mark.parametrize("mode", ["delta-crn-ft", "action-q-ft"])
def test_d4_memorize_32_roots_and_decisions(tmp_path, monkeypatch, mode):
    init, fair, rollout = tiny_data(tmp_path)
    crn = mode == "delta-crn-ft"
    options = (["--batch-roots", 32, "--val", fair] if crn else
               ["--batch-games", 32, "--q-temp", .05, "--kl-weight", 0, "--rank-weight", .5])
    out = tmp_path / mode
    grads = {}
    save = trainer.save_checkpoint

    def inspect(path, model, *args, **kwargs):
        if crn and path.name == "last.pt":
            for name, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
                    grads[name] = max(grads.get(name, 0), float(p.grad.abs().max()))
        save(path, model, *args, **kwargs)

    monkeypatch.setattr(trainer, "save_checkpoint", inspect)
    run_training(monkeypatch, mode, "--init", init, "--data", fair if crn else rollout,
                 "--out", out, "--device", "cpu", "--lr", .012, "--wd", 0, "--train-dropout", 0,
                 "--max-steps", 100, "--eval-every", 25, "--nested-limit", 32, *options)
    log = [json.loads(line) for line in next(out.glob("*-log.jsonl")).read_text().splitlines()]
    assert len(log) == log[-1]["step"] == 100
    assert log[50]["lr"] == pytest.approx(.006)
    assert all(math.isfinite(x) for row in log for x in row.values() if isinstance(x, float))
    assert log[-1]["loss"] < .025 and log[-1]["loss"] < .05 * log[0]["loss"]
    assert log[-1]["pair_acc"] >= .95 and log[-1]["pairs"] == 32
    assert (out / "best.pt").is_file()
    final, _ = trainer.load_checkpoint(out / "final.pt", "cpu")
    assert all(torch.isfinite(p).all() for p in final.parameters())
    if crn:
        assert log[-1]["val_pair_acc"] >= .95
        assert grads["delta_adv_head.2.weight"] > 0
        assert grads["delta_xattn.fwd_attn.kv.weight"] > 0
        assert all(n.startswith(("delta_adv_head.", "delta_xattn.")) for n in grads)
    else:
        assert log[-1]["decisions"] == log[-1]["eot"] == 32
        assert log[-1]["vf_loss"] < .01


def test_paired_weights_and_fair_world_split():
    mat = np.array([[1., 0., .5], [1., 1., .5], [0., 1., 1.], [0., 1., 1.]])
    scores = torch.tensor([.7, .6, .2], requires_grad=True)
    loss, metrics = crn_loss(scores, [mat])
    se = np.sqrt(np.var(mat[:, 1:] - mat[:, :1], axis=0) / 4 + 1e-4)
    weights = np.clip(.25 / se, .25, 3)
    assert metrics["pairs"] == 2
    assert metrics["diff_loss"] == pytest.approx(np.average(np.logaddexp(0, [.1, .5]), weights=weights))
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    result = fair_metrics([np.array([0., .5, .1])], [mat])
    assert result["val_assess_wr"] == 1 and result["val_delta_vs_inc_pp"] == 100
    assert result["val_oracle_pp"] == 0 and result["val_pair_acc"] == 1
    tied, terms = crn_loss(scores, [np.ones((1, 3))])
    assert torch.isfinite(tied) and terms["diff_loss"] == terms["pairs"] == 0


def test_unfreeze_and_anchor_value(tmp_path, monkeypatch):
    init, data, _ = tiny_data(tmp_path)
    out = tmp_path / "unfrozen"
    run_training(monkeypatch, "delta-crn-ft", "--init", init, "--data", data, "--device", "cpu",
                 "--nested-limit", 4, "--max-steps", 2, "--unfreeze-trunk", "--train-value",
                 "--train-dropout", 0, "--value-anchor-weight", .5, "--grad-checkpoint", "--out", out)
    before = torch.load(init, weights_only=True)["state_dict"]
    after = torch.load(out / "final.pt", weights_only=True)["state_dict"]
    for key in ("cls_proj.weight", "value_head.5.weight"):
        assert not torch.equal(after[key], before[key])
    assert torch.equal(after["pol_head2.weight"], before["pol_head2.weight"])
    first, second = map(json.loads, (out / "delta-crn-log.jsonl").read_text().splitlines())
    assert first["value_anchor_mse"] == 0 and second["value_anchor_mse"] > 0


def test_action_q_float64_and_excluded_logits():
    logits = torch.tensor([[.1, .2, -torch.inf]], requires_grad=True)
    q = torch.tensor([[1., 1. + 1e-9, float("nan")]], dtype=torch.float64)
    policy, rank, pairs, acc = action_q_loss(logits, q, torch.tensor([[True, True, False]]), 1e-10)
    assert policy.item() > .6 and pairs == acc == 1
    (policy + rank).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 2] == 0


@pytest.mark.parametrize("vf_weight,policy_weight", [(1., 1.), (2., 1.), (1., 1.5), (2., 1.5)])
def test_action_q_midgame_reductions(tmp_path, vf_weight, policy_weight):
    _, _, rollout = tiny_data(tmp_path)
    games = trainer.load_indexed_games(trainer.index_shard_records(rollout, nested_limit=2))
    games[0]["Steps"][0].update(Turn=2, SearchQ=[.9, .1, 100.])
    games[1]["Steps"][0].update(Turn=3, SearchQ=[.1, .2, .7], SearchVisits=[1, 1, 1])
    games[0]["Steps"].insert(0, dict(Seat=1, Turn=9, Actions=[]))  # Unsupervised.
    games[0]["EotSamples"][0].update(Turn=3, Outcome=1.)
    games[1]["EotSamples"][0].update(Outcome=0.)  # Missing Turn is early, even if State.Turn is 3.
    config = trainer.AutoConfig(history_mode="none")
    packed = trainer.pack_action_q(games, {}, "cpu", config)
    assert len(packed) == 6
    with_turns = trainer.pack_action_q(games, {}, "cpu", config, return_turns=True)
    torch.testing.assert_close(with_turns[:6], packed, rtol=0, atol=0)
    assert with_turns[6:] == ([2, 3], [3, 0])
    batch, rows, q, mask, eot, targets = packed
    assert rows == [0, 2] and eot == [1, 3]
    scores = torch.tensor([[.2, .7, .4], [0.] * 3, [.1, -.2, .9], [0.] * 3], requires_grad=True)
    values = torch.tensor([0., -.3, 0., .8], requires_grad=True)
    reference = torch.zeros_like(scores)

    def model(batch):
        return dict(policy_logits=scores, value_logit=values)

    model.config = config
    args = SimpleNamespace(device="cpu", bf16=False, grad_checkpoint=False, q_temp=.5,
                           rank_weight=.25, kl_weight=.2, vf_weight=1., midgame_turn=3,
                           midgame_policy_weight=policy_weight, midgame_vf_weight=vf_weight)
    loss, terms = trainer.action_q_objective(model, lambda b: dict(policy_logits=reference), games, {}, args)
    logits = scores[rows]
    q = q.masked_fill(~mask, -torch.inf)
    target = ((q - q.amax(-1, keepdim=True)) / args.q_temp).softmax(-1)
    logp = logits.double().masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
    # The early decision has one strict comparison and the later decision has three.
    pair_rows = [0, 1, 1, 1]
    gaps = logits[pair_rows, [0, 1, 2, 2]] - logits[pair_rows, [1, 0, 0, 1]]
    kl_rows = trainer.reference_policy_kl(reference[rows], logits, batch["act_mask"][rows])
    if policy_weight == 1.:
        policy = F.kl_div(logp, target, reduction="batchmean").float()
        rank = F.softplus(-gaps).mean()
        kl = kl_rows.mean()
        legacy = action_q_loss(logits, q, mask, args.q_temp)
        torch.testing.assert_close(legacy[:2], (policy, rank), rtol=0, atol=0)
    else:
        w = torch.tensor([1., 1.5]) / 1.25
        assert w.mean() == 1.
        policy = (F.kl_div(logp, target, reduction="none").sum(-1) * w.double()).mean().float()
        rank = (F.softplus(-gaps) * w[pair_rows]).sum() / w[pair_rows].sum()
        kl = (kl_rows * w).mean()
    if vf_weight == 1.:
        vf = F.binary_cross_entropy_with_logits(values[eot], targets)
    else:
        w = torch.tensor([2., 1.]) / 1.5
        assert w.mean() == 1.
        vf = (F.binary_cross_entropy_with_logits(values[eot], targets, reduction="none") * w).mean()
    assert terms["pairs"] == 4
    assert [terms[k] for k in ("policy_loss", "rank_loss", "kl", "vf_loss")] == [
        x.item() for x in (policy, rank, kl, vf)]
    expected = policy + args.rank_weight * rank + args.kl_weight * kl + args.vf_weight * vf
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    gradients = torch.autograd.grad(loss, (scores, values))
    assert all(torch.isfinite(g).all() for g in gradients)
    torch.testing.assert_close(gradients, torch.autograd.grad(expected, (scores, values)), rtol=0, atol=0)


def test_action_q_no_history_checks_cursor_without_encoding(tmp_path):
    _, _, rollout = tiny_data(tmp_path)
    game = json.loads(rollout.read_text().splitlines()[0])
    game.update(EventsSeat1=[None], EventsSeat2=[])
    game["Steps"][0]["EventCursor"] = 1
    game["EotSamples"][0]["Seat"] = 2
    config = trainer.AutoConfig(history_mode="none")
    batch = trainer.pack_action_q([game], {}, "cpu", config)[0]
    assert not trainer.EVENT_FIELDS.keys() & batch.keys()
    for cursor in (1, -1, 0., False):
        game["EotSamples"][0]["EventCursor"] = cursor
        with pytest.raises(ValueError, match="Invalid EventCursor"):
            trainer.pack_action_q([game], {}, "cpu", config)


def test_midgame_extreme_finite_weights():
    for factor in (1e-60, 1e38, 1e308):
        weights = trainer._midgame_weights([3, 4, 5, 6], 3, factor, "cpu")
        assert torch.equal(weights / weights.mean(), torch.ones_like(weights))


@torch.inference_mode()
def test_fair_scores_match_server_value_and_delta_paths(tmp_path):
    from autostone_gpu_server import InferenceWorker

    init, fair, _ = tiny_data(tmp_path)
    model, vocab = trainer.load_checkpoint(init, "cpu", history_mode="full", eot_mask_version=3)
    model.eval()
    model.delta_xattn.head[-1].weight.normal_(0, .02)
    config = model.config
    record = json.loads(fair.read_text().splitlines()[0])
    event = dict(EventType=1, IsOwn=True, Turn=3, TurnStep=1, TargetSide=0, Delta6=[0.] * 6)
    record["RootEvents"] = [event]
    for i, candidate in enumerate(record["Candidates"]):
        candidate["EndpointState"]["Dense128"] = [1.] * 128
        candidate["DeltaEvents"] = [dict(event, EventType=6 if i == 0 else 1)]

    def wire_row(state, events):
        encoded = trainer.encode_state(dict(State=state), vocab, actions=False, config=config)
        encoded.update(trainer.encode_events(events, vocab))
        for key, (dtype, shape) in (trainer.state_fields(config, False) | trainer.EVENT_FIELDS).items():
            encoded[key] = np.asarray(encoded.get(key, []), dtype=dtype).reshape(-1, *shape)
        return encoded

    root = wire_row(record["RootState"], record["RootEvents"])
    endpoints = [wire_row(c["EndpointState"], record["RootEvents"] + c["DeltaEvents"])
                 for c in record["Candidates"]]
    server = SimpleNamespace(fast_sampling=False, device=torch.device("cpu"), bf16=False)

    def predict(opcode, rows):
        return InferenceWorker.predict(server, model, len(vocab), config, opcode, rows)

    [(adv, value)] = predict(4, [[root, *endpoints]])
    for mode, expected in (("delta", adv + .7 * value), ("neural", predict(2, endpoints))):
        batch, _, indices, _ = trainer.fair_batch([record], vocab, "cpu", config, neural=mode == "neural")
        scores, _ = trainer.fair_scores(model, batch, indices, 1, mode, .7)
        np.testing.assert_allclose(scores.numpy(), expected, atol=1e-6)


def test_resume_restores_optimizer_rng_and_batch_order(tmp_path, monkeypatch):
    init, _, data = tiny_data(tmp_path)
    args = ("action-q-ft", "--init", init, "--data", data, "--device", "cpu", "--batch-games", 5,
            "--max-steps", 8, "--eval-every", 3, "--grad-checkpoint")
    out = tmp_path / "interrupted"
    run_training(monkeypatch, *args, "--out", tmp_path / "baseline")
    save = trainer.save_checkpoint

    def interrupt(path, *a, **kwargs):
        save(path, *a, **kwargs)
        if path.name == "last.pt":
            raise InterruptedError

    monkeypatch.setattr(trainer, "save_checkpoint", interrupt)
    children = set(multiprocessing.active_children())
    with pytest.raises(InterruptedError):
        run_training(monkeypatch, *args, "--out", out, "--prefetch-workers", 2)
    assert set(multiprocessing.active_children()) <= children
    monkeypatch.setattr(trainer, "save_checkpoint", save)
    with pytest.raises(ValueError, match="same training configuration"):
        run_training(monkeypatch, *args, "--out", out, "--resume", out / "last.pt", "--midgame-policy-weight", 1.5)
    run_training(monkeypatch, *args, "--out", out, "--resume", out / "last.pt")
    reference = torch.load(tmp_path / "baseline/final.pt", weights_only=True)
    resumed = torch.load(out / "final.pt", weights_only=True)
    assert reference["config"] == resumed["config"] and reference["step"] == resumed["step"] == 8
    torch.testing.assert_close(reference["state_dict"], resumed["state_dict"], rtol=0, atol=0)
    assert (tmp_path / "baseline/action-q-log.jsonl").read_bytes() == (out / "action-q-log.jsonl").read_bytes()


def test_goal2_prefetch_and_midgame_arguments(monkeypatch, tmp_path):
    common = ["--out", tmp_path, "--init", "unused.pt", "--data", "unused.bin"]
    for mode in ("action-q-ft", "delta-crn-ft"):
        with pytest.raises(SystemExit):
            run_training(monkeypatch, mode, *common, "--prefetch-workers", -1)
    for flag in ("--midgame-turn", "--midgame-vf-weight", "--midgame-policy-weight"):
        with pytest.raises(SystemExit):
            run_training(monkeypatch, "delta-crn-ft", *common, flag, 1)
        for invalid in (0, -1, "nan", "inf"):
            with pytest.raises(SystemExit):
                run_training(monkeypatch, "action-q-ft", *common, flag, invalid)


def test_goal2_cuda_determinism_is_scoped_to_explicit_prefetch(monkeypatch, tmp_path):
    args = ("action-q-ft", "--out", tmp_path, "--init", "unused.pt", "--data", "unused.bin", "--device", "cuda")
    previous = torch.get_deterministic_debug_mode()

    def inspect(options):
        if options.prefetch_workers:
            assert torch.are_deterministic_algorithms_enabled()
            raise InterruptedError
        return options.prefetch_workers, torch.are_deterministic_algorithms_enabled()

    monkeypatch.setattr(trainer, "train_goal2", inspect)
    try:
        torch.use_deterministic_algorithms(False)
        assert run_training(monkeypatch, *args) == (0, False)
        assert run_training(monkeypatch, *args, "--prefetch-workers", 0) == (0, True)
        assert not torch.are_deterministic_algorithms_enabled()
        with pytest.raises(InterruptedError):
            run_training(monkeypatch, *args, "--prefetch-workers", 2)
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_seed_firewall_and_notebook(monkeypatch, tmp_path):
    common = ["--out", tmp_path, "--init", "unused.pt", "--data", "unused.bin"]
    for mode in ("action-q-ft", "delta-crn-ft"):
        for option in (["--seed", 7000000], ["--allow-locked-test-seeds"], ["--nested-limit", 0],
                       ["--max-steps", 0]):
            with pytest.raises(SystemExit):
                run_training(monkeypatch, mode, *common, *option)
    with pytest.raises(ValueError, match="forbidden"):
        run_training(monkeypatch, "exit", "--init", "unused.pt", "--out", tmp_path,
                     "--first", 7000000, "--allow-locked-test-seeds")
    for first, count in ((-1, 1), (6999999, 2), (7000000, 1)):
        with pytest.raises(SystemExit):
            duel.main(["--first", str(first), "--seeds", str(count), "--ckpt0", "a", "--ckpt1", "b",
                       "--out", str(tmp_path / "duel.json")])
    notebook = json.loads(Path(__file__).with_name("colab_offline_train.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["cells"]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))


def test_seed_pair_bootstrap_and_exact_mcnemar():
    rows = {(seed, seat): dict(Seat=seat, Winner=1) for seed in range(7) for seat in (1, 2)}
    assert duel.paired_metrics(rows)["seed_cluster_bootstrap_ci95"] == [.5, .5]
    for (seed, seat), row in rows.items():
        row["Winner"] = seat if seed < 6 else 3 - seat
    result = duel.paired_metrics(rows)
    assert result["mcnemar_p"] == .125
    assert (result["sweeps0"], result["sweeps1"], result["wins0"]) == (6, 1, 12)


def crossed_rows(*outcomes):
    # Physical winners in (seat 1, seat 2) order, first unswapped then swapped.
    slots = ((1, 0), (2, 0), (1, 1), (2, 1))
    return {(seed, seat, d): dict(Seed=seed, Seat=seat, DeckSwap=d, Winner=winner)
            for seed, winners in enumerate(outcomes)
            for (seat, d), winner in zip(slots, winners, strict=True) if winner is not None}


def test_read_crossed_results(tmp_path):
    path = tmp_path / "games.jsonl"

    def read(*games):
        path.write_text("".join(json.dumps(row) + "\n" for row in games), encoding="utf-8")
        return evaluator.read_results(path)

    rows = crossed_rows((1, 2, 2, 1))
    assert read(*rows.values()) == rows
    first = rows[0, 1, 0]
    legacy = dict(Seed=0, Seat=2, Winner=1)
    null = dict(first, DeckSwap=None)
    assert read(legacy, null) == {(0, 1): null, (0, 2): legacy}
    for mixed in ((legacy, first), (first, legacy), (first, null), (null, first)):
        with pytest.raises(ValueError, match="DeckSwap"):
            read(*mixed)
    for d in (-1, 2, "1", 0.0, True):
        with pytest.raises(ValueError, match="DeckSwap"):
            read(dict(first, DeckSwap=d))
    with pytest.raises(ValueError, match="Duplicate"):
        read(first, first)


def test_crossed_seed_bootstrap_and_exact_tests():
    # 1, 1, 1, 2, 4 seeds with 0, 1, 2, 3, 4 checkpoint-0 wins respectively.
    outcomes = [(2, 1, 2, 1), (1, 1, 2, 1), (1, 2, 2, 1)] + [(1, 2, 1, 1)] * 2 + [(1, 2, 1, 2)] * 4
    rows = crossed_rows(*outcomes)
    stats = evaluator.summarize(rows)
    assert stats["paired_seeds"] == 9 and stats["mean_seed_wr"] == pytest.approx(25 / 36)
    rates = np.array([0, .25, .5, .75, .75, 1, 1, 1, 1])
    half = evaluator.Z95 * rates.std(ddof=1) / 3
    assert stats["seed_wr_ci95"] == pytest.approx([rates.mean() - half, rates.mean() + half])
    result = duel.paired_metrics(rows)
    assert result["swap_decks"] == 1 and result["wins0"] == 25
    assert [result[key]["wins"] for key in ("S1", "S2", "D0", "D1")] == [14, 11, 15, 10]
    samples = np.random.default_rng(1703).multinomial(9, np.array([1, 1, 1, 2, 4]) / 9, size=10_000)
    wr = (samples[:, 1] + 2 * samples[:, 2] + 3 * samples[:, 3] + 4 * samples[:, 4]) / 36
    assert result["seed_cluster_bootstrap_ci95"] == np.quantile(wr, [.025, .975]).tolist()
    assert (result["mirror_pairs"], result["sweeps0"], result["sweeps1"]) == (18, 10, 3)
    assert result["mcnemar_p"] == 2 * (1 + 13 + 78 + 286) / 2**13
    assert (result["seed_wins0"], result["seed_wins1"], result["seed_ties"]) == (6, 2, 1)
    assert result["seed_sign_p"] == 2 * (1 + 8 + 28) / 2**8


def test_crossed_deck_bias_and_partial_seeds():
    # Deck A wins every game, regardless of the checkpoint or seat.
    result = duel.paired_metrics(crossed_rows((1, 2, 2, 1)))
    assert (result["D0"]["winrate"], result["D1"]["winrate"]) == (1., 0.)
    assert result["winrate"] == .5 and result["seed_ties"] == 1
    assert result["sweeps0"] == result["sweeps1"] == 0
    assert result["mcnemar_p"] == result["seed_sign_p"] == 1.

    # A failed or missing game invalidates only its own mirror pair, but the whole seed cluster.
    partial = [(1, 2, -1, 2), (None, 1, 2, 0)]
    result = duel.paired_metrics(crossed_rows(*partial))
    assert (result["games"], result["valid"], result["errors"]) == (7, 6, 1)
    assert (result["mirror_pairs"], result["sweeps0"], result["sweeps1"]) == (2, 1, 1)
    assert result["paired_seeds"] == 0 and result["seed_cluster_bootstrap_ci95"] == [None, None]
    # A single win and three draws is a net win, with a win rate of 1/4.
    result = duel.paired_metrics(crossed_rows(*partial, (1, 0, 0, 0)))
    assert result["paired_seeds"] == result["seed_wins0"] == 1
    assert result["draws"] == result["mirror_pairs"] == 4
    assert result["seed_cluster_bootstrap_ci95"] == [.25, .25]


@requires_worker
@pytest.mark.parametrize("mode,option", [("autostone-duel", "primary_decks=防战"),
                                         ("autostone-duel", "primary_deck=防战"),
                                         ("autostone-hp-probe-mine", "seeds=1")])
def test_swap_decks_rejects_asymmetric_modes(tmp_path, mode, option):
    with pytest.raises(RuntimeError, match="swap_decks=1.*primary_deck.*primary_decks.*autostone-hp-probe-mine"):
        trainer.run_worker([trainer.DEFAULT_DOTNET, WORKER, mode, "swap_decks=1", option,
                            f"out={tmp_path / 'games.jsonl'}"])


@requires_worker
def test_worker_crossed_deals_match_legacy(tmp_path, mock_evaluator):
    server, url, _ = mock_evaluator
    server.worker.checkpoint_hashes = {0: "ab" * 32, 1: "ab" * 32}
    path = tmp_path / "games.jsonl"
    command = [trainer.DEFAULT_DOTNET, WORKER, "autostone-duel", f"model={url}/0", f"opp_model={url}/1",
               "first=6800000", "seeds=1", "workers=4", "async_batch=1", "rollout_k=4", "gumbel_m=2", "lethal_k=0",
               "lethal_ms=0", "mull_draws=1", "deterministic_search=1", f"out={path}"]
    assert trainer.run_worker([*command, "async_games=1"])["swap_decks"] == 0
    legacy = evaluator.read_results(path)
    assert len(legacy) == 2 and all("DeckSwap" not in row for row in legacy.values())
    calls = server.counts.copy()
    server.counts.clear()
    assert trainer.run_worker([*command, "swap_decks=1"])["swap_decks"] == 1
    # Each mirror sends the same inference requests, with no cross-game batching.
    assert server.counts == {op: 2 * count for op, count in calls.items()}
    crossed = evaluator.read_results(path)
    assert len(crossed) == 4
    for (seed, seat), original in legacy.items():
        same, mirror = crossed[seed, seat, 0], crossed[seed, 3 - seat, 1]
        assert (original["Primary"], original["Opponent"]) == (mirror["Opponent"], mirror["Primary"])
        for key in ("Primary", "Opponent", "Steps", "Winner", "Turns"):
            assert original[key] == same[key]
        for key in ("Winner", "Turns", "TurnsSeat1", "TurnsSeat2"):
            assert original[key] == mirror[key]


@requires_worker
def test_four_game_paired_crossed(tmp_path):
    checkpoint = trainer.EXP.parent / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    if not checkpoint.is_file() or not torch.cuda.is_available():
        pytest.skip("Needs the r12a checkpoint and a CUDA device")
    path = tmp_path / "crossed.json"
    assert duel.main(["--ckpt0", str(checkpoint), "--ckpt1", str(checkpoint), "--first", "6800000",
                      "--seeds", "2", "--workers", "4", "--rollout-k", "4", "--gumbel-m", "2",
                      "--lethal-k", "0", "--mull-draws", "1", "--eot-eval0", "delta",
                      "--eot-eval1", "neural", "--swap-decks", "0", "--out", str(path)]) == 0
    result = json.loads(path.read_text())
    assert result["games"] == result["valid"] == 4
    assert result["v5_hits"] == result["errors"] == 0
    assert result["S1"]["games"] == result["S2"]["games"] == result["paired_seeds"] == 2
    assert result["delta_calls"] > 0 and result["tensor_policy_calls"] > 0


@requires_worker
def test_eight_game_symmetric_4way_crossed(tmp_path):
    checkpoint = trainer.EXP.parent / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    if not checkpoint.is_file() or not torch.cuda.is_available():
        pytest.skip("Needs the r12a checkpoint and a CUDA device")
    path = tmp_path / "symmetric.json"
    assert duel.main(["--ckpt0", str(checkpoint), "--ckpt1", str(checkpoint), "--first", "6800000",
                      "--seeds", "2", "--workers", "4", "--rollout-k", "4", "--gumbel-m", "2",
                      "--lethal-k", "0", "--mull-draws", "1", "--eot-eval0", "neural",
                      "--eot-eval1", "neural", "--out", str(path)]) == 0
    result = json.loads(path.read_text())
    assert result["games"] == result["valid"] == 8
    assert result["v5_hits"] == result["errors"] == 0
    assert result["swap_decks"] == 1 and result["paired_seeds"] == 2
    assert result["mirror_pairs"] == 4 and result["winrate"] == .5
    assert result["sweeps0"] == result["sweeps1"] == 0
    assert result["seed_wins0"] == result["seed_wins1"] == 0
    assert result["mcnemar_p"] == result["seed_sign_p"] == 1.
    assert abs(result["D0"]["winrate"] + result["D1"]["winrate"] - 1.) < 1e-12
