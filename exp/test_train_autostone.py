import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import eval_autostone as evaluator
import eval_combo_bench as combo
import run_exit_campaign as campaign
import train_autostone as trainer


def write_games(path, games):
    path.write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")


class RuntimeOptionsTest(unittest.TestCase):
    def test_training_defaults_are_local_to_each_mode(self):
        for mode, options in (("bc", ["--expert-dirs", "."]),
                              ("value-ft", ["--init", "a.pt", "--data-dirs", "."]),
                              ("exit", ["--init", "a.pt"]), ("grpo", ["--init", "a.pt"]),
                              ("delta-ft", ["--init", "a.pt", "--data", "."])):
            with self.subTest(mode=mode):
                target = "train_online" if mode in ("exit", "grpo") else "train_" + mode.replace("-", "_")
                argv = ["train_autostone.py", mode, "--out", ".", *options]
                with patch.object(sys, "argv", argv), patch.object(trainer, target) as train:
                    trainer.main()
                args = train.call_args.args[0]
                self.assertEqual((args.seed, args.batch_games), (42, 8) if mode == "delta-ft" else (17, 2))

    def test_seed_firewall_precedes_worker_and_training(self):
        with tempfile.TemporaryDirectory() as out:
            train = ["exit", "--init", __file__, "--out", out]
            run = ["--init", __file__, "--out", out, "--dotnet", __file__, "--worker", __file__]
            for module, options in (
                (trainer, [*train, "--first", "6999997", "--iterations", "1", "--start-iter", "2", "--rollout-seeds", "2"]),
                (trainer, [*train, "--seed", "7000000"]),
                (evaluator, ["--ckpt", __file__, "--out", out, "--first", "-1"]),
                (campaign, [*run, "--first-eval-seed", "6999999"]),
                (campaign, [*run, "--first-rollout-seed", "6998000"]),
            ):
                with self.subTest(options=options), patch.object(sys, "argv", [module.__file__, *options]):
                    with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                        module.main()
                    self.assertIn("--allow-locked-test-seeds", stderr.getvalue())

    def test_seed_boundaries_and_worker_opt_in(self):
        evaluator.validate_dev_seed_range(6999999, 1)
        for start, count in ((-1, 1), (6999999, 2), (7000000, 1)):
            with self.assertRaisesRegex(ValueError, "7000000"):
                evaluator.validate_dev_seed_range(start, count)
        argv = ["train_autostone.py", "exit", "--out", ".", "--init", "a.pt", "--first", "7000000",
                "--allow-locked-test-seeds", "--deck-schedule", "balanced"]
        with patch.object(sys, "argv", argv), patch.object(trainer, "train_online") as train:
            trainer.main()
        command = trainer.worker_command(train.call_args.args[0], "autostone-rollout")
        self.assertIn("allow_locked_test_seeds=1", command)
        self.assertIn("deck_schedule=balanced", command)

    def test_campaign_uses_dev_seeds_and_forwards_opt_in(self):
        for extra, expected in (([], 6100000), (["--first-rollout-seed", "7000000", "--allow-locked-test-seeds",
                                                "--deck-schedule", "balanced"], 7000000)):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as out:
                argv = [campaign.__file__, "--init", __file__, "--out", out, "--dotnet", __file__, "--worker", __file__,
                        "--rounds", "1", *extra]
                with (patch.object(sys, "argv", argv), patch.object(campaign, "DEFAULT_CORPUS", Path(out) / "absent"),
                      patch.object(campaign, "train_round", return_value=(Path(out) / "a.pt", {})) as train,
                      patch.object(campaign, "write_report"), contextlib.redirect_stdout(io.StringIO())):
                    campaign.main()
                args, _, _, _, runtime = train.call_args.args
                self.assertEqual(args.first_rollout_seed, expected)
                self.assertEqual("--allow-locked-test-seeds" in runtime, bool(extra))
                self.assertEqual("--deck-schedule" in runtime, bool(extra))

    def test_offline_seed_firewall(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout-mini.jsonl"
            write_games(path, [dict(Seed=7000000, Winner=1, Seat=1, EotSamples=[{}])])
            for read in (lambda: list(trainer.read_games([path])), lambda: trainer.index_value_games([path], 10),
                         lambda: trainer.index_offline_games([(path.parent, None)]), lambda: evaluator.read_results(path)):
                with self.assertRaisesRegex(ValueError, "7000000"):
                    read()
            self.assertEqual(next(trainer.read_games([path], allow_locked_test_seeds=True))["Seed"], 7000000)

    def test_worker_defaults_and_combo_without_unistone(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(evaluator, "EXP", Path(directory)):
            release = Path(directory) / "bin/Release/net10.0/Experiment.dll"
            self.assertEqual(evaluator.default_worker("snap-v8-3"), release)
            snapshot = Path(directory) / "bin/snap-v8-3/Experiment.dll"
            snapshot.parent.mkdir(parents=True)
            snapshot.touch()
            self.assertEqual(evaluator.default_worker("snap-v8-3"), snapshot)
            for mode in (["--probe", "--ckpt", "a.pt", "--unistone", "none"], ["--verify"]):
                with (self.subTest(mode=mode), patch.object(sys, "argv", [combo.__file__, *mode]),
                      patch.object(combo, "EXP", Path(directory)), patch.object(combo, "DEFAULT_WORKER", release),
                      patch.object(trainer, "gpu_server", return_value=contextlib.nullcontext(1234)),
                      patch.object(trainer, "run_worker", return_value={}) as worker,
                      contextlib.redirect_stdout(io.StringIO())):
                    combo.main()
                    command = worker.call_args.args[0]
                    self.assertEqual(command[1], str(release.resolve()))
                    self.assertIn("unistone=none", command)



def test_encode_state_maps_only_legacy_second_half():
    state = dict(OwnDeck=[], OppPlayed=[], Dense128=[], Turn=1,
                 Tokens=[dict(CardId="BODY", Zone=3, Slot=0, Attrs=[], CompIds=["DONOR"] * 3,
                              CompRoles=[2, 8, 9])])
    for vocab, expected in ((8, [2, 2, 9]), (9, [2, 8, 9])):
        cfg = replace(trainer.AutoConfig(), comp_role_vocab=vocab)
        row = trainer.encode_state(dict(State=state), {"BODY": 1, "DONOR": 2}, config=cfg)
        assert list(row["tok_comp_roles"][0][:3]) == expected
    assert state["Tokens"][0]["CompRoles"] == [2, 8, 9]


def test_bc_protected_seed_filter_and_complete_shards(tmp_path, monkeypatch):
    shards = tmp_path / "shards"
    shards.mkdir()
    write_games(shards / "v7_sp_9800000_s0.jsonl", [dict(Seed=s, Winner=1) for s in
                (5400999, 9700000, 9719999, 20, 21)])
    write_games(shards / "v7_sp_9800010_s0.partial.jsonl", [dict(Seed=9800010, Winner=1)])
    received = []
    monkeypatch.setattr(sys, "argv", ["train_autostone.py", "bc", "--expert-dirs", str(tmp_path),
                                     "--out", str(tmp_path / "out"), "--device", "cpu"])
    monkeypatch.setattr(trainer, "train_bc", received.append)
    trainer.main()
    a, = received
    assert (a.card_delta_lr_mult, a.card_delta_wd, a.sot_vf_weight) == (1., None, 0.)
    assert (a.init_ckpt, a.search_q_kl_weight, a.root_v_distill_weight, a.search_q_tau) == (None, 0., 0., .033)
    assert [g["Seed"] for g in trainer.read_games(a.expert_dirs, forbid=trainer.seed_ranges(a.forbid_seeds))] == [
        20, 21]


@pytest.mark.parametrize("option", ["search-q-kl-weight", "root-v-distill-weight", "search-q-tau"])
@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf", "0"])
def test_bc_distillation_cli_validation(tmp_path, monkeypatch, capsys, option, value):
    received = []
    monkeypatch.setattr(trainer, "train_bc", received.append)
    monkeypatch.setattr(sys, "argv", ["train_autostone.py", "bc", "--expert-dirs", str(tmp_path),
                                     "--out", str(tmp_path / "out"), f"--{option}={value}"])
    if value == "0" and option != "search-q-tau":
        trainer.main()
        assert getattr(received[0], option.replace("-", "_")) == 0.
    else:
        with pytest.raises(SystemExit) as exc:
            trainer.main()
        assert exc.value.code == 2
        assert f"--{option} must be finite and" in capsys.readouterr().err
        assert not received


@pytest.mark.parametrize("relative", ["R5-3722/base.pt", "model-R5_3722.pt", "R2-TrAiN/base.pt"])
def test_bc_refuses_protected_init_paths(tmp_path, monkeypatch, capsys, relative):
    path = tmp_path / relative

    def unexpected(*args, **kwargs):
        pytest.fail("A protected path reached the checkpoint loader or CLI training dispatch")

    monkeypatch.setattr(trainer, "load_checkpoint", unexpected)
    with pytest.raises(ValueError, match="Refusing --init-ckpt"):
        trainer.train_bc(SimpleNamespace(init_ckpt=path, device="cpu"))
    monkeypatch.setattr(trainer, "train_bc", unexpected)
    monkeypatch.setattr(sys, "argv", ["train_autostone.py", "bc", "--expert-dirs", str(tmp_path),
                                     "--out", str(tmp_path / "out"), "--init-ckpt", str(path)])
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2
    assert "Refusing --init-ckpt" in capsys.readouterr().err


def bc_sample(value=0., step=0., seat=1, **search):
    dense = [0.] * 128
    dense[0], dense[107] = value, step
    state = dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense128=dense, Turn=1)
    actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                    SourceCardId="FIRST", **dict.fromkeys(trainer.ACTION_FLAGS, 0))
               for action in (trainer.END_TURN, 0)]
    return dict(State=state, Seat=seat, Turn=1, Actions=actions, ChosenIdx=0, **search)


def bc_game(seed, steps):
    return dict(Seed=seed, Winner=1, Turns=1, EventsSeat1=[], EventsSeat2=[], Steps=steps,
                EotSamples=[bc_sample(-2.)], Turn0Samples=[bc_sample(-4.)])


@pytest.mark.parametrize("distill", [False, True])
def test_bc_warm_start_reuses_real_checkpoint(tmp_path, monkeypatch, distill):
    config = trainer.AutoConfig(sem_dim=6, emb_dim=8, d_model=16, n_heads=2, ffn_dim=24, history_layers=1,
                                state_layers=1, policy_hidden=8, value_hidden=12, dropout=0., value_dropout=0.,
                                use_omniscient_critic=False, history_mode="none", mask_eot_dead_features=True,
                                eot_mask_version=3, comp_role_vocab=9)
    vocab = {"FIRST": 2, "SECOND": 1}
    semantic = torch.arange(18, dtype=torch.float32).reshape(3, 6) / 10
    model = trainer.AutoStoneNet(3, config, semantic)
    with torch.no_grad():
        model.dense_mean.fill_(.75)
        model.dense_std.fill_(1.25)
        model.card_delta.weight[2].fill_(.375)
        model.value_head[-1].bias.fill_(-.5)
    init = tmp_path / "initial.pt"
    trainer.save_checkpoint(init, model, vocab)
    shard = tmp_path / "games.jsonl"
    write_games(shard, [bc_game(21, [bc_sample(SearchQ=[-1., 1.], SearchVisits=[4, 2], RootValueLogit=0.),
                                    bc_sample(SearchVisits=[1, 5]), bc_sample(RootValueLogit=1.5)]),
                        bc_game(20, [bc_sample()])])

    def unexpected(*args, **kwargs):
        pytest.fail("Warm start must not construct a scratch configuration or fit normalization")

    for name in ("load_semantic", "bc_config", "set_dense_stats"):
        monkeypatch.setattr(trainer, name, unexpected)
    encode = trainer.encode_trajectory

    def checked_encode(game, effective_vocab, args, offsets=None, privileged=False, config=None):
        assert args.init_ckpt == init and isinstance(args.init_ckpt, Path)
        assert (effective_vocab, config, privileged) == (vocab, model.config, False)
        encoded = encode(game, effective_vocab, args, offsets, privileged, config)
        assert encoded[1][0][0]["act_ids"][0, 0] == vocab["FIRST"]
        return encoded

    monkeypatch.setattr(trainer, "encode_trajectory", checked_encode)

    def leave_weights_unchanged(model, optimizer, loss):
        optimizer.step()  # No gradients are populated, so weights stay unchanged.
        return loss.detach().item()

    monkeypatch.setattr(trainer, "optimize", leave_weights_unchanged)
    out = tmp_path / "out"
    argv = ["train_autostone.py", "bc", "--expert-dirs", str(shard), "--out", str(out), "--init-ckpt", str(init),
            "--device", "cpu", "--epochs", "1", "--embeddings", str(tmp_path / "missing-embeddings.json"),
            "--config", str(tmp_path / "missing-config.json"), "--omniscient-critic", "--eot-mask-version", "2"]
    if distill:
        argv += ["--search-q-kl-weight", ".7", "--root-v-distill-weight", ".8", "--search-q-tau", ".25"]
    monkeypatch.setattr(sys, "argv", argv)
    with (patch.object(trainer, "search_q_visited_kl", wraps=trainer.search_q_visited_kl) as search_loss,
          patch.object(trainer, "root_value_distill_loss", wraps=trainer.root_value_distill_loss) as root_loss):
        trainer.main()
    assert search_loss.call_count == root_loss.call_count == int(distill)
    if distill:
        _, mask, q, visits, tau = search_loss.call_args.args
        assert mask.tolist() == [[True, True]]
        assert q.tolist() == [[-1., 1.]] and visits.tolist() == [[4, 2]] and tau == .25
        _, rows, root, present = root_loss.call_args.args
        assert rows.tolist() == [0, 1, 2]
        assert root.tolist() == [0., 0., 1.5] and present.tolist() == [True, False, True]

    loaded, loaded_vocab = trainer.load_checkpoint(out / "best.pt", "cpu")
    assert loaded_vocab == vocab and loaded.config == config
    assert torch.count_nonzero(loaded.sem_emb) > 0
    loaded_state = loaded.state_dict()
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded_state[name], expected, atol=0, rtol=0)


def test_pack_root_value_presence_is_independent_of_search_q():
    game = bc_game(21, [bc_sample(RootValueLogit=0.), bc_sample(SearchVisits=[1, 2]),
                        bc_sample(SearchQ=[-1., .5], SearchVisits=[2, 1], RootValueLogit=-.75), bc_sample()])
    game["Steps"].append(dict(bc_sample(RootValueLogit=3.), Actions=bc_sample()["Actions"][:1]))
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5)
    _, targets = trainer.trajectory_batch([game], {}, "cpu", args)
    assert targets["policy_rows"].tolist() == [0, 1, 2, 3]
    assert targets["has_root_v"].dtype == torch.bool
    assert targets["has_root_v"].tolist() == [True, False, True, False]
    assert targets["root_v_logit"].tolist() == [0., 0., -.75, 0.]
    assert targets["has_search_q"].tolist() == [False, False, True, False]
    assert targets["search_q"][1].tolist() == [0., 0.] and targets["search_visits"][1].tolist() == [1, 2]


def test_search_q_visited_kl_exact_match_and_mismatch():
    q = torch.tensor([[-1., 0., 1.], [.9, -.4, .3]], dtype=torch.float64)
    visits = torch.tensor([[3, 0, 4], [1, 3, 1]])
    mask = torch.ones_like(visits, dtype=torch.bool)
    visited = visits > 0
    tau = .33
    teacher_logits = q.sigmoid() / tau
    match = (teacher_logits + torch.tensor([[3.], [-2.]])).requires_grad_()
    matching_loss = trainer.search_q_visited_kl(match, mask, q, visits, tau)
    torch.testing.assert_close(matching_loss, torch.zeros_like(matching_loss), atol=1e-12, rtol=0)
    matching_loss.backward()
    torch.testing.assert_close(match.grad, torch.zeros_like(match), atol=1e-12, rtol=0)

    student = torch.tensor([[.2, 10., -.7], [.1, -.4, 1.]], dtype=torch.float64, requires_grad=True)
    actual = trainer.search_q_visited_kl(student, mask, q, visits, tau)
    expected_losses, expected_grad = [], torch.zeros_like(student)
    for row in range(len(student)):
        select = visited[row]
        target = teacher_logits[row, select].softmax(0)
        prediction = student.detach()[row, select].log_softmax(0)
        expected_losses.append(F.kl_div(prediction, target, reduction="sum"))
        expected_grad[row, select] = (prediction.exp() - target) / len(student)
    torch.testing.assert_close(actual, torch.stack(expected_losses).mean(), atol=1e-12, rtol=0)
    assert actual > 0
    actual.backward()
    torch.testing.assert_close(student.grad, expected_grad, atol=1e-12, rtol=0)


def test_search_q_visited_kl_excludes_unvisited_illegal_and_invalid_rows():
    nan, inf = float("nan"), float("inf")
    logits = torch.tensor([[.5, nan, inf, -.25], [nan, inf, 1., 2.], [0., 1., 2., 3.],
                           [0., 1., 2., 3.], [0., 1., 2., 3.], [nan, nan, nan, nan]], requires_grad=True)
    mask = torch.tensor([[True, True, False, True]] + [[True] * 4] * 5)
    q = torch.tensor([[-.4, nan, inf, .7], [.2, nan, inf, -inf], [.5, nan, 0., 0.],
                      [.5, inf, 0., 0.], [.5, -inf, 0., 0.], [nan, nan, nan, nan]])
    visits = torch.tensor([[2, 0, 3, 1], [1, 0, 0, 0]] + [[2, 1, 0, 0]] * 3 + [[0] * 4])
    actual = trainer.search_q_visited_kl(logits, mask, q, visits, .25)
    teacher = (q[0, [0, 3]].sigmoid() / .25).softmax(0)
    logp = logits.detach()[0, [0, 3]].log_softmax(0)
    torch.testing.assert_close(actual, F.kl_div(logp, teacher, reduction="sum"))
    actual.backward()
    expected_grad = torch.zeros_like(logits)
    expected_grad[0, [0, 3]] = logp.exp() - teacher
    torch.testing.assert_close(logits.grad, expected_grad)


@pytest.mark.parametrize("empty", [False, True])
def test_search_q_visited_kl_graph_connected_zero(empty):
    logits = torch.empty((0, 2)) if empty else torch.tensor([[float("nan"), float("inf")]])
    logits.requires_grad_()
    loss = trainer.search_q_visited_kl(logits, torch.ones_like(logits, dtype=torch.bool),
                                       torch.full_like(logits, float("nan")), torch.ones_like(logits), .033)
    assert loss.item() == 0.
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_root_value_distill_exact_bce_and_skips_missing_and_invalid_teachers():
    nan, inf = float("nan"), float("inf")
    logits = torch.tensor([.4, nan, inf, -inf, -.7, nan, -inf], requires_grad=True)
    policy_rows = torch.tensor([4, 0, 5, 2, 3, 6])
    root = torch.tensor([0., -2., -100., nan, inf, -inf])
    has_root = torch.tensor([True, True, False, True, True, True])
    actual = trainer.root_value_distill_loss(logits, policy_rows, root, has_root)
    selected = policy_rows[:2]
    target = root[:2].sigmoid()
    torch.testing.assert_close(actual, F.binary_cross_entropy_with_logits(logits.detach()[selected], target))
    actual.backward()
    expected_grad = torch.zeros_like(logits)
    expected_grad[selected] = (logits.detach()[selected].sigmoid() - target) / len(selected)
    torch.testing.assert_close(logits.grad, expected_grad)


@pytest.mark.parametrize("empty", [False, True])
def test_root_value_distill_graph_connected_zero(empty):
    logits = torch.tensor([float("nan"), float("inf")], requires_grad=True)
    rows = torch.tensor([], dtype=torch.long) if empty else torch.tensor([0, 1])
    root = torch.tensor([0., float("nan")])[:len(rows)]
    has_root = torch.tensor([False, True])[:len(rows)]
    loss = trainer.root_value_distill_loss(logits, rows, root, has_root)
    assert loss.item() == 0.
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_bc_wide_config_and_card_delta_schedule(tmp_path):
    path = tmp_path / "config.json"
    settings = dict(sem_dim=512, emb_dim=48, d_model=384, n_heads=6, ffn_dim=64, history_layers=1,
                    state_layers=1, n_plan_tokens=3, policy_hidden=32, value_hidden=48, comp_role_vocab=9,
                    mask_eot_dead_features=True, eot_mask_version=3, use_omniscient_critic=False)
    path.write_text(json.dumps(settings), encoding="utf-8")
    config = trainer.bc_config(SimpleNamespace(config=path, omniscient_critic=None), 512)
    assert all(getattr(config, key) == value for key, value in settings.items())
    model = trainer.AutoStoneNet(3, config)
    for decay in (None, .07):
        args = SimpleNamespace(lr=.001, wd=.02, epochs=4, card_delta_lr_mult=2.5, card_delta_wd=decay)
        optimizer = trainer.bc_optimizer(model, args)
        scheduler = trainer.bc_epoch_scheduler(optimizer, args.epochs)
        groups = optimizer.param_groups
        assert groups[2]["params"][0] is model.card_delta.weight and len(groups[2]["params"]) == 1
        assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
        assert groups[2]["weight_decay"] == (args.wd if decay is None else decay)
        for _ in range(args.epochs + 1):
            lr, _, delta_lr = scheduler.get_last_lr()
            assert abs(delta_lr / lr - args.card_delta_lr_mult) < 1e-9
            optimizer.step()
            scheduler.step()


def test_bc_sot_bce_only_selects_rounded_zero_steps():
    dense = torch.zeros(4, 128)
    dense[:, 107] = torch.tensor([.04, .06, 0., 0.])
    logits = torch.tensor([-.5, .25, .5, 1.], requires_grad=True)
    labels = torch.ones(4)
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss = trainer.sot_value_loss(bce, dense, torch.tensor([0, 0, 1, 2]))
    torch.testing.assert_close(loss, bce[0])
    loss.backward()
    assert logits.grad[0] != 0 and not logits.grad[1:].any()
    assert trainer.sot_value_loss(bce, dense, torch.ones(4, dtype=torch.long)) == 0


@pytest.mark.parametrize("empty", [False, True])
def test_validate_bc_sot_aggregates_only_start_steps_with_adjusted_logits(empty):
    class Model(torch.nn.Module):
        config = trainer.AutoConfig()

        def forward_game_trajectory(self, batch, *history):
            mask = batch["act_mask"]
            return dict(value_logit=batch["dense"][:, 0],
                        policy_logits=torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf))

    games = [bc_game(20, [bc_sample(-2., .04), bc_sample(10., .06, 2), bc_sample(0.)]),
             bc_game(40, [bc_sample(2., .01, 2), bc_sample(-10., .06)])]
    if empty:
        for game in games:
            for step in game["Steps"]:
                step["State"]["Dense128"][107] = .06
    args = SimpleNamespace(device="cpu", bf16=False, batch_games=1, in_turn_vf_weight=.25,
                           turn0_weight=1.5, label_smoothing=.02, soft_kl_weight=.5, sot_vf_weight=12.)
    encoded = [trainer.encode_trajectory(game, {}, args, lambda game, seat, sample: 3. if seat == 1 else -3.)
               for game in games]
    metrics = trainer.validate_bc(Model(), encoded, args)
    if empty:
        assert metrics["val_sot_vf"] is None and metrics["val_sot_auc"] == .5
    else:
        expected = F.binary_cross_entropy_with_logits(torch.tensor([1., 3., -1.]), torch.tensor([1., 1., 0.]))
        assert metrics["val_sot_vf"] == pytest.approx(expected.item())
        assert metrics["val_sot_auc"] == 1.
    eot_bce = F.binary_cross_entropy_with_logits(torch.tensor([1.]), torch.ones(1)).item()
    assert metrics["val_ce"] == pytest.approx(torch.log(torch.tensor(2.)).item())
    assert metrics["val_eot_vf"] == pytest.approx(eot_bce)
    assert metrics["joint_score"] == metrics["val_ce"] + 1.5 * metrics["val_eot_vf"]


class DeltaFineTuningTest(unittest.TestCase):
    @staticmethod
    def game(seed=1, *, trajectory=False):
        def state(value):
            return dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[value], Turn=1)

        event = dict(EventType=0, IsOwn=1, TargetSide=0, TurnStep=0, Turn=1, Delta6=[0] * 6)
        teacher = "TeacherV63Static" if trajectory else "TeacherV5Rollout"
        candidates = [dict(EotState=state(value), DeltaEvents=[event], IsTerminal=False, **{teacher: score})
                      for value, score in ((0.2, 0.75), (0.5, 0.25), (0.9, 0.5))]
        group = dict(Seat=1, Turn=1, RootEventCursor=1, RootState=state(0.0), Candidates=candidates)
        game = dict(Seed=seed, Winner=1, Turns=1, EventsSeat1=[event], EventsSeat2=[],
                    SiblingGroups=[group], EotSamples=[], Steps=[], Turn0Samples=[])
        if trajectory:
            sample = dict(Seat=1, State=state(0.3), Turn=1, EventCursor=1)
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                            **dict.fromkeys(trainer.ACTION_FLAGS, 0)) for action in (trainer.END_TURN, 0)]
            game.update(EotSamples=[sample], Steps=[dict(sample, Actions=actions, ChosenIdx=0)])
        return game

    def test_v5_rollout_teacher_and_listwise_loss(self):
        game = self.game()
        candidates = game["SiblingGroups"][0]["Candidates"]
        candidates.extend([dict(candidates[0], IsTerminal=True), dict(candidates[0], TeacherV5Rollout=None),
                           dict(candidates[0], TeacherV5Rollout=float("nan"))])
        args = SimpleNamespace(delta_teacher="v5_rollout", delta_teacher_lambda=0.0)
        groups = list(trainer.delta_groups(game, args))
        _, offsets, _, teacher = trainer.pack_delta_groups(groups, {}, "cpu", trainer.AutoConfig())
        self.assertEqual(offsets, [0, 3])
        torch.testing.assert_close(teacher, torch.tensor([0.75, 0.25, 0.5]))
        student = torch.tensor([2.0, -1.0, 0.0], requires_grad=True)
        loss, top, hits, pairs = trainer.delta_listwise(student, teacher, offsets, 0.25, 1.0, metrics=True)
        expected = -(torch.tensor([3.0, 1.0, 2.0]).softmax(0) * student.log_softmax(0)).sum()
        torch.testing.assert_close(loss, expected)
        self.assertEqual((top, hits, pairs), (1, 3, 3))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_blend_v5_v63_scale_matching(self):
        game = self.game()
        group = game["SiblingGroups"][0]
        for cand, score in zip(group["Candidates"], (100, 300, 200)):
            cand["TeacherV63Static"] = score
        group["Candidates"].append(dict(group["Candidates"][0], TeacherV63Static=None))
        args = SimpleNamespace(delta_teacher="blend_v5_v63", delta_teacher_lambda=0.25)
        [blended] = trainer.delta_groups(game, args)
        self.assertEqual([candidate[2] for candidate in blended.candidates], [0.625, 0.375, 0.5])

    def test_group_weight_and_turn_normalization(self):
        game = self.game()
        [group] = game["SiblingGroups"]
        game["SiblingGroups"] = [dict(group, GroupWeight=3), dict(group, GroupWeight=None), dict(group, Turn=2)]
        args = SimpleNamespace(delta_teacher="v5_rollout", delta_teacher_lambda=0.0)
        self.assertEqual([g.weight for g in trainer.delta_groups(game, args)], [3.0, 1.0, 1.0])
        args.delta_turn_normalize = True
        self.assertEqual([g.weight for g in trainer.delta_groups(game, args)], [1.5, 0.5, 1.0])
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            game["SiblingGroups"][0]["GroupWeight"] = invalid
            with self.subTest(weight=invalid), self.assertRaisesRegex(ValueError, "Invalid GroupWeight"):
                list(trainer.delta_groups(game, args))

    def run_delta_ft(self, mixed):
        config = trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                    history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                    dropout=0, value_dropout=0, use_delta_head=True)
        torch.manual_seed(17)
        initial = trainer.AutoStoneNet(1, config)
        trajectory_calls = []
        trajectory_losses = trainer.delta_trajectory_losses
        shuffle = trainer.random.Random.shuffle

        def record_trajectory(model, init_policy, games, vocab, args, *, measure_anchor=False):
            trajectory_calls.append((measure_anchor, [game["Seed"] for game in games]))
            self.assertTrue(all(trainer.has_trajectory(game) for game in games))
            result = trajectory_losses(model, init_policy, games, vocab, args, measure_anchor=measure_anchor)
            self.assertGreater(len(result[2]), 0)
            self.assertIsNotNone(result[3])
            return result

        def shuffle_groups(rng, items):
            # Preserve the source order so the 32-game training chunk contains only primary groups.
            if items and not isinstance(items[0], trainer.DeltaGame):
                shuffle(rng, items)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt, data, real, out = (root / name for name in ("init.pt", "srb.jsonl", "real", "out"))
            n_train = 32 if mixed else 1
            train_seeds = [seed for seed in range(1, 100) if seed % 10][:n_train]
            write_games(data, [self.game(seed) for seed in train_seeds + [100]])
            trainer.save_checkpoint(ckpt, initial, {})
            argv = ["train_autostone.py", "delta-ft", "--init", str(ckpt), "--out", str(out),
                    "--device", "cpu", "--epochs", "1", "--batch-games", "1", "--batch-groups", "32",
                    "--delta-teacher", "v5_rollout", "--delta-w-vf", "0", "--data", str(data)]
            if mixed:
                real.mkdir()
                write_games(real / "games.jsonl", [self.game(seed, trajectory=True) for seed in (91, 110)])
                argv += [str(real), "--delta-aux-teacher", "v63_static", "--delta-aux-weight", "0.5",
                         "--policy-kl-weight", "0.2", "--value-anchor-weight", "0.3"]
            else:
                argv += ["--policy-kl-weight", "0", "--value-anchor-weight", "0"]
            with (patch.object(sys, "argv", argv),
                  patch.object(trainer, "delta_trajectory_losses", side_effect=record_trajectory),
                  patch.object(trainer.random.Random, "shuffle", shuffle_groups)):
                trainer.main()

            metrics = json.loads((out / "delta-ft-log.jsonl").read_text(encoding="utf-8"))
            self.assertTrue((out / "best.pt").is_file())
            self.assertEqual((metrics["train_groups"], metrics["val_groups"]), (n_train, 1))
            self.assertGreater(metrics["train_list_loss"], 0.0)
            self.assertGreater(metrics["val_list_loss"], 0.0)
            self.assertEqual(trajectory_calls, [(False, [91]), (True, [110])] if mixed else [])
            if mixed:
                self.assertGreater(metrics["train_aux_list_loss"], 0.0)
                self.assertGreater(metrics["val_aux_list_loss"], 0.0)
                self.assertGreater(metrics["val_eot_vf"], 0.0)
                self.assertIsNotNone(metrics["val_policy_kl"])
                self.assertIsNotNone(metrics["val_value_anchor_mse"])
            else:
                self.assertIsNone(metrics["val_eot_vf"])
                self.assertIsNone(metrics["val_policy_kl"])
                self.assertIsNone(metrics["val_value_anchor_mse"])

    def test_delta_ft_rollout_only(self):
        self.run_delta_ft(mixed=False)

    def test_delta_ft_rollout_and_aux_trajectory(self):
        self.run_delta_ft(mixed=True)


class ValueFineTuningTest(unittest.TestCase):
    def test_flag_validation(self):
        argv = ["train_autostone.py", "value-ft", "--init", "init.pt", "--data-dirs", "data",
                "--out", "unused"]
        for flags, message in (
            (["--freeze-policy-delta", "--freeze-trunk"], "cannot be combined with --freeze-trunk"),
            (["--freeze-policy-delta", "--policy-bc-weight", "0.1"], "zero with --freeze-policy-delta"),
            (["--td-weight", "1.1"], "--td-weight must be in"),
            (["--td-weight", "nan"], "--td-weight must be in"),
            (["--lam-turn=-0.1"], "--lam-turn must be in"),
            (["--value-anchor-weight=-0.01"], "--value-anchor-weight must be finite and nonnegative"),
            (["--value-anchor-weight", "inf"], "--value-anchor-weight must be finite and nonnegative"),
        ):
            with self.subTest(flags=flags), patch.object(sys, "argv", argv + flags):
                with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
                    trainer.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, stderr.getvalue())

        flags = ["--freeze-policy-delta", "--policy-kl-weight", "0"]
        with tempfile.TemporaryDirectory() as out, patch.object(trainer, "train_value_ft") as run:
            with patch.object(sys, "argv", argv[:-1] + [out] + flags):
                trainer.main()
            args = run.call_args.args[0]
            self.assertTrue(args.freeze_policy_delta)
            self.assertEqual((args.policy_kl_weight, args.td_weight, args.lam_turn, args.value_anchor_weight),
                             (0.0, 0.0, 0.8, 0.0))
            self.assertIsNone(args.val_dirs)

    def test_td_targets_with_unsorted_eot_and_missing_step_values(self):
        eot = [dict(Seat=seat, Turn=turn, EventCursor=cursor)
               for seat, turn, cursor in ((1, 2, 1), (1, 1, 3), (1, 2, 3), (2, 2, 3))]
        steps = [dict(Seat=1, ChosenIdx=0, Actions=[dict(ActionType=action)])
                 for action in (0, trainer.END_TURN, trainer.END_TURN, 0)]
        steps[2]["OldValueProb"] = 0.0
        steps[3]["OldValueProb"] = None
        games = [dict(Winner=1, Steps=steps, EotSamples=eot), dict(Winner=0, EotSamples=[eot[0]])]
        terminal = torch.tensor([1., 1., 1., 0., .5, 1., 1., 1., 1., .5])
        targets = dict(outcome=terminal, eot_rows=[(i, 0, i) for i in range(4)] + [(4, 1, 0)],
                       step_rows=[(5 + i, 0, i) for i in range(4)])
        logits = torch.logit(torch.tensor([.4, .9, .25, .4, .9, .1, .2, .25, .6, .3]))
        args = SimpleNamespace(td_weight=0.0, lam_turn=0.8)
        pure_terminal = trainer.value_ft_targets(games, targets, None, args)
        torch.testing.assert_close(pure_terminal, terminal)

        args.td_weight = 0.5
        # The final winning EOT return is 1, then .85 and .76 in reverse order.
        # Step returns are 1, .92 (fallback .6), .736 (recorded 0), and .736 (same turn).
        expected = torch.tensor([.925, .88, 1., 0., .5, .868, .868, .96, 1., .5])
        torch.testing.assert_close(trainer.value_ft_targets(games, targets, logits, args), expected)
        torch.testing.assert_close(targets["outcome"], pure_terminal)

    def test_explicit_validation_sources_use_disjoint_seed_buckets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            train_path, val_path = data / "games.jsonl", root / "val.jsonl"
            for path, seeds in ((train_path, (1, 2, 10)), (val_path, (1, 3, 20))):
                write_games(path, [dict(Seed=seed, Winner=1, EotSamples=[{}]) for seed in seeds])

            train, default_val = trainer.index_value_games([data], 10)
            explicit_train, val = trainer.index_value_games([data], 10, val_paths=[val_path])
            self.assertEqual(train, explicit_train)
            self.assertEqual([entry.seed for entry in train], [1, 2])
            self.assertEqual([entry.seed for entry in default_val], [10])
            self.assertEqual([entry.seed for entry in val], [20])
            _, overlapping_val = trainer.index_value_games([data], 10, val_paths=[data, train_path, val_path])
            self.assertEqual([entry.seed for entry in overlapping_val], [10, 20])
            split_train, split_val = trainer.index_value_games([val_path], 20, val_paths=[train_path, val_path])
            self.assertEqual([entry.seed for entry in split_train], [1, 3])
            self.assertEqual([entry.seed for entry in split_val], [20])

    def test_frozen_heads_anchor_and_terminal_validation(self):
        config = trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                    history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                    dropout=0, value_dropout=0, use_delta_head=True, delta_arch=2)
        torch.manual_seed(17)
        initial = trainer.AutoStoneNet(1, config).eval()

        def game(seed, winner):
            state = dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[seed / 20], Turn=1)
            sample = dict(Seat=1, State=state, Turn=1, EventCursor=0)
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                            **dict.fromkeys(trainer.ACTION_FLAGS, 0)) for action in (trainer.END_TURN, 0)]
            return dict(Seed=seed, Winner=winner, EventsSeat1=[], EventsSeat2=[], Turns=2,
                        Steps=[dict(sample, Actions=actions, ChosenIdx=0, OppHandIds=[], OppDeckCounts={})],
                        EotSamples=[sample, dict(sample, Turn=2)], Turn0Samples=[sample])

        frozen = ("pol_act.", "pol_head1.", "pol_head2.", "delta_head.", "delta_adv_head.", "delta_xattn.")
        losses, reference_calls = [], []
        optimize = trainer.optimize
        forward = trainer.AutoStoneNet.forward_game_trajectory

        def record_update(model, optimizer, loss):
            for name, param in model.named_parameters():
                self.assertEqual(param.requires_grad, not name.startswith(frozen), name)
            losses.append(loss.item())
            return optimize(model, optimizer, loss)

        def record_forward(model, *args, **kwargs):
            if not model.value_head[-1].bias.requires_grad:
                self.assertFalse(torch.is_grad_enabled())
                reference_calls.append(model.training)
            return forward(model, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt, data, val, out = (root / name for name in ("init.pt", "train.jsonl", "val.jsonl", "out"))
            val_games = [game(10, 1), game(20, 2)]
            write_games(data, [game(1, 1), game(2, 1)])
            write_games(val, val_games)
            trainer.save_checkpoint(ckpt, initial, {})
            argv = ["train_autostone.py", "value-ft", "--init", str(ckpt), "--data-dirs", str(data),
                    "--val-dirs", str(val), "--out", str(out), "--device", "cpu", "--epochs", "1",
                    "--batch-games", "1", "--lr", "0.01", "--freeze-policy-delta", "--td-weight", "0.5",
                    "--lam-turn", "0.8", "--value-anchor-weight", "0.1333"]
            with (patch.object(sys, "argv", argv), patch.object(trainer, "optimize", side_effect=record_update),
                  patch.object(trainer.AutoStoneNet, "forward_game_trajectory", record_forward)):
                trainer.main()

            metrics = json.loads((out / "value-ft-log.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((metrics["train_games"], metrics["val_games"]), (2, 2))
            self.assertEqual(reference_calls, [False] * 6)  # Two train and four pre/post validation batches.
            self.assertEqual(metrics["pre_val_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["post_val_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["train_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["train_priv_loss"], 0.0)
            expected = (metrics["train_vf_loss"] + 0.1 * metrics["train_aux_loss"]
                        + 0.5 * (metrics["train_priv_loss"] + metrics["train_policy_kl"])
                        + 0.1333 * metrics["train_value_anchor_mse"])
            self.assertAlmostEqual(sum(losses) / len(losses), expected, places=6)

            trained, _ = trainer.load_checkpoint(out / "best.pt", "cpu")
            before, after = initial.state_dict(), trained.state_dict()
            for prefix in (*frozen, "state_blocks.", "value_head.", "priv_critic."):
                keys = [key for key in before if key.startswith(prefix)]
                self.assertTrue(keys, prefix)
                self.assertEqual(any(not torch.equal(before[key], after[key]) for key in keys),
                                 prefix not in frozen, prefix)

            args = SimpleNamespace(in_turn_vf_weight=0.25, eot_vf_weight=2.5, turn0_weight=1.5)
            inputs, targets = trainer.trajectory_batch(val_games, {}, "cpu", args, config=config)
            with torch.no_grad():
                logits = trained.eval().forward_game_trajectory(*inputs)["value_logit"]
                init_logits = initial.forward_game_trajectory(*inputs)["value_logit"]
            for kind, name in enumerate(("step", "eot", "turn0")):
                select = targets["kind"] == kind
                loss = F.binary_cross_entropy_with_logits(logits[select], targets["outcome"][select])
                self.assertAlmostEqual(metrics[f"post_val_{name}_vf"], loss.item(), places=6)
            eot = targets["kind"] == 1
            terminal = targets["outcome"][eot]
            self.assertEqual(metrics["post_val_eot_auc"], trainer.binary_auc(terminal.tolist(), logits[eot].tolist()))
            self.assertAlmostEqual(metrics["post_val_eot_brier"],
                                   F.mse_loss(logits[eot].sigmoid(), terminal).item(), places=6)
            self.assertAlmostEqual(metrics["post_val_value_anchor_mse"],
                                   F.mse_loss(logits[eot], init_logits[eot]).item(), places=6)


class HistoryModeTest(unittest.TestCase):
    @staticmethod
    def config(mode="full"):
        return trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                  history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                  dropout=0, value_dropout=0, max_events=4, history_mode=mode)

    @staticmethod
    def state():
        return dict(deck=torch.tensor([1]).numpy(), deck_counts=torch.tensor([1.]).numpy(),
                    played=torch.tensor([1]).numpy(), played_counts=torch.tensor([1.]).numpy(),
                    tok_ids=torch.tensor([1]).numpy(), tok_zone=torch.tensor([0]).numpy(),
                    tok_slot=torch.tensor([0]).numpy(), tok_attrs=torch.zeros((1, 44)).numpy(),
                    tok_comp_ids=torch.zeros((1, 6), dtype=torch.int32).numpy(),
                    tok_comp_roles=torch.zeros((1, 6), dtype=torch.int32).numpy(),
                    act_info=torch.zeros((0, 5), dtype=torch.int32).numpy(),
                    act_ids=torch.zeros((0, 2), dtype=torch.int32).numpy(),
                    act_flags=torch.zeros((0, 4)).numpy(), dense=torch.zeros(128).numpy())

    @staticmethod
    def history(length=8):
        meta = [[0 if i % 2 else 1, 0 if i % 3 else 1, 0, 0, i // 2] for i in range(length)]
        return dict(ev_src=torch.arange(1, length + 1, dtype=torch.int32).numpy(),
                    ev_tgt=torch.arange(1, length + 1, dtype=torch.int32).numpy(),
                    ev_meta=torch.tensor(meta, dtype=torch.int32).numpy(),
                    ev_delta=torch.zeros((length, 6)).numpy())

    def test_checkpoint_modes_and_override(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in trainer.HISTORY_MODES:
                model = trainer.AutoStoneNet(2, self.config(mode))
                path = Path(directory) / f"{mode}.pt"
                trainer.save_checkpoint(path, model, {"CARD": 1})
                raw = torch.load(path, weights_only=True)
                self.assertEqual("history_mode" in raw["config"], mode != "full")
                loaded, _ = trainer.load_checkpoint(path, "cpu")
                self.assertEqual(loaded.config.history_mode, mode)
                overridden, _ = trainer.load_checkpoint(path, "cpu", history_mode="none")
                self.assertEqual(overridden.config.history_mode, "none")
                self.assertEqual(set(model.state_dict()), set(overridden.state_dict()))

    def test_prev_turns_forward_trajectory_parity_with_late_window(self):
        config = self.config("prev_turns")
        model = trainer.AutoStoneNet(20, config).eval()
        state = self.state()
        history = self.history()
        batch = trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([history], "cpu")
        trajectory_state = trainer.pack_states([state], "cpu", config=config)
        trajectory_history = trainer.pack_history([history], "cpu")
        with torch.no_grad():
            direct = model(batch)
            trajectory = model.forward_game_trajectory(trajectory_state, trajectory_history,
                                                       torch.tensor([0]), torch.tensor([len(history["ev_src"])]))
        torch.testing.assert_close(direct["value_logit"], trajectory["value_logit"], atol=0, rtol=0)

    def test_none_skips_history_and_has_finite_gradients(self):
        config = self.config("none")
        model = trainer.AutoStoneNet(20, config)
        state = self.state()
        batch = trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([self.history(3)], "cpu")
        with patch.object(model, "encode_history", side_effect=AssertionError("history should be skipped")):
            output = model(batch)
        output["value_logit"].sum().backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        changed = dict(batch)
        changed["ev_src"] = changed["ev_src"] + 7
        with torch.no_grad():
            other = model(changed)
        torch.testing.assert_close(output["value_logit"], other["value_logit"], atol=0, rtol=0)

    def test_prev_turns_length_vectorized_rules(self):
        meta = torch.tensor([[[0, 0, 0, 0, 0], [13, 0, 0, 0, 1],
                              [1, 1, 0, 0, 1], [0, 0, 0, 0, 2]]])
        lengths = torch.tensor([4])
        self.assertEqual(trainer.prev_turns_lengths(meta, lengths).item(), 4)
        empty = torch.zeros((1, 0, 5), dtype=torch.long)
        self.assertEqual(trainer.prev_turns_lengths(empty, torch.tensor([0])).item(), 0)

    def test_offline_history_override_keeps_native_init_policy(self):
        native = trainer.AutoStoneNet(2, self.config("full"))
        learner = trainer.AutoStoneNet(2, self.config("prev_turns"))
        with tempfile.TemporaryDirectory() as directory:
            init = Path(directory) / "init.pt"
            pair_dir = Path(directory) / "rollouts"
            pair_dir.mkdir()
            args = SimpleNamespace(
                offline_pairs=[(pair_dir, init)], offline_dirs=[], init=init, device="cpu",
                delta_arch=None, mask_eot_dead_features=False, history_mode="prev_turns",
                dry_run_target_kl=True, seed=17, delta_w_adv=0.0,
            )
            calls = []

            def fake_load(path, device, **kwargs):
                calls.append(kwargs)
                return (learner if kwargs.get("history_mode") == "prev_turns" else native), {"CARD": 1}

            with (patch.object(trainer, "index_offline_games", return_value=([], [object()])),
                  patch.object(trainer, "load_checkpoint", side_effect=fake_load),
                  patch.object(trainer, "require_exit_delta_head"),
                  patch.object(trainer, "sample_offline_games", return_value=[]),
                  patch.object(trainer, "dry_run_target_kl", return_value={}) as dry_run):
                trainer.train_exit_offline(args)
            self.assertEqual(calls[0].get("history_mode"), "prev_turns")
            self.assertNotIn("history_mode", calls[1])
            self.assertIs(dry_run.call_args.args[1][init.resolve()], native)


class VocabExpansionTest(unittest.TestCase):
    vocab = {"SECOND": 2, "FIRST": 1}
    new_embeddings = {"Z_NEW": [0.] * 255 + [1.], "BE_EVENT_106": [1.] + [0.] * 255,
                      "FIRST": [0.] * 256}

    @staticmethod
    def model(arch_version=3):
        config = trainer.model_config(dict(arch_version=arch_version, emb_dim=8, d_model=16,
                                           n_heads=2, ffn_dim=32, history_layers=1, state_layers=1,
                                           policy_hidden=16, value_hidden=16, max_events=4))
        model = trainer.AutoStoneNet(3, config, semantic=torch.randn(3, config.sem_dim)).eval()
        if arch_version == 3:
            with torch.no_grad():
                model.card_delta.weight[1:].normal_()
        return model

    @staticmethod
    def batch(config, card_id):
        state = HistoryModeTest.state()
        ids = torch.tensor([1, card_id], dtype=torch.int32).numpy()
        state.update(deck=ids, deck_counts=[1., 3.], played=ids, played_counts=[2., 4.],
                     tok_ids=[card_id], tok_attrs=torch.zeros((1, config.tok_attr_dim)).numpy(),
                     tok_comp_ids=[[1, card_id, 0, 0, 0, 0]], tok_comp_roles=[[1, 2, 0, 0, 0, 0]],
                     act_info=[[1, 0, 0, 0, 0]], act_ids=[[card_id, 1]], act_flags=[[0., 0., 0., 0.]],
                     dense=torch.zeros(config.dense_dim).numpy())
        history = HistoryModeTest.history(2) | {"ev_src": ids, "ev_tgt": ids[::-1].copy()}
        return trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([history], "cpu")

    def assert_predictions_equal(self, expected, actual):
        for field in ("policy_logits", "value_logit", "aux_hp_diff", "aux_turns_left"):
            self.assertTrue(torch.equal(expected[field].view(torch.int32), actual[field].view(torch.int32)), field)

    def test_expand_learner_preserves_old_ids_and_trains_new_rows(self):
        model = self.model()
        old_sem = model.sem_emb.clone()
        old_delta = model.card_delta.weight.detach().clone()
        batch = self.batch(model.config, 2)
        with torch.no_grad():
            before = model(batch)
        expanded, vocab = trainer.expand_model_vocab(model, self.vocab, self.new_embeddings)
        self.assertIs(expanded, model)
        self.assertEqual(vocab, self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4})
        self.assertIs(trainer.expand_model_vocab(model, vocab, self.new_embeddings)[1], vocab)
        new_id = vocab["BE_EVENT_106"]
        self.assertTrue(torch.equal(old_sem, model.sem_emb[:3]))
        self.assertTrue(torch.equal(old_delta, model.card_delta.weight[:3]))
        self.assertTrue(torch.equal(model.sem_emb[new_id], torch.tensor(self.new_embeddings["BE_EVENT_106"])))
        self.assertEqual(torch.count_nonzero(model.card_delta.weight[3:]).item(), 0)
        with torch.no_grad():
            self.assert_predictions_equal(before, model(batch))
        new_batch = self.batch(model.config, new_id)
        output = model(new_batch)
        (output["policy_logits"].sum() + output["value_logit"].sum()).backward()
        gradient = model.card_delta.weight.grad[new_id]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(torch.count_nonzero(gradient).item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expanded.pt"
            trainer.save_checkpoint(path, model, vocab)
            loaded, loaded_vocab = trainer.load_checkpoint(path, "cpu")
            self.assertEqual(loaded_vocab, vocab)
            with torch.no_grad():
                self.assert_predictions_equal(output, loaded.eval()(new_batch))

    def test_zero_new_reference_matches_padding_in_both_architectures(self):
        for arch in (2, 3):
            with self.subTest(arch=arch), torch.no_grad():
                model = self.model(arch).requires_grad_(False)
                before = model(self.batch(model.config, 0))
                model, vocab = trainer.expand_model_vocab(model, self.vocab, self.new_embeddings, zero_new=True)
                new_batch = self.batch(model.config, vocab["BE_EVENT_106"])
                embedding = model.card_delta if arch == 3 else model.card_emb
                self.assertFalse(embedding.weight.requires_grad)
                self.assertEqual(torch.count_nonzero(embedding.weight[3:]).item(), 0)
                if arch == 3:
                    self.assertEqual(torch.count_nonzero(model.sem_emb[3:]).item(), 0)
                self.assert_predictions_equal(before, model(new_batch))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "reference.pt"
                    trainer.save_checkpoint(path, model, vocab)
                    loaded, _ = trainer.load_checkpoint(path, "cpu")
                    self.assert_predictions_equal(before, loaded.eval()(new_batch))

    def test_align_reference_vocab_preserves_predictions_across_expansions(self):
        target_vocab = self.vocab | {"Z_NEW": 3, "BE_EVENT_106": 4}
        for arch in (2, 3):
            with self.subTest(arch=arch), torch.no_grad():
                reference = self.model(arch).requires_grad_(False)
                before = [reference(self.batch(reference.config, idx)) for idx in range(3)]
                embedding_attr = "card_delta" if arch == 3 else "card_emb"
                original_embedding = getattr(reference, embedding_attr)

                self.assertIs(trainer.align_reference_vocab(reference, self.vocab, dict(self.vocab)), reference)
                self.assertIs(getattr(reference, embedding_attr), original_embedding)
                self.assertIsNone(reference.unknown_card_id_start)

                self.assertIs(trainer.align_reference_vocab(reference, self.vocab, target_vocab), reference)
                self.assertEqual(reference.unknown_card_id_start, 3)
                embedding = getattr(reference, embedding_attr)
                self.assertEqual(embedding.num_embeddings, 5)
                self.assertFalse(embedding.weight.requires_grad)
                self.assertEqual(torch.count_nonzero(embedding.weight[3:]).item(), 0)
                if arch == 3:
                    self.assertEqual(reference.sem_emb.shape[0], 5)
                    self.assertEqual(torch.count_nonzero(reference.sem_emb[3:]).item(), 0)
                for idx in range(5):
                    expected = before[idx] if idx < 3 else before[0]
                    self.assert_predictions_equal(expected, reference(self.batch(reference.config, idx)))

                learner = trainer.AutoStoneNet(len(target_vocab) + 1, reference.config)
                extra = {"NEXT": [1.] * 256}
                _, expanded_vocab = trainer.expand_vocab_from_embeddings(learner, target_vocab, extra, reference)
                self.assertEqual(expanded_vocab, target_vocab | {"NEXT": 5})
                self.assertEqual(reference.unknown_card_id_start, 3)
                self.assertEqual(getattr(reference, embedding_attr).num_embeddings, 6)
                for idx in (3, 4, 5):
                    self.assert_predictions_equal(before[0], reference(self.batch(reference.config, idx)))

    def test_align_reference_vocab_rejects_non_prefix(self):
        reference = self.model()
        for target_vocab in ({"FIRST": 1}, {"FIRST": 2, "SECOND": 1},
                             {"FIRST": 1, "REPLACEMENT": 2, "NEW": 3},
                             self.vocab | {"NEW": 4}, self.vocab | {"NEW": 3, "OTHER": 3}):
            with self.subTest(target_vocab=target_vocab):
                with self.assertRaisesRegex(ValueError, "exact prefix"):
                    trainer.align_reference_vocab(reference, self.vocab, target_vocab)
                self.assertEqual(reference.card_delta.num_embeddings, 3)
                self.assertIsNone(reference.unknown_card_id_start)

    def test_online_starts_both_rollout_slots_with_expanded_vocab(self):
        model = self.model()
        expanded_vocab = self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4}
        older_opponent = trainer.AutoStoneNet(2, model.config).eval()
        trainer.align_reference_vocab(older_opponent, {"FIRST": 1}, self.vocab)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            init = out / "init.pt"
            trainer.save_checkpoint(init, model, self.vocab)
            pool_checkpoint = out / "pool.pt"
            trainer.save_checkpoint(pool_checkpoint, older_opponent, self.vocab)
            embeddings = out / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": self.new_embeddings}), encoding="utf-8")
            args = SimpleNamespace(init=init, device="cpu", mode="grpo", anchor=None, omniscient_critic=None,
                                   expand_vocab_embeddings=embeddings, lr=1e-4, seed=1, pool_ckpts=[pool_checkpoint],
                                   pool_size=1, replay_rounds=0, out=out, start_iter=1, iterations=0)

            @contextlib.contextmanager
            def check_server(args, learner_path, opponent_path):
                learner, learner_vocab = trainer.load_checkpoint(learner_path, args.device)
                opponent, opponent_vocab = trainer.load_checkpoint(opponent_path, args.device)
                self.assertEqual(learner_vocab, expanded_vocab)
                self.assertEqual(opponent_vocab, expanded_vocab)
                self.assertGreater(torch.count_nonzero(learner.sem_emb[3:]).item(), 0)
                [pool_path] = set(opponent_path.parent.glob("opponent-*.pt")) - {opponent_path}
                pool_opponent, pool_vocab = trainer.load_checkpoint(pool_path, args.device)
                self.assertEqual(pool_vocab, expanded_vocab)
                self.assertEqual(pool_opponent.unknown_card_id_start, 2)
                with torch.no_grad():
                    self.assert_predictions_equal(model(self.batch(model.config, 0)),
                                                  opponent.eval()(self.batch(opponent.config, 3)))
                    expected = older_opponent(self.batch(older_opponent.config, 0))
                    for idx in (2, 3, 4):
                        self.assert_predictions_equal(expected, pool_opponent.eval()(self.batch(pool_opponent.config, idx)))
                yield 1234

            with (patch.object(trainer, "load_online_expert", return_value=[]),
                  patch.object(trainer, "gpu_server", side_effect=check_server) as server):
                trainer.train_online(args)
            self.assertFalse(server.call_args.args[1].exists())
            self.assertEqual(trainer.load_checkpoint(init, "cpu")[1], self.vocab)

    def test_offline_expands_initial_and_separate_collector_policies(self):
        model = self.model()
        prior = self.model()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            init, collector = out / "init.pt", out / "collector.pt"
            trainer.save_checkpoint(init, model, self.vocab)
            trainer.save_checkpoint(collector, prior, self.vocab)
            embeddings = out / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": self.new_embeddings}), encoding="utf-8")
            args = SimpleNamespace(init=init, device="cpu", delta_arch=None, delta_w_adv=0.0, seed=1,
                                   expand_vocab_embeddings=embeddings, dry_run_target_kl=True,
                                   offline_pairs=[(out, init), (out, collector)])
            with (patch.object(trainer, "index_offline_games", return_value=([], [object()])),
                  patch.object(trainer, "sample_offline_games", return_value=[]),
                  patch.object(trainer, "dry_run_target_kl", return_value={}) as dry_run):
                trainer.train_exit_offline(args)
                _, references, vocab, _, _ = dry_run.call_args.args
                self.assertEqual(vocab, self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4})
                with torch.no_grad():
                    for path, original in ((init, model), (collector, prior)):
                        reference = references[path.resolve()]
                        self.assert_predictions_equal(original(self.batch(original.config, 0)),
                                                      reference(self.batch(reference.config, 3)))

                trainer.save_checkpoint(collector, prior, {"FIRST": 2, "SECOND": 1})
                with self.assertRaisesRegex(ValueError, "collector checkpoints must share their vocabulary"):
                    trainer.train_exit_offline(args)

    def test_offline_cli_trains_with_older_prefix_collector_and_anchor(self):
        learner, base_vocab = trainer.expand_model_vocab(self.model(), self.vocab, self.new_embeddings)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, init, collector = root / "run", root / "init.pt", root / "collector.pt"
            trainer.save_checkpoint(init, learner, base_vocab)
            trainer.save_checkpoint(collector, self.model(), self.vocab)
            embeddings = root / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": {"NEXT": [1.] * 256}}), encoding="utf-8")
            games = [DeltaFineTuningTest.game(seed, trajectory=True) for seed in (1, 10)]
            for game in games:
                [step] = game["Steps"]
                step["State"]["OwnDeck"] = [{"Id": "FIRST", "Count": 1}, {"Id": "Z_NEW", "Count": 1},
                                            {"Id": "NEXT", "Count": 1}]
                step.update(SearchQ=[0.7, 0.3], SearchVisits=[4, 2], RootValueLogit=0.0)
            (root / "rollout-mini.jsonl").write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")
            argv = ["train_autostone.py", "exit", "--device", "cpu", "--out", str(out), "--init", str(init),
                    "--offline-pairs", f"{root}={collector}", "--anchor", str(collector), "--update-epochs", "1",
                    "--expand-vocab-embeddings", str(embeddings)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                trainer.main()

            metrics = json.loads((out / "exit-log.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((metrics["train_games"], metrics["val_games"], metrics["search_policy_steps"]), (1, 1, 1))
            self.assertIsNotNone(metrics["target_kl"])
            _, trained_vocab = trainer.load_checkpoint(out / "best.pt", "cpu")
            self.assertEqual(trained_vocab, base_vocab | {"NEXT": 5})


if __name__ == "__main__":
    unittest.main()
