"""End-to-end AutoStone smoke test using the real .NET worker and CUDA server."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from autostone_gpu_server import control_rpc, frame, read_frame
from train_autostone import (
    AutoConfig, AutoStoneNet, DEFAULT_DOTNET, DEFAULT_EMBEDDINGS, DEFAULT_WORKER, END_TURN, EXP,
    completed_q_target, delta_aux_loss, encode_events, gpu_server, grouped_advantages, load_checkpoint, load_semantic,
    model_config, pack_history, policy_log_probs, prepare_online_targets, read_games, run_worker, save_checkpoint,
    split_own_games, trajectory_batch, turn_gae, worker_command,
)


@unittest.skipUnless(DEFAULT_DOTNET.is_file() and (EXP / "bin/Release/net10.0/Experiment.dll").is_file(),
                     "Requires the Release build of Experiment.dll and .NET")
def test_balanced_deck_schedule():
    args = SimpleNamespace(dotnet=DEFAULT_DOTNET, worker=EXP / "bin/Release/net10.0/Experiment.dll")
    result = run_worker(worker_command(args, "autostone-deck-schedule-verify"))
    assert result["passed"] is True
    assert result["ordered_pairs_51"] == 51 * 50
    assert result["ordered_pairs_52"] == 52 * 51
    assert result["uniform_validation"] and result["seed_firewall"]


@unittest.skipUnless(DEFAULT_DOTNET.is_file() and (EXP / "bin/Release/net10.0/Experiment.dll").is_file(),
                     "Requires the Release build of Experiment.dll and .NET")
def test_fair_label_paired_jsonl():
    args = SimpleNamespace(dotnet=DEFAULT_DOTNET, worker=EXP / "bin/Release/net10.0/Experiment.dll")
    with TemporaryDirectory() as directory:
        output = Path(directory) / "labels.jsonl"

        def label(mode, seeds):
            command = worker_command(args, "autostone-fair-label", label_mode=mode, seed_list=seeds,
                                     fixture=1, seat=1, out=output)
            summary = run_worker(command)
            assert summary["roots"] == 1 and summary["v5_hits"] == 0
            return json.loads(output.read_text(encoding="utf-8-sig"))

        with unittest.TestCase().assertRaisesRegex(RuntimeError, "allow_locked_test_seeds"):
            label("siblings", "6880000,7000000")
        assert not output.exists()
        a = label("siblings", "6880000")
        b = label("first_action", "6880000")
        assert a["root_state"] == b["root_state"] and a["seed"] == b["seed"] == 6880000
        assert a["world_digests"] == b["world_digests"] and a["world_seeds"] == b["world_seeds"]
        assert len(set(a["world_digests"] + [a["proposal_digest"]])) == 3
        assert b["a0_action"] == a["candidates"][0]["first_action"] != b["a1_action"]
        assert 0 < b["a1_prob"] == b["inclusion_prob"] <= 1
        assert 2 <= len(a["candidates"]) == len({tuple(c["action_steps"]) for c in a["candidates"]}) <= 4
        for candidate in a["candidates"]:
            assert 0 < candidate["inclusion_prob"] <= 1 and candidate["delta_events"]
            if candidate["first_action"]["action_type"] == END_TURN:
                assert candidate["endpoint_state"]["own_deck"] == a["root_state"]["own_deck"]
        for outcomes in [b["outcomes0"], b["outcomes1"], *(c["outcomes"] for c in a["candidates"])]:
            assert len(outcomes) == 2 and set(outcomes) <= {0.0, 0.5, 1.0}


@unittest.skipUnless(DEFAULT_DOTNET.is_file() and (EXP / "bin/Release/net10.0/Experiment.dll").is_file(),
                     "Requires the Release build of Experiment.dll and .NET")
def test_fair_label_skips_private_discover_and_continues_same_game(tmp_path):
    args = SimpleNamespace(dotnet=DEFAULT_DOTNET, worker=EXP / "bin/Release/net10.0/Experiment.dll")
    output = tmp_path / "fair_warm.jsonl"
    # With the mock evaluator this continuation hits private residence at step 4.
    summary = run_worker(worker_command(
        args, "autostone-fair-label", fixture=1, deck_schedule="balanced", decks="standard-decks-v3722.json",
        first=6889000, seeds=1, seat=2, rollout_k=16, cont_temp=1.5, n_worlds=2, async_batch=1, out=output))
    assert summary["skipped_fair_view"] == 1 and summary["roots"] == 1
    assert summary["errors"] == summary["v5_hits"] == 0
    row = json.loads(output.read_text(encoding="utf-8-sig"))
    assert (row["seed"], row["seat"]) == (6889000, 2) and row["step_index"] > 4
    assert len(row["world_seeds"]) == len(row["world_digests"]) == 2
    assert len(row["candidates"]) >= 2
    for candidate in row["candidates"]:
        assert len(candidate["outcomes"]) == 2 and set(candidate["outcomes"]) <= {0.0, 0.5, 1.0}


def unit_test(game, model, vocab, device):
    args = SimpleNamespace(in_turn_vf_weight=0.25, turn0_weight=1.5)
    inputs, targets = trajectory_batch([game], vocab, device, args, privileged=True)
    batch, history, histories, cursors = inputs
    row = int(targets["policy_rows"][0])
    first_seat = game["Steps"][0]["Seat"]
    assert cursors[0] == sum(e["EventType"] == 12 for e in game[f"EventsSeat{first_seat}"])
    assert batch["tok_attrs"].shape[-1] == 44
    assert batch["dense"].shape[-1] == 128
    assert batch["tok_comp_ids"].shape[-1] == batch["tok_comp_roles"].shape[-1] == 6
    for target_index, step_index in enumerate(targets["delta_rows"].tolist()):
        step = game["Steps"][step_index]
        event = game[f"EventsSeat{step['Seat']}"][step["EventCursor"]]
        assert targets["delta_chosen"][target_index].item() == step["ChosenIdx"]
        torch.testing.assert_close(targets["delta6"][target_index], targets["delta6"].new_tensor(event["Delta6"]))
    assert len(targets["delta_rows"]) == len(game["Steps"])
    seat_history = int(histories[row]) + 1
    events = game[f"EventsSeat{seat_history}"][:int(cursors[row])]
    prefix = pack_history([encode_events(events, vocab)], device)
    one_row = {key: value[row:row + 1] for key, value in batch.items()}
    model.eval()
    with torch.no_grad():
        full = model.forward_game_trajectory(*inputs, privileged=True, return_aux=True)
        single = model(one_row | prefix)
        assert "pred_delta6" not in single
        for key in single:
            torch.testing.assert_close(single[key][0], full[key][row], rtol=1e-4, atol=1e-5)
        corrupted = {key: value.clone() for key, value in history.items()}
        corrupted["ev_delta"][seat_history - 1, int(cursors[row]):] += 2.0
        future = model.forward_game_trajectory(batch, corrupted, histories, cursors, return_aux=True)
        for key in ("policy_logits", "value_logit", "pred_delta6"):
            torch.testing.assert_close(future[key][row], full[key][row])
        hidden = {**one_row, "priv_hand": torch.zeros_like(one_row["priv_hand"])}
        torch.testing.assert_close(model(hidden | prefix)["value_logit"], single["value_logit"])

        width = model.config.max_events
        assert width == 256
        late_cursor = width + 5
        event_pool = game[f"EventsSeat{seat_history}"]
        long_events = (event_pool * (1 + (late_cursor + 5) // len(event_pool)))[:late_cursor + 5]
        long_history = pack_history([encode_events(long_events, vocab)], device)
        trailing = pack_history([encode_events(long_events[late_cursor - width:late_cursor], vocab)], device)
        late_prefix = pack_history([encode_events(long_events[:late_cursor], vocab)], device)
        late_rows = torch.zeros_like(histories[:2])
        late_cursors = late_rows + late_cursor
        two_rows = {key: value.expand(2, *value.shape[1:]) for key, value in one_row.items()}
        late = model.forward_game_trajectory(two_rows, long_history, late_rows, late_cursors)
        expected = model(one_row | trailing)
        for key, value in expected.items():
            torch.testing.assert_close(late[key], value.expand_as(late[key]), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(model(one_row | late_prefix)[key], value)

        src, tgt = list(vocab)[:2]
        event = dict(Turn=1, TurnStep=1, EventType=2, IsOwn=True, TargetSide=4, Delta6=[0.0] * 6)
        swapped = [encode_events([dict(event, SourceCardId=a, TargetCardId=b)], vocab)
                   for a, b in ((src, tgt), (tgt, src))]
        event_tokens = model.encode_history(pack_history(swapped, device))[:, 1:]
        assert event_tokens.shape[1] == 1 and not torch.allclose(event_tokens[0], event_tokens[1])

    model.train()
    output = model.forward_game_trajectory(*inputs, privileged=True, return_aux=True)
    chosen = output["policy_logits"][targets["policy_rows"], targets["chosen"]]
    loss = chosen.square().mean() + output["value_logit"].square().mean()
    loss = loss + output["priv_value_logit"][targets["private_rows"]].square().mean()
    loss = loss + delta_aux_loss(output, targets)
    loss.backward()
    for name in ("history_blocks", "plan_tokens", "slot_emb", "card_delta", "sem_proj", "priv_critic",
                 "ev_src_proj", "ev_tgt_proj", "delta_head"):
        grads = [p.grad for k, p in model.named_parameters() if k.startswith(name) and p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads) and any(g.abs().max() > 0 for g in grads), name
    model.zero_grad(set_to_none=True)

    model.eval()
    baseline = one_row | prefix | {
        key: torch.zeros_like(one_row[key]) for key in ("tok_comp_ids", "tok_comp_roles")
    }
    ids = baseline["tok_comp_ids"].clone()
    roles = baseline["tok_comp_roles"].clone()
    abilities = [vocab[card] for card in ("BE_013t1", "BE_013t2")]
    ids[0, 0, :len(abilities)] = ids.new_tensor(abilities)
    roles[0, 0, :len(abilities)] = 3
    composed = baseline | {"tok_comp_ids": ids, "tok_comp_roles": roles}
    tokens = []
    with model.tok_proj.register_forward_hook(lambda module, inputs, output: tokens.append(output)):
        with torch.no_grad():
            without = model(baseline)
            base_tokens = tokens[0]
            tokens.clear()
            omitted = model({
                key: value for key, value in baseline.items() if not key.startswith("tok_comp_")
            })
            torch.testing.assert_close(base_tokens, tokens[0], rtol=0, atol=0)
            torch.testing.assert_close(without, omitted, rtol=0, atol=0)
        tokens.clear()
        with_components = model(composed)
    assert not torch.allclose(base_tokens[:, 0], tokens[0][:, 0])
    torch.testing.assert_close(base_tokens[:, 1:], tokens[0][:, 1:], rtol=0, atol=0)
    for key in ("value_logit", "policy_logits"):
        assert not torch.allclose(without[key], with_components[key]), key
    (with_components["value_logit"].sum() +
     with_components["policy_logits"][baseline["act_mask"]].sum()).backward()
    for name, grad in (("comp_proj", model.comp_proj.weight.grad),
                       ("comp_role_emb", model.comp_role_emb.weight.grad[3]),
                       ("sem_proj", model.sem_proj.weight.grad),
                       ("card_delta", model.card_delta.weight.grad[abilities])):
        assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0, name
    assert not model.sem_emb.requires_grad and model.sem_emb.grad is None
    assert model.embed_card(ids.new_zeros(1)).count_nonzero() == 0
    model.zero_grad(set_to_none=True)

    group = [dict(Seed=0, Seat=1, Winner=1), dict(Seed=0, Seat=1, Winner=2)]
    adv, std = grouped_advantages(group, 2)
    np.testing.assert_array_equal(adv, [1, -1])
    assert std == [0.5]
    steps = [dict(Actions=[dict(ActionType=0)], ChosenIdx=0),
             dict(Actions=[dict(ActionType=END_TURN)], ChosenIdx=0, PbrsEotValue=0.7),
             dict(Actions=[dict(ActionType=0)], ChosenIdx=0)]
    np.testing.assert_allclose(turn_gae(steps, [0, 0, 0], 1, 0.8, 0), [0.8, 0.8, 1])
    np.testing.assert_allclose(turn_gae(steps, [0, 0, 0], 1, 1.0, 0.2),
                               [1, 1, 1 - 0.2 / (1 + math.exp(-0.7))])
    recorded = [dict(steps[0], Seat=1, OldLogProb=-0.5), dict(steps[0], Seat=2, OldLogProb=0.0),
                dict(steps[0], Seat=2)]
    rollout = dict(Seat=1, Winner=1, Steps=recorded)
    rows = dict(outcome=torch.tensor([1.0, 0.0, 0.0], device=device),
                step_rows=[(i, 0, i) for i in range(3)])
    online_args = SimpleNamespace(lam_turn=0.8, td_weight=0.5, gae_weight=0.0, pbrs_coef=0.0, device=device)
    _, adv = prepare_online_targets([rollout], rows, online_args, [1.0], {})
    torch.testing.assert_close(adv, adv.new_tensor([1, -1, 0]))
    print(f"Trajectory gradient and causality checks passed ({sum(p.numel() for p in model.parameters()):,} parameters)",
          flush=True)


def check_legacy_checkpoint():
    with TemporaryDirectory() as directory:
        for arch in (1, 2):
            settings = dict(arch_version=arch, emb_dim=128, d_model=192, n_heads=6, ffn_dim=768,
                            policy_hidden=192, value_hidden=128)
            model = AutoStoneNet(2, model_config(settings))
            if arch == 1:
                del settings["arch_version"]
            path = Path(directory) / f"legacy-{arch}.pt"
            torch.save(dict(config=settings, vocab={"card": 1}, state_dict=model.state_dict()), path)
            restored, vocab = load_checkpoint(path, "cpu")
            assert vocab == {"card": 1}
            assert restored.config.arch_version == arch and (restored.delta_head is None) == (arch == 1)
            assert restored.config.sem_dim == 128
            torch.testing.assert_close(restored.state_dict(), model.state_dict())


def check_sharded_reader():
    with TemporaryDirectory() as directory:
        path = Path(directory)
        try:
            list(read_games([path]))
        except ValueError as error:
            assert "No game records" in str(error)
        else:
            raise AssertionError("Empty game directory accepted")
        (path / "part.jsonl").write_text('{"Winner": 0, "Seed": 3}\n', encoding="utf-8")
        assert [g["Seed"] for g in read_games([path])] == [3]
        (path / "shard-02.jsonl").write_text('{"Winner": 2, "Seed": 2}\n', encoding="utf-8")
        (path / "shard-01.jsonl").write_text('{"Winner": 1, "Seed": 1}\n', encoding="utf-8")
        assert [g["Seed"] for g in read_games([path])] == [1, 2]
        (path / "games.jsonl").write_text('{"Winner": 0, "Seed": 0}\n', encoding="utf-8")
        assert [g["Seed"] for g in read_games([path])] == [0]


def check_eot(games):
    for game in games:
        passes = {seat: [] for seat in (1, 2)}
        first = game["Steps"][0]
        assert first["EventCursor"] == sum(e["EventType"] == 12 for e in game[f"EventsSeat{first['Seat']}"])
        start = []
        for seat in passes:
            events = game[f"EventsSeat{seat}"]
            reveals = [e for e in events if e["EventType"] == 12]
            assert all(1 <= event["EventType"] <= 12 for event in events)
            assert events[:len(reveals)] == reveals
            assert all(e["Turn"] == 0 and e["SourceCardId"] for e in reveals)
            start.append([(e["SourceCardId"], e["IsOwn"] == (seat == 1)) for e in reveals])
        assert start[0] == start[1]
        for step in game["Steps"]:
            seat, cursor = step["Seat"], step["EventCursor"]
            action, chosen = step["Actions"], step["ChosenIdx"]
            event = game[f"EventsSeat{seat}"][cursor]
            assert cursor >= 0 and event["IsOwn"] and event["Turn"] == step["Turn"]
            assert event["EventType"] == action[chosen]["ActionType"] + 1
            if "SoftProbs" in step:
                assert np.argmax(step["SoftProbs"]) == chosen
            if event["EventType"] == END_TURN + 1:
                passes[seat].append(cursor)
        assert game["EotSamples"]
        for sample in game["EotSamples"]:
            seat, cursor = sample["Seat"], sample["EventCursor"]
            events = game[f"EventsSeat{seat}"]
            assert 0 < cursor <= len(events)
            assert cursor - 1 in passes[seat]


@torch.inference_mode()
def check_rollout_policy(game, model, vocab, args):
    inputs, targets = trajectory_batch([game], vocab, args.device,
                                       SimpleNamespace(in_turn_vf_weight=0.25, turn0_weight=1.5))
    with torch.autocast(args.device, dtype=torch.bfloat16):
        output = model.forward_game_trajectory(*inputs)
    rows = targets["policy_rows"]
    logp = policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
    recorded = logp.new_tensor([game["Steps"][i]["OldLogProb"] for i in rows.tolist()])
    torch.testing.assert_close(logp.gather(1, targets["chosen"][:, None]).squeeze(1), recorded,
                               atol=0.02, rtol=0)


def binary_probe(port, bf16):
    empty_state = bytes(128 * 4 + 4 * 4)
    token = struct.pack("<iBB44f6i6B", 1, 4, 0, *([0] * 44), 2, 3, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0)
    token_state = bytes(128 * 4 + 2 * 4) + struct.pack("<i", 1) + token
    events = 256
    full_state = (token_state + struct.pack("<i", events) + struct.pack("<i", 1) + bytes((events * 2 - 1) * 4)
                  + bytes((12, 1, 0, 0, 0)) + bytes((events - 1) * 5) + bytes(events * 24))
    one_action = struct.pack("<i5h2i4f", 1, END_TURN, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0)
    step = struct.pack("<BBH", 1, 0, 0) + empty_state + one_action
    full_step = struct.pack("<BBH", 1, 0, 0) + full_state + one_action
    count = 131  # Exercise a single C#-style request split across two GPU micro-batches.
    values = struct.pack("<BBH", 2, 0, count) + empty_state * count
    step_batch = struct.pack("<BBH", 3, 0, count) + (step[4:] + full_step[4:]) * (count // 2) + step[4:]
    atol = 1e-2 if bf16 else 1e-5
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock, sock.makefile("rb") as stream:
        sock.sendall(frame(step) + frame(full_step) + frame(values) + frame(step_batch))
        status, value, width, policy = struct.unpack("<Bfif", read_frame(stream))
        assert status == 0 and width == 1 and math.isfinite(value) and math.isfinite(policy)
        status, full_value, width, full_policy = struct.unpack("<Bfif", read_frame(stream))
        assert status == 0 and width == 1 and math.isfinite(full_value) and math.isfinite(full_policy)
        payload = read_frame(stream)
        assert struct.unpack_from("<Bi", payload) == (0, count)
        np.testing.assert_allclose(np.frombuffer(payload, dtype="<f4", offset=5), value, atol=atol, rtol=0)
        payload = read_frame(stream)
        assert struct.unpack_from("<Bi", payload) == (0, count)
        assert len(payload) == 5 + count * 12
        for i, (batch_value, width, batch_policy) in enumerate(struct.iter_unpack("<fif", payload[5:])):
            assert width == 1
            expected = (full_value, full_policy) if i % 2 else (value, policy)
            np.testing.assert_allclose((batch_value, batch_policy), expected, atol=atol, rtol=0)


def check_m2_targets():
    logits = torch.tensor([[0.0, 0.0, 0.0, 15.0]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False]])
    q = torch.tensor([[12.0, 0.0, -12.0, 12.0]])
    visits = torch.tensor([[4, 2, 0, 100]])
    root = torch.tensor([-12.0])
    target = completed_q_target(logits, mask, q, visits, root)
    prior = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    assert target[0, 0] > prior[0, 0] and target[0, 3] == 0
    assert not target.requires_grad and target.dtype == torch.float32
    torch.testing.assert_close(target.sum(-1), torch.ones(1))
    q_prob = q.sigmoid()[0]
    v_mix = (root.sigmoid()[0] + 6 * (q_prob[0] + q_prob[1]) / 2) / 7
    expected = (7 * torch.stack((q_prob[0], q_prob[1], v_mix))).softmax(0)
    torch.testing.assert_close(target[0, :3], expected)
    torch.testing.assert_close(completed_q_target(logits, mask, q, visits * 0, root), prior)

    early = dict(Seat=1, Turn=3, EventCursor=7)
    late = dict(Seat=1, Turn=3, EventCursor=8)
    other = dict(Seat=2, Turn=2, EventCursor=5)
    game = dict(Winner=1, EotSamples=[late, other, early])
    targets = dict(outcome=torch.tensor([1.0, 0.0, 1.0, 1.0]), step_rows=[],
                   eot_rows=[(row, 0, row) for row in range(3)])
    args = SimpleNamespace(mode="exit", td_weight=0.5, lam_turn=0.8, device="cpu")
    old_logits = torch.logit(torch.tensor([0.25, 0.6, 0.1, 0.45]))
    fair, _ = prepare_online_targets([game], targets, args, [], {}, old_logits)
    torch.testing.assert_close(fair, torch.tensor([1.0, 0.0, 0.925, 1.0]))

    games = [dict(Seed=seed, EotSamples=[early]) for seed in range(20)]
    train, val = split_own_games(games)
    assert len(train) == 18 and [game["Seed"] for game in val] == [0, 10]
    assert split_own_games(games[:2]) == (games[:2], [])
    games[0]["EotSamples"] = games[10]["EotSamples"] = []
    assert split_own_games(games) == (games, [])


def check_search_targets(games):
    searched = [step for game in games for step in game["Steps"] if "SearchQ" in step]
    assert searched
    for step in searched:
        actions = len(step["Actions"])
        visits = step["SearchVisits"]
        assert len(step["SearchQ"]) == len(visits) == actions > 1
        assert all(math.isfinite(q) and -12 <= q <= 12 for q in step["SearchQ"])
        assert math.isfinite(step["RootValueLogit"])
        # Failed or truncated simulations do not count as visits.
        assert all(n >= 0 for n in visits) and sum(visits) <= 8
        if sum(visits):
            assert step["OldLogProb"] == 0 and visits[step["ChosenIdx"]] > 0
        fallback = min(12, max(-12, step["RootValueLogit"]))
        assert all(q == fallback for q, n in zip(step["SearchQ"], visits) if not n)


def check_milestones(args, checkpoint):
    plan = run_worker(worker_command(args, "autostone-plan-verify"))
    assert plan == dict(strict_plan_key=True, cache_indexing=True)
    with gpu_server(args, checkpoint) as port:
        model = f"gpu:127.0.0.1:{port}/0"
        regression = []
        for seed in (6800034, 6800024):
            path = args.out / f"overflow-{seed}.jsonl"
            stats = run_worker(worker_command(args, "autostone-duel", first=seed, seeds=1, workers=2,
                                              model=model, search_mode="legacy", rollout_k=8, out=path), timeout=600)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert stats["errors"] == 0 and stats["valid"] == 2, stats
            assert {(r["Seed"], r["Seat"]) for r in rows if r["Winner"] >= 0} == {(seed, 1), (seed, 2)}
            regression.append(stats)
        duel = run_worker(worker_command(args, "autostone-duel", first=6800000, seeds=1, workers=2,
                                        model=model, rollout_k=8, plan_reuse=1, out=args.out / "reuse.jsonl"), timeout=600)
        assert duel["errors"] == 0 and duel["planReuseHits"] > 0, duel
        corpus = args.out / "combo.jsonl"
        probe = run_worker(worker_command(args, "autostone-combo-probe", first=6950000, seeds=2, workers=4,
                                         model=model, target_states=2, unistone=args.expert_unistone, out=corpus), timeout=600)
        assert probe["errors"] == 0 and probe["states"] > 0, probe
        replay = run_worker(worker_command(args, "autostone-combo-eval", **{"in": corpus}, model=model, workers=2,
                                          rollout_k=8, out=args.out / "combo-summary.json"), timeout=600)
        assert replay["replayed_ok"] == replay["states"] == probe["states"], replay
    return dict(overflow=regression, plan=plan, duel=duel, combo_probe=probe, combo_eval=replay)


def run_trainer(mode, *argv):
    subprocess.run([sys.executable, "-u", str(EXP / "train_autostone.py"), mode, *map(str, argv)],
                   cwd=EXP, check=True, timeout=1800)


def finite_metrics(metrics):
    assert all(math.isfinite(value) for value in metrics.values() if isinstance(value, (float, int))), metrics


def check_state_features(games, vocab):
    effects = Counter()
    components = 0
    for game in games:
        for sample in game["Steps"] + game["EotSamples"] + game["Turn0Samples"]:
            state = sample["State"]
            assert len(state["Dense128"]) == 128 and np.isfinite(state["Dense128"]).all()
            for token in state["Tokens"]:
                assert len(token["Attrs"]) == 44 and np.isfinite(token["Attrs"]).all()
                roles, ids = token.get("CompRoles", ()), token.get("CompIds", ())
                assert len(roles) == len(ids) <= 6 and len(set(zip(roles, ids))) == len(ids)
                assert all(1 <= role < 8 for role in roles) and all(ids)
                if token["Zone"] in (2, 5, 7):
                    assert 5 not in roles
                components += len(ids)
                if token["Zone"] in (6, 7):
                    assert 0 <= token["Slot"] < 24
                    effects[token["CardId"]] += 1
    unknown = {card: count for card, count in effects.items() if vocab.get(card, 0) == 0}
    assert effects and not unknown, unknown
    assert components > 0
    assert any(e["EventType"] == 12 for game in games for e in game["EventsSeat1"])
    print(f"Expert coverage: {sum(effects.values())} effect tokens, 0 unknown; {components} components.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXP / "runs/autostone-v8-3-smoke")
    parser.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--milestone-ckpt", type=Path, default=EXP / "runs/v82-bc-m1/best.pt")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--expert-unistone", default="runs/v63-unistone-g4/unistone-s0.json")
    parser.add_argument("--reuse-expert", action="store_true")
    parser.add_argument("--verify-exit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--m2-unit-only", action="store_true")
    args = parser.parse_args()
    check_m2_targets()
    if args.m2_unit_only:
        print("AutoStone M2 unit checks passed.", flush=True)
        return
    args.out = args.out.resolve()
    args.worker = args.worker.resolve()
    args.embeddings = args.embeddings.resolve()
    args.device, args.bf16, args.compile, args.port = "cuda", True, False, 0
    torch.set_num_threads(2)
    torch.manual_seed(17)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    check_sharded_reader()
    check_legacy_checkpoint()
    expert_path = args.out / "expert/games.jsonl"
    if not args.reuse_expert:
        stats = run_worker(worker_command(args, "autostone-expert-collect", first=6800000, seeds=5,
                                          workers=5, unistone=args.expert_unistone, out=expert_path))
        assert stats["games"] == 10 and stats["errors"] == 0, stats
    expert = list(read_games([expert_path]))
    assert len(expert) == 10
    check_eot(expert)
    vocab, vectors = load_semantic(args.embeddings)
    check_state_features(expert, vocab)
    model = AutoStoneNet(len(vocab) + 1, AutoConfig(sem_dim=vectors.shape[1]), semantic=vectors).to(args.device)
    unit_test(expert[0], model, vocab, args.device)
    fresh = args.out / "fresh.pt"
    save_checkpoint(fresh, model, vocab)
    del model
    torch.cuda.empty_cache()

    results = []
    with gpu_server(args, fresh) as port:
        assert control_rpc(port, "vocab", slot=0) == dict(
            vocab=vocab, arch_version=3, dense_dim=128, tok_attr_dim=44, max_comp=6)
        binary_probe(port, args.bf16)
        control_rpc(port, "stats", reset=True)
        for k in (1, 8):
            path = args.out / f"rpc-k{k}.jsonl"
            started = perf_counter()
            mull_options = {} if k == 1 else dict(mull_draws=2, search_mode="gumbel", gumbel_m=4, lethal_k=0)
            stats = run_worker(worker_command(args, "autostone-rollout", first=6800001, seeds=2, workers=4,
                                              group_k=1, rollout_k=k, model=f"gpu:127.0.0.1:{port}/0",
                                              opp_model="self", out=path, **mull_options), timeout=600)
            seconds = perf_counter() - started
            games = list(read_games([path]))
            assert stats["games"] == 4 and stats["errors"] == 0 and len(games) == 4, stats
            check_eot(games)
            assert stats["mull_draws"] == (4 if k == 1 else 2)
            assert stats["max_distinct_search_roots"] == (0 if k == 1 else 4), stats
            if k == 1:
                restored, _ = load_checkpoint(fresh, args.device)
                assert restored.config.arch_version == 3
                check_rollout_policy(games[0], restored.eval(), vocab, args)
                del restored
            else:
                check_search_targets(games)
            rpc = control_rpc(port, "stats", reset=True)
            assert rpc["1"]["calls"] > 1 and rpc["2"]["calls"] > 1
            if k == 8:
                assert rpc["3"]["calls"] > 1
            measurement = dict(rollout_k=k, games_per_sec=len(games) / seconds, seconds=seconds,
                               step_rows_per_sec=stats["steps"] / seconds, **stats, rpc=rpc)
            print(json.dumps(measurement), flush=True)
            results.append(measurement)

    bc_dir = args.out / "bc"
    run_trainer("bc", "--expert-dirs", expert_path.parent, "--out", bc_dir, "--epochs", 2, "--bf16",
                "--embeddings", args.embeddings)
    summary = json.loads((bc_dir / "bc-summary.json").read_text())
    assert summary["train_games"] == 8 and summary["val_games"] == 2
    assert len(summary["epochs"]) == 2
    for epoch in summary["epochs"]:
        finite_metrics(epoch)
        assert 0 <= epoch["val_top1"] <= epoch["val_top3"] <= 1
        assert 0 <= epoch["val_eot_auc"] <= 1
        assert epoch["val_eot_vf"] > 0 and epoch["val_ce"] > 0
        assert epoch["train_delta_loss"] > 0
    assert summary["joint_score"] == min(epoch["joint_score"] for epoch in summary["epochs"])

    grpo_dir = args.out / "grpo"
    run_trainer("grpo", "--init", bc_dir / "best.pt", "--out", grpo_dir, "--iterations", 1,
                "--update-epochs", 1, "--rollout-seeds", 2, "--group-k", 2, "--bf16",
                "--omniscient-critic", "--pbrs-coef", 0.1, "--pbrs-unistone", args.expert_unistone,
                "--bc-aux-weight", 0.05, "--bc-aux-dirs", expert_path.parent,
                "--dotnet", args.dotnet, "--worker", args.worker, "--seed", 1)
    report = json.loads((grpo_dir / "grpo-log.jsonl").read_text())
    finite_metrics(report)
    assert report["games"] == 8 and report["paired_groups"] == 4
    assert report["games_vs_pool"] == report["games_vs_self"] == 4
    assert min(report[key] for key in ("entropy", "priv_vf_loss", "vf_loss", "bc_aux_loss")) > 0
    rollouts = list(read_games(grpo_dir.glob("rollout-*.jsonl")))
    assert set(Counter((g["Seed"], g["Seat"]) for g in rollouts).values()) == {2}
    assert all(any("PbrsEotValue" in step for step in game["Steps"]) for game in rollouts)
    eligible = sum(step.get("OldLogProb") is not None and len(step["Actions"]) >= 2
                   for game in rollouts for step in game["Steps"])
    assert any(step.get("OldLogProb") is not None and step["Seat"] != game["Seat"] and len(step["Actions"]) >= 2
               for game in rollouts for step in game["Steps"])
    assert report["policy_steps"] * (len(rollouts) // 2) == eligible
    checkpoint = args.milestone_ckpt if args.milestone_ckpt.is_file() else bc_dir / "best.pt"
    output = dict(rpc=results, bc=summary, grpo=report, milestones=check_milestones(args, checkpoint))

    if args.verify_exit:
        output["exit"] = check_m2_exit(args, bc_dir / "best.pt")

    (args.out / "smoke-summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("AutoStone V8.3 smoke checks passed.", flush=True)


def check_m2_exit(args, initial):
    exit_dir = args.out / "exit"
    run_trainer("exit", "--init", initial, "--out", exit_dir, "--iterations", 2,
                "--update-epochs", 2, "--rollout-seeds", 1, "--pool-weight", 0, "--bf16",
                "--search-mode", "gumbel", "--rollout-k", 8, "--gumbel-m", 4,
                "--anchor-mode", "decay", "--kl-bc-zero-iter", 2, "--eot-vf-weight", 2.5,
                "--replay-rounds", 1, "--dotnet", args.dotnet, "--worker", args.worker)
    reports = [json.loads(line) for line in (exit_dir / "exit-log.jsonl").read_text().splitlines()]
    assert len(reports) == 2
    assert reports[0]["kl_bc_weight"] == 0.01 and reports[0]["kl_bc"] > 0
    assert reports[1]["kl_bc_weight"] == 0.0
    previous = torch.load(initial, map_location="cpu", weights_only=True)["state_dict"]
    for iteration, report in enumerate(reports, 1):
        finite_metrics(report)
        assert report["games"] == report["train_games"] == 2
        assert report["val_games"] == 0 and report["pre_val_eot_vf"] is None
        assert report["replay_games"] == iteration - 1
        assert min(report[key] for key in ("policy_steps", "kl_self", "target_kl", "vf_loss")) > 0
        games = list(read_games(sorted(exit_dir.glob(f"rollout-{iteration:04d}-*.jsonl"))))
        searched = [[step for step in game["Steps"] if sum(step.get("SearchVisits", [])) > 0] for game in games]
        assert all(searched)
        assert 0 < sum(len(steps) for steps in searched) <= report["search_policy_steps"]
        losing = sum(step["Seat"] != game["Winner"] and game["Winner"] != 0
                     for game, steps in zip(games, searched) for step in steps)
        assert 0 < losing <= report["search_policy_losing_steps"]
        if iteration == 1:
            assert report["search_policy_steps"] == sum(map(len, searched))
            assert report["search_policy_losing_steps"] == losing
        state = torch.load(exit_dir / f"iter-{iteration:04d}.pt", map_location="cpu",
                           weights_only=True)["state_dict"]
        for head in ("pol_head2.", "value_head."):
            assert any(not torch.equal(value, previous[name]) for name, value in state.items()
                       if name.startswith(head)), head
        previous = state
    return reports


if __name__ == "__main__":
    main()


