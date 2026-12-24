"""Focused CPU checks for experiment B's pairing, losses and reproducibility."""

from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest
import torch
import torch.nn.functional as F

from exp.v62.gpu_server import V622Model, load_v62
from . import collect_multiworld_train as collector, train_joint_b as joint, train_value_a
from .common import load_pt
from .test_dual_mw import make_row
from .test_multiworld_train import make_tokenizer
from .test_value_lab import tiny_model


def test_rank_loss():
    diff = torch.tensor([2., 1., -4.], requires_grad=True)
    pa, pb = torch.tensor([.75, .25, .5]), torch.tensor([.25, 1., .5])
    terms, weights = joint.rank_terms(diff, pa, pb)
    torch.testing.assert_close(weights, torch.tensor([.5, .75, 0.]))
    expected = (.5 * F.softplus(torch.tensor(-2.)) + .75 * F.softplus(torch.tensor(1.))) / 1.25
    loss = terms.sum() / weights.sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert diff.grad[0] < 0 and diff.grad[1] > 0 and diff.grad[2] == 0


def test_seed_split():
    seeds = torch.tensor([7, 1, 3, 4, 2, 7, 1, 5, 4, 6, 8, 9, 10])
    train, val = joint.seed_split(seeds)
    assert (train, val) == joint.seed_split(seeds)
    assert len(set(seeds[val].tolist())) == 2
    assert not set(seeds[train].tolist()) & set(seeds[val].tolist())
    assert sorted(train + val) == list(range(len(seeds)))
    with pytest.raises(ValueError, match="two distinct seeds"):
        joint.seed_split(torch.tensor([7, 7]))


def test_joint_training_and_alignment(tmp_path):
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        cards, template = make_row()
        tokenizer = make_tokenizer(tmp_path, cards)
        rows = []
        for i in range(12):
            row = deepcopy(template)
            row.update(PairId=f"pair-{i:02d}", Seed=9000000 + i // 2)
            row["EotStateB"]["Dense128"][0] = .5
            row["Replicates"] = [dict(W=w, OwnWinA=float(w < (4 + i % 3 * 4)),
                                      OwnWinB=float(w < 8), ErrorA=None, ErrorB=None)
                                 for w in range(16)]
            rows.append(row)
        rows.append(dict(deepcopy(rows[0]), PairId="value-only", DivValid=False))
        src, pp, vp = (tmp_path / name for name in ("raw.jsonl", "policy.pt", "value.pt"))
        src.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        collector.main(["pack-dual", "--inputs", str(src), "--tokenizer", str(tokenizer),
                        "--max-events", "8", "--max-worlds", "16", "--out-value-pt", str(vp),
                        "--out-policy-pt", str(pp)])
        policy, value = load_pt(pp), load_pt(vp)
        n = len(value["pair_ids"])
        reverse = list(reversed(range(n)))
        shuffled = {k: v[reverse] if isinstance(v, torch.Tensor) and len(v) == n else
                    [v[i] for i in reverse] if isinstance(v, list) and len(v) == n else v
                    for k, v in value.items()}
        shuffled_path = tmp_path / "value_shuffled.pt"
        torch.save(shuffled, shuffled_path)
        data, dropped = joint.align_pairs(policy, shuffled)
        assert dropped == 1 and data["pair_ids"] == policy["pair_ids"]
        for key in ("seeds", "p_a", "p_b", "n_worlds"):
            torch.testing.assert_close(data[key], policy[key].to(data[key].dtype))
        for key, replacement in (("p_a", .123), ("p_b", .123), ("seeds", 5), ("n_worlds", 15)):
            broken = deepcopy(value)
            broken[key][0] = replacement
            with pytest.raises(ValueError, match=key):
                joint.align_pairs(policy, broken)
        broken = deepcopy(value)
        broken["pair_ids"][0] = "missing"
        with pytest.raises(ValueError, match="Missing value pair_ids"):
            joint.align_pairs(policy, broken)
        broken["pair_ids"][0] = broken["pair_ids"][1]
        with pytest.raises(ValueError, match="Duplicate value pair_ids"):
            joint.align_pairs(policy, broken)
        broken_policy = deepcopy(policy)
        broken_policy["world_wins_a"][0, 0] = .5
        with pytest.raises(ValueError, match="World outcomes"):
            joint.align_pairs(broken_policy, value)

        torch.manual_seed(32)
        cfg = replace(tiny_model().config, n_game_layers=10, vocab_size=272, max_seq_len=1024,
                      canonical_hand_slot=False, dueling_advantage=True)
        model = V622Model(cfg)
        initial = tmp_path / "init.pt"
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                        tokenizer_path=str(tokenizer)), initial)
        base = ["--init-ckpt", str(initial), "--tokenizer", str(tokenizer), "--policy-pt", str(pp), "--device", "cpu"]
        out1, out2 = tmp_path / "run1", tmp_path / "run2"
        first = joint.main(base + ["--value-pt", str(vp), "--out-dir", str(out1)])
        second = joint.main(base + ["--value-pt", str(shuffled_path), "--out-dir", str(out2)])
        assert first["split"] == second["split"]
        assert first["epochs"] == second["epochs"]
        assert first["matched_pairs"] == 12 and first["excluded_value_only_pairs"] == 1
        assert first["optimizer_updates"] == 6
        assert [r["epoch"] for r in first["epochs"]] == [0, 1, 2, 3]
        assert not set(first["split"]["train"]["seeds"]) & set(first["split"]["holdout"]["seeds"])
        initial_changes = first["epochs"][0]["parameter_changes"]
        assert all(g["changed"] == 0 for g in initial_changes.values())
        changes = first["epochs"][-1]["parameter_changes"]
        for key in ("backbone", "policy_head", "value_head", *(f"game_blocks.{i}" for i in range(10))):
            assert changes[key]["l2"] > 0 and changes[key]["changed"] > 0
        for key in ("reader", "q_head"):
            assert changes[key]["l2"] == 0 and changes[key]["changed"] == 0
        final, _ = load_v62(out1 / "final.pt", None)
        replay, _ = load_v62(out2 / "final.pt", None)
        for n, p in final.named_parameters():
            assert torch.equal(p, dict(replay.named_parameters())[n])
            if n.startswith(joint.FROZEN):
                assert torch.equal(p, dict(model.named_parameters())[n])
        assert json.loads((out1 / "summary.json").read_text()) == first
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            joint.main(base + ["--value-pt", str(vp), "--out-dir", str(out1)])

        def save_split(corpus, name, indices):
            count = len(corpus["pair_ids"])
            subset = {}
            for key, data in corpus.items():
                if torch.is_tensor(data) and data.ndim and len(data) == count:
                    data = data[indices]
                elif isinstance(data, list) and len(data) == count:
                    data = [data[i] for i in indices]
                subset[key] = data
            path = tmp_path / name
            torch.save(subset, path)
            return str(path)

        pol_train = save_split(policy, "policy_train.pt", list(range(8)))
        pol_val = save_split(policy, "policy_val.pt", list(range(8, 12)))
        val_train = save_split(value, "value_train.pt", list(range(8)))
        val_val = save_split(value, "value_val.pt", list(range(8, 12)))
        out_a = tmp_path / "run_a"
        run_a = train_value_a.main(base + [
            "--policy-pt", pol_train, "--value-pt", val_train, "--val-policy-pt", pol_val,
            "--val-value-pt", val_val, "--out-dir", str(out_a)])
        assert run_a["config"]["policy_weight"] == 0.0
        changes_a = run_a["epochs"][-1]["parameter_changes"]
        assert changes_a["policy_head"]["changed"] == 0
        assert changes_a["value_head"]["changed"] > 0
        assert "value_a_meta" in load_pt(out_a / "final.pt")
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)
