from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp.v62 import collect_v7_data as collector


def args(tmp_path, command="selfplay", *extra, first=9800000, seeds=3):
    return collector.parse_args([command, "--out-dir", str(tmp_path), "--device", "cpu", "--no-bf16",
                                 "--first", str(first), "--seeds", str(seeds), *extra])


def flags(cmd):
    return dict(arg.split("=", 1) for arg in cmd[3:])


@pytest.mark.parametrize("lo,hi", [(7120000, 7120999), (7993000, 7993999), (9100000, 9100999),
                                  (5400000, 5400999), (8700000, 8700999), (8050000, 8050999),
                                  (9600000, 9600999), (9700000, 9719999)])
@pytest.mark.parametrize("command", ["selfplay", "multiworld"])
def test_protected_seed_intervals_cannot_be_removed(tmp_path, command, lo, hi):
    for first, count in ((lo - 1, 2), (lo, 1), (hi, 1), (lo - 1, hi - lo + 3)):
        with pytest.raises(SystemExit):
            args(tmp_path, command, "--forbid-seeds", "", first=first, seeds=count)
    assert args(tmp_path, command, first=lo - 1, seeds=1).first == lo - 1
    assert args(tmp_path, command, first=hi + 1, seeds=1).first == hi + 1


def test_additional_ranges_and_engine_limits(tmp_path):
    with pytest.raises(SystemExit):
        args(tmp_path, "selfplay", "--forbid-seeds", "9800001")
    for first, count in ((-1, 1), (2**31 - 1, 2), (0, 2**30)):
        with pytest.raises(SystemExit):
            args(tmp_path, first=first, seeds=count)
    a = args(tmp_path)
    with pytest.raises(ValueError, match="overlaps protected interval"):
        collector.engine_command(a, collector.Shard(9700000, 1, True), [1234], tmp_path / "temp.jsonl")


@pytest.mark.parametrize("option,value", [("--record", "0"), ("--include-privileged", "1")])
def test_selfplay_rejects_recording_overrides(tmp_path, capsys, option, value):
    with pytest.raises(SystemExit) as exc:
        args(tmp_path, "selfplay", option, value)
    assert exc.value.code == 2
    assert f"unrecognized arguments: {option} {value}" in capsys.readouterr().err


def test_selfplay_commands_preserve_s8_and_actual_seeds(tmp_path):
    a = args(tmp_path, seeds=11)
    jobs = collector.shards(a)
    assert [(j.first, j.count, j.swap) for j in jobs] == [(9800000, 10, False), (9800010, 1, False)]
    assert a.eval2x and a.engine_dll.name == "Experiment.dll"
    server = collector.server_command(a)
    assert "--no-bf16" in server and server[server.index("--device") + 1] == "cpu"
    assert server[server.index("--v62-policy-weights0") + 1] == "0.45,0.35,0.2"
    assert server[server.index("--v62-value-weights0") + 1] == "0.4,0.3,0.3"
    assert server[server.index("--v62-value-mask-modes0") + 1] == "legacy,legacy,legacy"
    assert server[server.index("--v62-aux-autonet-policy-alpha0") + 1] == "0.15"
    assert "--v62-aux-autonet-turn00" in server and "--v62-ckpt1" not in server
    cmd = collector.engine_command(a, jobs[0], [1234], jobs[0].paths(a)[1])
    options = flags(cmd)
    assert cmd[2] == "autostone-rollout"
    assert options["model"] == "gpu:127.0.0.1:1234/0" and options["opp_model"] == "self"
    assert all(options[key] == value for key, value in collector.S8.items())
    assert options["mull_temp"] == "0.05" and float(options["temp"]) == 0
    assert options["record"] == "1" and options["include_privileged"] == "0"
    assert Path(options["out"]).name == "v7_sp_9800000_s0.partial.jsonl"

    a = args(tmp_path, "selfplay", "--dual-slot", "--cross-decks", "--rollout-k", "40",
             "--max-batch", "37", "--coalesce-ms", ".25", "--workers", "2")
    original, swapped = collector.shards(a)
    assert (original.first, original.count) == (swapped.first, swapped.count)
    options = flags(collector.engine_command(a, swapped, [1234], swapped.paths(a)[1]))
    assert options["swap_decks"] == "1" and options["workers"] == "2"
    assert options["opp_model"] == "gpu:127.0.0.1:1234/1"
    assert options["record"] == "1" and options["include_privileged"] == "0"
    assert options["rollout_k"] == options["opp_rollout_k"] == "40"
    server = collector.server_command(a)
    assert "--v62-ckpt1" in server and "--v62-aux-autonet-turn01" in server
    assert server[server.index("--max-batch") + 1] == "37"


def selfplay_summary(job):
    cfg = dict(collector.goal60.V7_SEARCH, MullTemp=.05)
    return dict(games=job.count * 2, errors=0, swap_decks=job.swap, record=True, mull_draws=32,
                opp_mull_draws=32, opp_cfg=cfg, learner_cfg={"RolloutK": 48, "MullTemp": .05})


def game_rows(job):
    return [dict(Seed=seed, Seat=seat, GroupId=0, Winner=1, Primary="a", Opponent="b", Steps=[{}],
                 Turn0Samples=[], EotSamples=[], EventsSeat1=[], EventsSeat2=[])
            for seed in range(job.first, job.first + job.count) for seat in (1, 2)]


def write_rows(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_resume_validates_summary_digest_and_artifact(tmp_path, monkeypatch):
    a = args(tmp_path, "selfplay", "--shard-seeds", "2", "--cross-decks")
    calls = []
    monkeypatch.setattr(collector, "fingerprint", lambda a, env: "config")
    monkeypatch.setattr(collector.goal60, "eval2x_environment", lambda enabled: {"TEST_EVAL2X": str(enabled)})

    @contextmanager
    def server(a, i, env):
        assert env["TEST_EVAL2X"] == "True"
        yield 1234

    def run(cmd, *, cwd, stdout, stderr, env):
        opts = flags(cmd)
        job = collector.Shard(int(opts["first"]), int(opts["seeds"]), opts["swap_decks"] == "1")
        calls.append(job)
        final, partial, _ = job.paths(a)
        assert Path(opts["out"]) == partial
        write_rows(partial, game_rows(job))
        stdout.write((json.dumps(selfplay_summary(job)) + "\n").encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(collector, "server", server)
    monkeypatch.setattr(collector.subprocess, "run", run)
    jobs = collector.shards(a)
    assert collector.collect(a) == dict(shards=4, reused=0, collected=4)
    assert calls == jobs
    assert collector.collect(a)["reused"] == 4
    final, partial, meta = jobs[0].paths(a)
    assert not partial.exists()
    # Even a matching digest cannot make an out-of-shard row valid.
    rows = game_rows(jobs[0])
    rows[0]["Seed"] = 9700000
    write_rows(final, rows)
    record = json.loads(meta.read_bytes())
    record["sha256"] = collector.goal60.sha256_file(final)
    meta.write_text(json.dumps(record), encoding="utf-8")
    # A valid artifact cannot rescue an invalid engine summary either.
    _, _, second_meta = jobs[1].paths(a)
    record = json.loads(second_meta.read_bytes())
    record["summary"]["errors"] = 1
    second_meta.write_text(json.dumps(record), encoding="utf-8")
    assert collector.collect(a)["reused"] == 2
    assert calls == jobs + jobs[:2]


def test_multiworld_gzip_and_failed_promotion(tmp_path, monkeypatch):
    a = args(tmp_path, "multiworld", "--replicates", "2", "--aa-check", "--primary-decks", "Specific Deck")
    job, = collector.shards(a)
    final, partial, meta = job.paths(a)
    final.parent.mkdir()
    (a.out_dir / "logs").mkdir()
    cmd = collector.engine_command(a, job, [1234, 1235], partial)
    assert cmd[2] == "autostone-multiworld-train"
    assert final.name == "v7_mw_9800000.jsonl.gz"
    opts = flags(cmd)
    assert opts["model"] == "gpu:127.0.0.1:1234/0|gpu:127.0.0.1:1235/0"
    assert {k: opts[k] for k in collector.MW_OPTIONS} == dict(
        replicates="2", rollout_k="16", roots_per_game="3", capture_div="1", pair_policy="dual", aa_check="1")
    assert opts["primary_decks"] == "Specific Deck" and "gumbel_m" not in opts
    summary = dict(pairs=1, outer_game_errors=0, replicate_errors=0, aa_mismatches=0, aa_check=True)
    row = dict(Seed=job.first, PairId=f"{job.first}:1:1:3:20", GameSeat=1, Primary="a", Opponent="b",
               ValidWorlds=2, AaCheck=True, AaMismatch=False, Replicates=[{"W": 0}, {"W": 1}],
               MeanWinA=.5, MeanWinB=.5, DivValid=True, EotStateA={}, EotStateB={}, EotEventsA=[], EotEventsB=[])

    def run(cmd, *, cwd, stdout, stderr, env):
        write_rows(Path(flags(cmd)["out"]), [row])
        stdout.write((json.dumps(summary) + "\n").encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(collector.subprocess, "run", run)
    summary["outer_game_errors"] = 1
    with pytest.raises(ValueError, match="outer_game_errors"):
        collector.collect_shard(a, job, [1234], "config", {})
    assert not final.exists() and not partial.exists() and not meta.exists()
    summary["outer_game_errors"] = 0
    collector.collect_shard(a, job, [1234], "config", {})
    assert collector.completed(a, job, "config")
    assert not collector.completed(a, job, "changed-config")
    assert not partial.exists()
