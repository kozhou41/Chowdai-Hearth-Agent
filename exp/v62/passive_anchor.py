"""Capture passive K16 vs r5 games and write one offline buffer pair per chunk."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62 import eval_live as live


def trailing_burn_count(events):
    count = 0
    for event in reversed(events):
        if event["EventType"] != 13:
            break
        count += 1
    return count


def last_non_burn_event_own_end(events):
    end = len(events) - trailing_burn_count(events)
    return bool(end and events[end - 1]["EventType"] == 6 and events[end - 1]["IsOwn"] == 1)


def masked_eot(sample, mask_trailing_burns=0):
    from exp.v62.eot_mask import mask_v62_eot_jsonl

    events = sample["Events"]
    key = f"EventsSeat{sample['Seat']}"
    burns = trailing_burn_count(events) if mask_trailing_burns else 0
    # The cursor is absolute, but the capture contains only the recent tail.
    if burns and last_non_burn_event_own_end(events):
        prefix = events[:-burns]
        game, step = mask_v62_eot_jsonl({key: prefix}, dict(sample, EventCursor=len(prefix)))
        game[key] = game[key] + events[-burns:]
        step["EventCursor"] = len(game[key])
        return game, step
    return mask_v62_eot_jsonl({key: events}, dict(sample, EventCursor=len(events)))


def encode_chunk(paths, dest, encoder, mask_trailing_burns=0, sampling=None):
    import numpy as np
    import torch
    from exp.v62.collect_search_data import oov
    from exp.v62.train_rl import reward, search_q_target

    search = dict(rows=[], meta=[])
    values = dict(turn0=[], eot=[], step=[], meta=dict(turn0=[], eot=[], step=[]))
    games = []
    for path in paths:
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                game = json.loads(line)
                info = {k: v for k, v in game.items()
                        if k not in ("SearchRoots", "Turn0Samples", "EotSamples")}
                games.append(info)
                if game.get("Error") or game["Winner"] not in (0, 1, 2):
                    continue
                seat = game["Seat"]
                z = reward(game, seat)
                seen = set()
                for field, kind in (("Turn0Samples", "turn0"), ("EotSamples", "eot"),
                                    ("SearchRoots", "step")):
                    for index, sample in enumerate(game.get(field) or []):
                        if sample.get("Seat", seat) != seat or sample.get("PlanReused"):
                            continue
                        events = sample.get("Events") or []
                        step = dict(sample, Seat=seat, Events=events, EventCursor=len(events))
                        meta = dict(seed=game["Seed"], seat=seat, swap=game.get("Swap", False),
                                    primary_deck=game["Primary"], game_index=len(games)-1,
                                    sample_index=index, step=sample.get("Step"),
                                    event_cursor=sample.get("EventCursor", 0),
                                    turn=sample.get("Turn", events[-1]["Turn"] if events else 0))
                        if kind == "eot":
                            meta.update(trailing_burn_count=sample.get("TrailingBurnCount", trailing_burn_count(events)),
                                        last_non_burn_event_own_end=sample.get("LastNonBurnEventOwnEnd",
                                                                              last_non_burn_event_own_end(events)))
                            encoded = encoder.encode_jsonl_step(*masked_eot(step, mask_trailing_burns))
                        else:
                            step.setdefault("Actions", [])
                            encoded = encoder.encode_jsonl_step({f"EventsSeat{seat}": events}, step)
                        values[kind].append((encoded, z))
                        values["meta"][kind].append(meta)
                        if kind != "step":
                            continue
                        chosen = step["ChosenIdx"]
                        n = len(step["Actions"])
                        labels, _ = search_q_target(step, 1., 0., dueling_advantage=True)
                        if labels is None or not 0 <= chosen < n or n < 2:
                            continue
                        visits = np.asarray(step["SearchVisits"], dtype=np.int32)
                        meta.update(visits=visits, sum_visits=int(visits.sum()), n_legal=n,
                                    is_turn_start=step.get("IsTurnStart", meta["turn"] not in seen),
                                    root_value_logit=step.get("RootValueLogit"), plan_reused=False,
                                    kind="legacy", budget_tier="gold")
                        seen.add(meta["turn"])
                        search["rows"].append((encoded, z, chosen, 0., 0., None, *labels))
                        search["meta"].append(meta)
    for name, buf in (("search", search), ("val", values)):
        buf.update(oov=oov(encoder.catalog), games=games,
                   sampling=dict(sampling or {}, mask_trailing_burns=mask_trailing_burns,
                                 max_events=encoder.max_events))
        torch.save(buf, dest / f"{name}_buf.pt")
    for path in paths:
        path.unlink()
    return len(games), len(search["rows"])


def engine_cmd(a, port, first, count, raw):
    gpu = f"gpu:127.0.0.1:{port}"
    opts = dict(flag.split("=", 1) for flag in live.SEARCH_R12 + live.OPP)
    opts.update(first=first, seeds=count, workers=a.workers, model=gpu + "/0",
                opp_model=gpu + "/1", out=raw, decks=live.resolve_decks_file(a.decks_file),
                temp=0, rollout_temp=0.7, ev_prior_lambda=0, record=0,
                record_roots=a.record_roots, record_eot=a.record_eot, record_turn0=a.record_turn0,
                cross_decks=a.cross_decks, opp_control5_only=a.opp_control5_only,
                observer_parity=a.observer_parity)
    if a.primary_decks != "all":
        opts["primary_decks"] = a.primary_decks
    return [str(live.DOTNET), str(a.engine_dll), "autostone-passive-anchor",
            *(f"{k}={v}" for k, v in opts.items())]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["capture"], nargs="?", default="capture")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--opp-ckpt", type=Path, default=live.LEGACY)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engine-dll", type=Path, default=live.EXP / "bin/fasterstone-sibling-fork/Experiment.dll")
    p.add_argument("--first", "--start-seed", type=int, default=0)
    p.add_argument("--seeds", type=live.positive, default=102)
    p.add_argument("--chunk-seeds", type=live.positive, default=102)
    p.add_argument("--workers", type=live.positive, default=12)
    p.add_argument("--local-servers", type=live.positive, default=2)
    p.add_argument("--max-batch", dest="server_max_batch", type=live.positive, default=256)
    p.add_argument("--coalesce-ms", dest="server_coalesce_ms", type=float, default=3.)
    p.add_argument("--min-free-gib", "--min-disk" "-gb", type=float, default=10.5)
    p.add_argument("--max-events", type=live.positive)
    p.add_argument("--decks-file", default=live.DEFAULT_DECKS_FILE)
    p.add_argument("--primary-decks", default=live.DEFAULT_PRIMARY_DECKS)
    p.add_argument("--cross-decks", type=int, choices=(0, 1), default=1)
    for flag in ("record-roots", "record-eot", "record-turn0", "opp-control5-only",
                 "observer-parity", "mask" "-trailing-burns"):
        p.add_argument("--" + flag, type=int, choices=(0, 1), default=int(flag.startswith("record")))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(command="eval-v6", mode="search", policy_logit_scale=0.)
    a = p.parse_args(argv)
    for key in ("ckpt", "opp_ckpt", "engine_dll", "out_dir"):
        setattr(a, key, getattr(a, key).resolve())
    return a


def commands(a, ports, first, count, folder):
    offset = 0
    for i, port in enumerate(ports):
        size = count // len(ports) + int(i < count % len(ports))
        if size:
            path = folder / f"games-{i}.jsonl"
            yield path, engine_cmd(a, port, first + offset, size, path)
            offset += size


def check_space(a):
    if shutil.disk_usage(a.out_dir).free < a.min_free_gib * 2**30:
        raise OSError(f"Less than {a.min_free_gib} GiB free at {a.out_dir}")


def main(argv=None):
    a = arguments(argv)
    end = a.first + a.seeds
    chunks = range(a.first, end, a.chunk_seeds)
    if a.dry_run:
        print(f"gpu_server.py x{a.local_servers} --max-batch {a.server_max_batch} "
              f"--coalesce-ms {a.server_coalesce_ms} --legacy-ckpt1 {a.opp_ckpt}")
        for first in chunks:
            for _, cmd in commands(a, range(a.local_servers), first, min(end-first, a.chunk_seeds),
                                   a.out_dir / str(first)):
                print(subprocess.list2cmdline(cmd))
        return

    from exp.v62.gpu_server import load_v62
    from exp.v62.encoder_v2 import V622Encoder

    a.out_dir.mkdir(parents=True, exist_ok=True)
    check_space(a)
    model, tok = load_v62(a.ckpt, None)
    cfg = model.config
    del model
    encoder = V622Encoder(tok, cfg.n_card_tokens, a.max_events or cfg.max_events,
                          cfg.max_refs, cfg.max_entities, cfg.max_seq_len,
                          cfg.categorical, cfg.canonical_hand_slot)
    with ExitStack() as stack:
        ports = [stack.enter_context(live.server(a, i)) for i in range(a.local_servers)]
        pool = stack.enter_context(ThreadPoolExecutor(len(ports)))
        for first in chunks:
            count = min(end-first, a.chunk_seeds)
            check_space(a)
            dest = a.out_dir / str(first)
            if dest.exists():
                raise FileExistsError(dest)
            with TemporaryDirectory(dir=a.out_dir) as tmp:
                folder = Path(tmp)
                jobs = list(commands(a, ports, first, count, folder))
                futures = [pool.submit(subprocess.run, cmd, cwd=live.EXP, check=True)
                           for _, cmd in jobs]
                wait(futures)
                for future in futures:
                    future.result()
                check_space(a)
                sampling = dict(vars(a), first=first, seeds=count)
                stats = encode_chunk([path for path, _ in jobs], folder, encoder,
                                     a.mask_trailing_burns, sampling)
                folder.rename(dest)
                print(first, "games, search rows:", stats, flush=True)


if __name__ == "__main__":
    main()
