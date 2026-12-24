"""Read-only v6.2.3 monitor."""
import hashlib
import json
import logging
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import os
from pathlib import Path
import re
import stat
import tempfile
import time

ROOT = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve() / "v6.2/v6.2.3"
CACHE = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".cache") / "hearthpilot/v623"
WINNER = re.compile(rb'"Winner"\s*:\s*(-?\d+)\s*[,}]')


def reader(path):
    if os.name != "nt":
        return path.open("rb")
    # FILE_SHARE_DELETE lets the trainer publish and clean up open shards.
    import ctypes
    import msvcrt
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.restype = ctypes.c_void_p
    handle = create(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb")


def add(counts, row):
    deck, seat, winner = (row[k] for k in ("Primary", "Seat", "Winner"))
    if not isinstance(deck, str) or seat not in (1, 2) or winner not in (0, 1, 2):
        return
    values = counts.setdefault(str(seat) + deck, [0, 0, 0])
    values[0] += winner == seat
    values[1] += winner == 0
    values[2] += 1


def fingerprint(stream, offset):
    stream.seek(max(0, offset - 128))
    return hashlib.sha256(stream.read(min(offset, 128))).hexdigest()


def scan(path, old):
    with reader(path) as stream:
        stat = os.fstat(stream.fileno())
        stamp = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
        if old.get("stamp") == stamp and "pending" in old:
            return old
        prev = old.get("stamp", [])
        append = prev and prev[0] == stamp[0] and prev[1] < stamp[1]
        offset = old["offset"] if append else 0
        if offset and fingerprint(stream, offset) != old["tail"]:
            offset = 0
        counts = {k: v[:] for k, v in old["counts"].items()} if offset else {}
        stream.seek(offset)
        head = bytes.fromhex(old["pending"]) if offset else b""
        while stream.tell() < stat.st_size:
            block = stream.read(min(1048576, stat.st_size - stream.tell()))
            if not block:
                break
            start = 0
            while start < len(block):
                end = block.find(b"\n", start)
                stop = len(block) if end < 0 else end
                if len(head) < 4096 and not WINNER.search(head):
                    head += block[start:min(stop, start + 4096 - len(head))]
                    match = WINNER.search(head)
                    if match:
                        head = head[:match.end()]
                if end < 0:
                    break
                match = WINNER.search(head)
                if match:
                    try:
                        add(counts, json.loads(head[:match.end(1)] + b"}"))
                    except (ValueError, KeyError, TypeError):
                        pass
                head = b""
                start = end + 1
        offset = stream.tell()
        return dict(stamp=stamp, offset=offset, tail=fingerprint(stream, offset),
                    pending=head.hex(), counts=counts)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(json.dumps(data, allow_nan=False).encode())
    os.replace(tmp.name, path)


def rollouts(run, cache):
    for folder in sorted(run.glob("rollout_*"), reverse=True):
        if not re.fullmatch(r"rollout_\d+", folder.name):
            continue
        files = {}
        for path in folder.glob("*.jsonl"):
            match = re.fullmatch(r"((self|legacy|pool)-.+?)(?:\.partial)?\.jsonl", path.name)
            if match:
                key = match[1]
                if key not in files or not path.name.endswith(".partial.jsonl"):
                    files[key] = path
        shards = cache.setdefault(folder.name, {})
        for key, path in files.items():
            try:
                shards[key] = scan(path, shards.get(key, {}))
            except OSError:
                continue


def read_changed(path, records, parse=json.loads):
    key = str(path)
    try:
        with reader(path) as stream:
            st = os.fstat(stream.fileno())
            stamp = [st.st_ino, st.st_size, st.st_mtime_ns]
            if records.get(key, {}).get("stamp") != stamp:
                value = parse(stream.read())
                json.dumps(value, allow_nan=False)
                records[key] = dict(stamp=stamp, value=value)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return records.get(key, {}).get("value", {})


def metrics(raw):
    result = {}
    for line in raw.splitlines():
        try:
            row = json.loads(line)
            result[str(int(row["rl_iter"]))] = row
        except (ValueError, KeyError, TypeError):
            continue
    return result


def steps(raw):
    samples = {}
    for line in raw.split(b"\n")[:-1]:
        try:
            row = json.loads(line)
            step = row["step"]
            if type(step) is not int or step <= 0 or type(row["total"]) is not int:
                continue
            if not all(type(row[k]) in (int, float) and math.isfinite(row[k])
                       for k in ("loss", "lr", "elapsed_s")):
                continue
            samples[step] = {k: row[k] for k in ("step", "loss", "total", "lr", "elapsed_s")}
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
    return [samples[i] for i in sorted(samples)]


def games(raw):
    obj = json.loads(raw)
    default_swap = int(obj.get("swap_decks", 0) or 0)
    return [[row["Seed"], row["Seat"], row["Primary"], row["Opponent"], row["Winner"],
             int(row.get("Swap", default_swap) or 0)] for row in obj["rows"]]


def evaluation(folder, records):
    summary = read_changed(folder / "summary.json", records)
    shards = folder / "shards"
    for path in shards.glob("*.json"):
        read_changed(path, records, games)
    rows = {}
    for key, record in records.items():
        if Path(key).parent == shards:
            legacy_swap = int(Path(key).name.endswith("_s1.json"))
            for seed, seat, primary, opponent, winner, *extra in record["value"]:
                swap = extra[0] if extra else legacy_swap
                identity = (seed, seat, swap) if swap else (seed, seat)
                rows[identity] = (primary, opponent, winner)
    return summary, rows


def baseline(base, current, settings):
    ref, rows = base
    summary, actual = current
    fields = ("mode", "opp_mode", "opp_ckpt", "decks", "primary_decks", "engine_dll")
    if (not ref.get("ckpt") or ref["ckpt"] != settings.get("init_ckpt")
            or bool(summary.get("cross_decks")) != bool(ref.get("cross_decks"))
            or any(k not in ref or summary.get(k, object()) != ref[k] for k in fields)):
        return {}
    first, size = summary.get("first"), summary.get("seeds")
    per_seed = 4 if summary.get("cross_decks") else 2
    if not isinstance(first, int) or not isinstance(size, int) or size * per_seed != len(actual):
        return {}
    keys = {(i, seat) for i in range(first, first + size) for seat in (1, 2)}
    if per_seed == 4:
        keys |= {(i, seat, 1) for i, seat in keys}
    if actual.keys() != keys or any(k not in rows or rows[k][:2] != actual[k][:2]
                                    for k in keys):
        return {}
    return {k: rows[k] for k in keys}


def table(parts):
    total = {}
    for part in parts:
        for key, values in part.items():
            target = total.setdefault(key, [0, 0, 0])
            for i, value in enumerate(values):
                target[i] += value
    return [dict(deck=k[1:], seat=int(k[0]), w=w, d=d, n=n)
            for k, (w, d, n) in sorted(total.items())]


def checkpoints(run):
    for path in run.glob("iter_*.pt"):
        match = re.fullmatch(r"iter_(\d+)\.pt", path.name)
        if not match:
            continue
        try:
            info = path.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size > 0:
            yield int(match[1])


def _eval_meta(summary):
    if not isinstance(summary, dict) or not summary:
        return {}
    meta = {k: summary[k] for k, kind in (("mode", str), ("cross_decks", bool),
                                         ("cross_stats", dict))
            if isinstance(summary.get(k), kind)}
    stats = summary.get("stats")
    if isinstance(stats, dict):
        overall = stats.get("overall")
        if type(overall) in (int, float) and math.isfinite(overall):
            meta["overall"] = overall
        if type(stats.get("games")) is int:
            meta["games"] = stats["games"]
    return meta


def eval_table(rows):
    counts = {}
    for key, (deck, _, winner) in rows.items():
        seat = key[1]
        add(counts, dict(Primary=deck, Seat=seat, Winner=winner))
    return table([counts])


def round_data(it, log, shards, validation, validation_search, samples, trained):
    summary, rows = validation.get(it, ({}, {}))
    search_summary, search_rows = validation_search.get(it, ({}, {}))
    evaluating = it in validation or it in validation_search
    train = {kind: table(v["counts"] for key, v in shards.items()
                         if key.startswith(kind + "-"))
             for kind in ("legacy", "self", "pool")}
    return {"iter": it, "metrics": log.get(str(it), {}), "train": train,
            "eval": eval_table(rows), "eval_search": eval_table(search_rows),
            "eval_meta": _eval_meta(summary), "eval_search_meta": _eval_meta(search_summary), "steps": samples,
            "trained": it > 0 and (trained or evaluating or str(it) in log),
            "evaluating": it > 0 and evaluating}


def collect_run(run, directory, base):
    path = directory / (run.name + ".json")
    previous = path.read_bytes() if path.exists() else b"{}"
    data = json.loads(previous)
    rollouts(run, data)
    records = data.setdefault("records", {})
    state = read_changed(run / "state.json", records)
    settings = state.get("settings", {})
    log = read_changed(run / "metrics.jsonl", records, metrics)
    samples = {}
    for file in run.glob("steps_*.jsonl"):
        match = re.fullmatch(r"steps_(\d+)\.jsonl", file.name)
        if match:
            samples[int(match[1])] = read_changed(file, records, steps) or []
    training = {int(k[8:]): v for k, v in data.items() if k.startswith("rollout_")}
    folders = data.setdefault("eval_dirs", {})
    eval_search_dirs = data.setdefault("eval_search_dirs", {})
    for folder in run.glob("eval_iter_*"):
        match = re.fullmatch(r"eval_iter_(\d+)(_search)?", folder.name)
        if match and folder.is_dir():
            target = eval_search_dirs if match[2] else folders
            target[folder.name] = int(match[1])
    validation_search = {it: evaluation(run / name, records)
                         for name, it in eval_search_dirs.items()}
    validation = {}
    for name, it in folders.items():
        current = evaluation(run / name, records)
        validation[it] = current
        matched = baseline(base, current, settings)
        if matched:
            data["base"] = [[*k, *v] for k, v in matched.items()]
    if data.get("base"):
        validation[0] = ({}, {tuple(row[:-3]): row[-3:] for row in data["base"]})
    trained = set(checkpoints(run))
    indices = trained | set(map(int, log)) | training.keys() | validation.keys() | validation_search.keys() | samples.keys()
    if state.get("rl_iter"):
        indices.add(int(state["rl_iter"]))
    rounds = [round_data(i, log, training.get(i, {}), validation, validation_search,
                         samples.get(i, []), i in trained)
              for i in sorted(indices)]
    stamps = [v["stamp"][2] for v in records.values()]
    stamps.extend(v["stamp"][2] for group in training.values() for v in group.values())
    if json.dumps(data).encode() != previous:
        save(path, data)
    updated = max(stamps, default=0) // 10**9
    try:
        info = run.stat()
        started = getattr(info, "st_birthtime", None)
        if not started and os.name == "nt":
            started = info.st_ctime
    except OSError:
        started = None
    return dict(id=run.name, settings=settings, updated=updated, started=started or updated,
                rounds=rounds)


def collect(root=ROOT, directory=CACHE, reference=None):
    base = evaluation(root / "eval-A1-ep6-eot-all50-base",
                      reference if reference is not None else {})
    names = {p.name for p in root.glob("*") if p.is_dir()}
    names.update(p.stem for p in directory.glob("*.json"))
    runs = [collect_run(root / name, directory, base) for name in sorted(names)
            if name.startswith(("gae-", "grpo-", "rl-", "ppo-"))]
    return dict(updated=int(time.time()), runs=runs)


FILES = {"/index.html": "text/html", "/app.js": "text/javascript",
         "/style.css": "text/css", "/lucide.min.js": "text/javascript"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = self.path.partition("?")[0]
        if route == "/":
            route = "/index.html"
        if route == "/api/data":
            content, body = "application/json", self.server.snapshot
        elif route in FILES:
            path = Path(__file__).resolve().with_name(route[1:])
            try:
                if path.is_symlink():
                    return self.send_error(404)
                content, body = FILES[route], path.read_bytes()
            except OSError:
                return self.send_error(404)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def refresh(server, stop):
    reference = {}
    while not stop.is_set():
        start = time.monotonic()
        try:
            server.snapshot = json.dumps(collect(reference=reference), ensure_ascii=False,
                                         allow_nan=False).encode()
        except Exception:
            logging.exception("Collection failed; retaining previous snapshot")
        stop.wait(max(0, 5 - (time.monotonic() - start)))


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.snapshot = b'{"updated":0,"runs":[]}'
        stop = threading.Event()
        worker = threading.Thread(target=refresh, args=(server, stop))
        worker.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            worker.join()
