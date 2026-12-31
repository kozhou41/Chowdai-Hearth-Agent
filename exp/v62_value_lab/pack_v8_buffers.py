"""Pack v7 self-play by seed, or migrate compact buffers to an expanded card catalog."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62 import collect_search_data as search, train_rl as rl
from exp.v62.encoder_v2 import CompactStep, V622Encoder, catalog
from exp.v62.eot_mask import mask_v62_eot_jsonl
from exp.v62.model_v2 import V622Config
from exp.v62.protected_seeds import FORBID as PROTECTED
from exp.v62.tokenizer import V62Tokenizer
from exp.v62_value_lab.build_eot_corpus import ENCODING, FORBID as EOT_FORBID, paths_for, seed_ranges, validation_seed
from exp.v62_value_lab.build_onpolicy_corpus import FORBID as ONPOLICY, MASK_MODE
from exp.v62_value_lab.common import load_pt, sha256, write_json


FORBID = ",".join(dict.fromkeys(r for spec in (EOT_FORBID, ONPOLICY, PROTECTED.replace("-", ":"))
                               for r in spec.split(",")))
KINDS = ("step", "turn0", "eot")


class _Tracker(search.TrackingEncoder):
    """The rollout tracker only retains identity for decisions with visits."""

    def __init__(self, encoder):
        super().__init__(encoder)
        self.info = {}
        self.game = None
        self.game_index = 0

    def encode_jsonl_step(self, game, step):
        # _encode_shard passes the original State through to its synthetic value
        # steps. Match it before legacy masking drops game identity and Turn.
        if game is not self.game:
            self.game = game
            self.game_index += 1
            self.eots = {id(s["State"]): s for s in game.get("EotSamples", ())}
        sample = self.eots.get(id(step["State"])) if not step["Actions"] else None
        if sample is not None:
            masked, fake = mask_v62_eot_jsonl(game, sample, mode=MASK_MODE)
            encoded = self.encoder.encode_jsonl_step(masked, fake)
            turn = sample.get("Turn", 0)
        else:
            encoded = super().encode_jsonl_step(game, step)
            turn = step.get("Turn", 0)
        self.info[id(encoded)] = dict(seed=game["Seed"], game_seat=game["Seat"],
                                      seat=step["Seat"], turn=turn, game_index=self.game_index)
        return encoded


def _encode(job):
    path, tokenizer, cfg = job
    tok = V62Tokenizer.load(tokenizer)
    tracker = _Tracker(V622Encoder(tok, **_encoding(cfg)))
    settings = argparse.Namespace(**rl.Q_DEFAULTS, rl_algo="self_search", adv_mode="gae",
                                  gae_decay="turn", lam_turn=.95, critic_lam=-1.,
                                  turn0_repeat=1, td_weight=.5, eot_mask=False)
    rows, _, _ = rl._encode_shard((path, "self"), tracker, settings)
    seen = set()
    info = []
    for row in rows:
        meta = tracker.info[id(row.step)]
        game_index = meta.pop("game_index")
        if row.adv_vis is not None:
            _, _, primary, seat, turn, n, visits = tracker.raw[id(row.step)]
            key = game_index, seat, turn
            meta.update(primary_deck=primary, is_turn_start=key not in seen, n_legal=n,
                        visits=visits, sum_visits=int(visits.sum()), kind="self")
            seen.add(key)
        info.append(meta)
    return rows, info, search.oov(catalog(tok))


def _encoding(cfg):
    return dict(ENCODING, comp_role_vocab=cfg.comp_role_vocab, max_events=cfg.max_events)


def _split(paths, args):
    ranges = set(seed_ranges(FORBID) + seed_ranges(args.forbid_seed_ranges))
    seeds = {"train": set(), "val": set()}
    for path in paths:
        for game in rl.outcome_games(path):
            seed, seat = game["Seed"], game["Seat"]
            if type(seed) is not int or seed < 0 or type(seat) is not int or seat not in (1, 2):
                raise ValueError(f"Invalid seed/seat in {path}: {seed}, {seat}")
            if any(lo <= seed <= hi for lo, hi in ranges):
                raise ValueError(f"Protected or forbidden seed {seed} in {path}")
            if game.get("Winner") not in (0, 1, 2):
                raise ValueError(f"Invalid outcome for seed {seed} in {path}")
            val = (seed >= args.val_seed_min if args.val_seed_min is not None
                   else validation_seed(seed, args.val_frac))
            seeds["val" if val else "train"].add(seed)
    if not all(seeds.values()) or seeds["train"] & seeds["val"]:
        raise ValueError("Empty split or training/validation seed overlap")
    return seeds


def pack_exit(args):
    if min(args.max_events, args.encode_workers) < 1 or not 0 <= args.val_step_frac <= 1:
        raise ValueError("Invalid max-events, encode-workers or val-step-frac")
    if args.val_seed_min is None and not 0 < args.val_frac < 1:
        raise ValueError("val-frac must be between zero and one")
    paths = sorted({path for item in args.inputs for path in paths_for([item])})
    seeds = _split(paths, args)
    cfg = V622Config(**ENCODING, comp_role_vocab=8, max_events=args.max_events)
    tok = V62Tokenizer.load(args.tokenizer)
    digest = sha256(args.tokenizer)
    summary = dict(inputs=list(map(str, paths)), tokenizer_sha256=digest, encoding=_encoding(cfg),
                   val_seed_min=args.val_seed_min, val_frac=args.val_frac,
                   val_step_frac=args.val_step_frac, forbid_seed_ranges=args.forbid_seed_ranges)
    searches, values = {}, {}
    for split, group in seeds.items():
        # build_onpolicy_corpus compares the encoding dict exactly, including its key set.
        common = dict(seeds=sorted(group), encoding=ENCODING, max_events=cfg.max_events,
                      comp_role_vocab=cfg.comp_role_vocab, tokenizer_sha256=digest)
        searches[split] = dict(**common, rows=[], meta=[])
        values[split] = dict(**common, mask_mode=MASK_MODE, meta={k: [] for k in KINDS},
                             **{k: [] for k in KINDS})

    jobs = [(path, args.tokenizer, cfg) for path in paths]
    with ExitStack() as stack:
        workers = min(args.encode_workers, len(paths))
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(workers))
            results = pool.map(_encode, jobs)
        else:
            results = map(_encode, jobs)
        for rows, info, unknown in results:
            if unknown:
                rl._merge_oov(rows, unknown, tok)
            for r, meta in zip(rows, info, strict=True):
                split = "val" if meta["seed"] in seeds["val"] else "train"
                if meta["seed"] not in seeds[split]:
                    raise ValueError("Unexpected seed during encoding")
                kind = KINDS[r.row_kind]
                val = values[split]
                if kind != "step" or args.val_step_frac:
                    val[kind].append((r.step, r.target_v))
                    val["meta"][kind].append(meta)
                if r.adv_vis is not None:
                    searches[split]["rows"].append((r.step, r.target_v, r.chosen, r.old_logp,
                                                    r.adv, None, r.adv_target, r.adv_vis))
                    searches[split]["meta"].append(meta)

    unknown = search.oov(catalog(tok))
    for split in seeds:
        buf, val = searches[split], values[split]
        if not buf["rows"]:
            raise ValueError(f"No search labels in {split} split")
        buf["oov"] = val["oov"] = unknown
        n = len(val["step"])
        indices = random.Random(11216).sample(range(n), int(n * args.val_step_frac))
        for data in (val, val["meta"]):
            data["step"] = [data["step"][i] for i in indices]
        summary[split] = dict(seeds=buf["seeds"], search_rows=len(buf["rows"]),
                              **{k + "_rows": len(val[k]) for k in KINDS})
    summary["oov_count"] = len(unknown)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        stage = Path(tmp)
        for split in seeds:
            torch.save(searches[split], stage / f"{split}_search_buf.pt")
            torch.save(values[split], stage / f"{split}_val_buf.pt")
        write_json(stage / "summary.json", summary)
        for path in stage.iterdir():
            path.replace(args.out_dir / path.name)
    return summary


def _source(path):
    if path.suffix.lower() == ".json":
        return V62Tokenizer.load(path), {sha256(path)}
    ckpt = load_pt(path)
    raw = ckpt.get("tokenizer") or ckpt.get("tokenizer_path")
    hashes = set()
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        hashes.add(hashlib.sha256(raw.encode()).hexdigest())
        raw = json.loads(raw)
    if isinstance(raw, dict):
        raw = V62Tokenizer(**raw)
    if not isinstance(raw, V62Tokenizer):
        raise ValueError("Checkpoint has no embedded tokenizer")
    canonical = json.dumps(dict(merges=list(raw.ranks), cards=raw.card_tokens),
                           sort_keys=True, separators=(",", ":"))
    hashes.add(hashlib.sha256(canonical.encode()).hexdigest())
    return raw, hashes


def _lookup(src, dst, unknown):
    if src.ranks != dst.ranks:
        raise ValueError("Tokenizer BPE ranks differ")
    source, dest = catalog(src), catalog(dst)
    missing = src.card_tokens.keys() - dst.card_tokens.keys()
    if missing:
        raise ValueError(f"Missing source cards in destination: {sorted(missing)[:5]}")
    if (not isinstance(unknown, dict) or any(c in source.ids or type(i) is not int
                                             for c, i in unknown.items())
            or sorted(unknown.values()) != list(range(source.size + 1, source.size + len(unknown) + 1))):
        raise ValueError("Invalid source OOV catalog")
    lut = np.zeros(source.size + len(unknown) + 1, dtype=np.int32)
    for card, gid in source.ids.items():
        lut[gid] = dest.ids[card]
    # Keep first-encounter order for cards that remain outside the new catalog.
    for card, gid in sorted(unknown.items(), key=lambda item: item[1]):
        if card not in dest.ids:
            dest.ids[card] = len(dest.rows)
            dest.rows.append(dst.encode_text(card))
        lut[gid] = dest.ids[card]
    return lut, search.oov(dest)


def _steps(data):
    for key in ("steps", "steps_a", "steps_b"):
        yield from data.get(key, ())
    for key in ("rows", "turn0", "eot", "step"):
        for row in data.get(key, ()):
            yield row[0]


def remap_pt(args):
    src, hashes = _source(args.src_tokenizer)
    dst = V62Tokenizer.load(args.dst_tokenizer)
    data = load_pt(args.input)
    if data.get("tokenizer_sha256") and data["tokenizer_sha256"] not in hashes:
        raise ValueError("Source tokenizer SHA256 mismatch")
    lut, unknown = _lookup(src, dst, data.get("oov", {}))
    seen = set()
    for step in _steps(data):
        if not isinstance(step, CompactStep):
            raise ValueError("Expected CompactStep in input buffer")
        if id(step) in seen:
            continue
        seen.add(id(step))
        for key in ("card_gid", "src_gid", "tgt_gid"):
            ids = getattr(step, key)
            if ids.dtype.kind not in "iu" or ids.min(initial=0) < 0 or ids.max(initial=0) >= len(lut):
                raise ValueError(f"Invalid source GID in {key}")
            setattr(step, key, lut[ids])
    if not seen:
        raise ValueError("No CompactStep objects in input buffer")
    data.update(oov=unknown, tokenizer_sha256=sha256(args.dst_tokenizer))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp) / "buffer.pt"
        torch.save(data, path)
        path.replace(args.out)
    return dict(steps=len(seen), oov_count=len(unknown), tokenizer_sha256=data["tokenizer_sha256"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    pack = commands.add_parser("pack-exit")
    pack.set_defaults(run=pack_exit)
    pack.add_argument("--inputs", nargs="+", required=True)
    pack.add_argument("--out-dir", type=Path, required=True)
    pack.add_argument("--tokenizer", type=Path, required=True)
    pack.add_argument("--max-events", type=int, default=128)
    split = pack.add_mutually_exclusive_group()
    split.add_argument("--val-seed-min", type=int)
    split.add_argument("--val-frac", type=float, default=.05)
    pack.add_argument("--encode-workers", type=int, default=8)
    pack.add_argument("--val-step-frac", type=float, default=0.)
    pack.add_argument("--forbid-seed-ranges", default=FORBID,
                      help="Additional inclusive lo:hi ranges, comma separated; protected ranges always apply")
    remap = commands.add_parser("remap-pt")
    remap.set_defaults(run=remap_pt)
    for name in ("input", "src-tokenizer", "dst-tokenizer", "out"):
        remap.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    result = args.run(args)
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
