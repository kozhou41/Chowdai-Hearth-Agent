"""Run the live deck audit, check the frozen tokenizer and encode each probe."""

import argparse
from collections import Counter, defaultdict
import json
import os
import shutil
from pathlib import Path
import re
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2
from exp.v62.tokenizer import V62Tokenizer

DOTNET = Path(shutil.which("dotnet") or "dotnet")
ASSETS = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
BUILD_DIR = ROOT / "exp/bin/deck-state-audit"
STATEFIX_TOKENIZER = ASSETS / "v6.2/v6.2.3/tokenizer_statefix_1218.json"
BAD_PROMPT = re.compile(
    r"GAMEPLAY_ASPROXY|[@$~]|\b(?:deal|in|steal|lasts|summon a)\s*/\s*upgraded:"
    r"|/\s*upgraded[:]\s*(?:$|[|/])", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def garbled_prompt(prompt):
    return not prompt.strip() or bool(BAD_PROMPT.search(prompt))


def finding(code, cid, decks, phase, detail, severity="ERROR"):
    return dict(code=code, severity=severity, card_id=cid, decks=sorted(decks),
                phases=[phase], count=1, sample_detail=detail)


def check_tokenizer(report, tok, export):
    by_id = {c["Id"]: c for c in read_json(export)}
    zh = ROOT / "autopilot/card_names_zh.json"
    names = read_json(zh) if zh.exists() else {}
    decks = defaultdict(set)
    for d in report["decks"]:
        for cid in [*(c["card_id"] for c in d["cards"]), *d["companions"], *d["entourage"],
                    *d.get("encountered_card_ids", ())]:
            decks[cid].add(d["name"])
    for f in report["findings"]:
        decks[f["card_id"]].update(f["decks"])
    cards = {}
    for cid in sorted(set(report["encountered_card_ids"]) - {"", None}):
        if cid.upper() in {"UNKNOWN", "UNK", "HIDDEN", "?"}:
            continue
        tokens, missing = tok.encode_card(cid)
        record = by_id.get(cid, {})
        cards[cid] = dict(name=record.get("Name", ""), zh=names.get(cid, ""), oov=missing)
        if missing:
            report["findings"].append(finding("TOKENIZER_OOV", cid, decks[cid], "TOKENIZER",
                                              "Absent from tokenizer.json"))
            continue
        try:
            prompt = tok.decode_text(tokens)
        except (IndexError, UnicodeError) as exc:
            report["findings"].append(finding("TOKENIZER_DECODE_ERROR", cid, decks[cid],
                                              "TOKENIZER", str(exc)))
            continue
        if garbled_prompt(prompt):
            cards[cid]["export_text"] = record.get("Text", "")
            report["findings"].append(finding("TOKENIZER_GARBLED_PROMPT", cid, decks[cid],
                                              "TOKENIZER", prompt, "WARN"))
    report["cards"] = cards


def verify_samples(report, tok, samples):
    encoder = V622Encoder(tok, n_card_tokens=1, categorical=True)
    stats = dict(samples=0, encoded=0, max_seq_len=0, max_refs=0, max_entities=0)
    seen = set()
    with samples.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            cid = row["CardId"]
            seen.add(cid)
            stats["samples"] += 1
            try:
                step = encoder.encode_jsonl_step(row, row)
                batch = collate_steps_v2([step], tok)
                # Local reference zero is reserved even when no cards are visible.
                refs = 1 + max(int(a.max()) for a in (step.ref_id, step.src_ref_id, step.tgt_ref_id))
                for key, n, limit in (("max_seq_len", len(step.token_ids), 1024),
                                      ("max_refs", refs, 192),
                                      ("max_entities", len(row["State"]["Tokens"]), 127)):
                    stats[key] = max(stats[key], n)
                    if n > limit:
                        raise ValueError(f"{key}={n} exceeds {limit}")
                for key, tensor in batch.items():
                    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                        raise ValueError(f"NaN/Inf in {key}")
                stats["encoded"] += 1
            except Exception as exc:
                report["findings"].append(finding("TENSOR_ENCODING_ERROR", cid, [row["Deck"]],
                                                  row["Phase"], f"{type(exc).__name__}: {exc}"))
    expected = defaultdict(set)
    for d in report["decks"]:
        for c in d["cards"]:
            expected[c["card_id"]].add(d["name"])
    for cid in sorted(set(expected) - seen):
        report["findings"].append(finding("MISSING_SAMPLE", cid, expected[cid], "ENCODER",
                                          "No live sample for this main-deck card"))
    # The encoder adds fallback IDs to its mutable catalog, leaving card_tokens intact.
    stats["oov_ids"] = sorted(encoder.card_to_gid.keys() - tok.card_tokens.keys())
    report["encoder"] = stats
    report["encountered_card_ids"] = sorted(set(report["encountered_card_ids"]) | set(stats["oov_ids"]))


def markdown(report):
    def clean(value):
        return " ".join(str(value).split()).replace("|", r"\|")

    def label(cid):
        card = report["cards"].get(cid, {})
        return clean(f"{cid} {card.get('zh') or card.get('name', '')}".strip())

    e = report["encoder"]
    probes = {p["card_id"]: p for p in report["probes"]}
    rows = ["# Deck mechanics and state-transfer audit", "",
            f"Seed {report['seed']} | {len(probes)} unique probes | {len(report['cards'])} card IDs",
            f"Encoded {e['encoded']}/{e['samples']} samples | {len(e['oov_ids'])} sample OOV IDs | "
            f"Peak sequence {e['max_seq_len']}, refs {e['max_refs']}, entities {e['max_entities']}",
            "", "## Decks", "",
            "| Deck | Valid | Implemented copies | Games | Exceptions | Steps | Max events | >64 | Action errors | Leaks |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in report["decks"]:
        ok = sum(c["count"] for c in d["cards"] if c["implemented"])
        rows.append(f"| {clean(d['name'])} | {d['valid']} | {ok}/{d['size']} | {d['games']} | "
                    f"{d['errors']} | {d['steps']} | {d['max_events']} | {d['pct_over_64']:.1f}% | "
                    f"{d['action_errors']} | {d['secret_leaks']} |")
    groups = defaultdict(list)
    by_card = defaultdict(list)
    for f in report["findings"]:
        groups[f["severity"], f["code"]].append(f)
        by_card[f["card_id"]].append(f["code"])
    rows.extend(["", "## Findings", "", "| Severity | Code | Groups | Occurrences |", "|---|---|---:|---:|"])
    for (severity, code), items in sorted(groups.items()):
        rows.append(f"| {severity} | {code} | {len(items)} | {sum(f['count'] for f in items)} |")
    for (_, code), items in sorted(groups.items()):
        rows.extend(["", f"### {code}", ""])
        for f in items:
            rows.append(f"- {label(f['card_id'])} ({f['count']}, {', '.join(f['phases'])}): "
                        f"{clean(f['sample_detail'])}")
    rows.extend(["", "## Card coverage", "", "| Card | Probe | Own turns | Findings |", "|---|---|---:|---|"])
    for cid in report["cards"]:
        probe = probes.get(cid, {})
        rows.append(f"| {label(cid)} | {probe.get('status', 'related')} | {probe.get('turns', '')} | "
                    f"{', '.join(by_card[cid])} |")
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decks", type=Path, default=ROOT / "exp/standard-decks-legend18.json")
    parser.add_argument("--engine-dll", type=Path, default=BUILD_DIR / "Experiment.dll")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--tokenizer", type=Path, default=STATEFIX_TOKENIZER)
    parser.add_argument("--cards-export", type=Path, default=ASSETS / "data/cards-export.json")
    parser.add_argument("--games-per-deck", type=int, default=2)
    parser.add_argument("--seed", type=int, default=6790000)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "exp/runs/deck-state-audit-legend18-fixed")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    if args.build:
        subprocess.run([DOTNET, "build", "exp/Experiment.csproj", "-c", "Release",
                        f"-p:SoloStone={ROOT / 'SoloStone'}", "-o", BUILD_DIR], check=True, cwd=ROOT)
    out = args.out_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    engine, samples = out / "engine_report.json", out / "samples.jsonl"
    subprocess.run([DOTNET, args.engine_dll.resolve(), "deck-state-audit", "--decks", args.decks.resolve(),
                    "--out", engine, "--sample-states", samples, "--games-per-deck", str(args.games_per_deck),
                    "--seed", str(args.seed)], check=True, cwd=ROOT)
    report = read_json(engine)
    tok = V62Tokenizer.load(args.tokenizer)
    verify_samples(report, tok, samples)
    check_tokenizer(report, tok, args.cards_export)
    counts = Counter(f["severity"] for f in report["findings"])
    report["finding_groups"] = dict(counts)
    (out / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "AUDIT_REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(f"{out}: {counts['ERROR']} error groups, {counts['WARN']} warning groups, "
          f"{counts['INFO']} info groups")
    return int(args.strict and counts["ERROR"] > 0)


if __name__ == "__main__":
    sys.exit(main())
