"""Compare cross-deck eval_live outputs using independent seed clusters."""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

try:
    from scipy.stats import t
except ImportError:
    t = None

CONTROL5 = {"爆牌贼", "脏牧", "恩佐斯贼", "兆示鲜血K", "控制鲜血K"}


def check_stats(stats, path, count, partial):
    errors = stats.get("errors")
    if type(errors) is not int or errors < 0 or (errors and not partial):
        raise ValueError(f"{path}: errors={errors}")
    if stats.get("games", count) != count:
        raise ValueError(f"{path}: game count mismatch")


def load_arm(directory, partial=False):
    directory = Path(directory)
    games = {}
    for path in sorted((directory / "shards").glob("*.json")):
        shard = json.loads(path.read_bytes())
        rows = shard["rows"]
        check_stats(shard["rollout_summary"], path, len(rows), partial)
        for r in rows:
            key = r["Seed"], r["Seat"], r["Swap"]
            decks = r["Primary"], r["Opponent"]
            if (any(type(x) is not int for x in (*key, r["Winner"]))
                    or key[1] not in (1, 2) or key[2] not in (0, 1)
                    or r["Winner"] not in (0, 1, 2)
                    or not all(isinstance(d, str) and d.strip() for d in decks)):
                raise ValueError(f"{path}: invalid row at {key}")
            if key in games:
                raise ValueError(f"{path}: duplicate {key}")
            # Swap changes the decks, not the learner's seat or role.
            score = .5 if not r["Winner"] else float(r["Winner"] == r["Seat"])
            games[key] = (*decks, score)
    seeds = {k[0] for k in games}
    if not games or len(games) != 4 * len(seeds):
        raise ValueError(f"{directory}: expected four games per seed and nonempty input")
    path = directory / "summary.json"
    if not partial or path.exists():
        summary = json.loads(path.read_bytes())
        check_stats(summary.get("stats", summary), path, len(games), partial)
        if not partial and "seeds" in summary:
            first = summary.get("first", min(seeds))
            if len(seeds) != summary["seeds"] or min(seeds) != first or max(seeds) != first + len(seeds) - 1:
                raise ValueError(f"{path}: seed range mismatch")
    return games


def pvalue(x, df):
    """Two-sided Student tail; fallback integrates cos(theta)**(df-1) by recurrence."""
    if t is not None:
        return float(2 * t.sf(abs(x), df))
    angle = math.atan2(abs(x), math.sqrt(df))
    s, c = math.sin(angle), math.cos(angle)
    central = 2 * angle / math.pi if df % 2 else s
    term = 2 * s * c / math.pi if df % 2 else s * c * c / 2
    for k in range(1 if df % 2 else 2, df, 2):
        central += term
        term *= c * c * (k + 1) / (k + 2)
    return max(0., 1 - central)


@lru_cache(None)
def critical(df):
    if t is not None:
        return float(t.ppf(.975, df))
    lo, hi = 0., 13.
    for _ in range(48):
        mid = (lo + hi) / 2
        if pvalue(mid, df) > .05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def estimate(clusters, null=0.):
    """Ratio of totals; include zero-denominator seeds in the linearized SE."""
    n = len(clusters)
    total = sum(b for a, b in clusters)
    mean = sum(a for a, b in clusters) / total if total else None
    result = dict(seeds=n, games=total, mean=mean, se=None, ci95=None, p=None)
    if total and n > 1:
        ss = math.fsum((a - mean * b) ** 2 for a, b in clusters)
        se = math.sqrt(n / (n - 1) * ss) / total
        margin = critical(n - 1) * se
        p = pvalue((mean - null) / se, n - 1) if se else float(mean == null)
        result.update(se=se, ci95=[mean - margin, mean + margin], p=p)
    return result


def changes(values):
    return dict(improved=sum(x > 0 for x in values), worsened=sum(x < 0 for x in values),
                unchanged=sum(x == 0 for x in values))


def summarize(games, ref=None):
    if ref is not None and games.keys() != ref.keys():
        raise ValueError("paired key mismatch")
    seeds = sorted({k[0] for k in games})
    groups = {g: {s: [0., 0] for s in seeds}
              for g in ("overall", "seat1", "seat2", "control5", "other13",
                        "opp_control5", "opp_other13")}
    diffs = []
    for key, (primary, opponent, score) in games.items():
        seed, seat, swap = key
        if ref is not None:
            if (primary, opponent) != ref[key][:2]:
                raise ValueError(f"Primary/Opponent mismatch at {key}")
            score -= ref[key][2]
            diffs.append(score)
        for group in ("overall", f"seat{seat}",
                      "control5" if primary in CONTROL5 else "other13",
                      "opp_control5" if opponent in CONTROL5 else "opp_other13"):
            pair = groups[group][seed]
            pair[0] += score
            pair[1] += 1
    result = {g: estimate(rows.values(), .5 if ref is None else 0.) for g, rows in groups.items()}
    if ref is not None:
        result["changes"] = dict(games=changes(diffs),
                                 seeds=changes([a for a, b in groups["overall"].values()]))
    return result


def show(label, report):
    print(label)
    print("group       seeds  games     mean       SE             95% CI        p")
    for group, row in report.items():
        if group == "changes":
            for unit, counts in row.items():
                print(unit, *(f"{k}={v}" for k, v in counts.items()))
            continue
        ci = row["ci95"]
        interval = "[%.4f, %.4f]" % tuple(ci) if ci else "NA"
        def fmt(k):
            return "NA" if row[k] is None else f"{row[k]:.5g}"
        print(f"{group:10} {row['seeds']:6} {row['games']:6} {fmt('mean'):>8} "
              f"{fmt('se'):>8} {interval:>20} {fmt('p'):>8}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--ref")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--allow-partial", action="store_true",
                        help="allow missing summary or reported errors; still require complete paired seeds")
    args = parser.parse_args(argv)
    arms = {}
    try:
        for spec in args.arm:
            name, _, path = spec.partition("=")
            if not name.strip() or not path or name in arms:
                parser.error(f"invalid or duplicate arm: {spec}")
            arms[name] = load_arm(path, args.allow_partial)
        ref = args.ref if args.ref is not None else next(iter(arms))
        if ref not in arms:
            parser.error(f"unknown reference: {ref}")
        rates = {k: summarize(v) for k, v in arms.items()}
        paired = {k: summarize(v, arms[ref]) for k, v in arms.items() if k != ref}
        if args.json_out:
            data = dict(ref=ref, arms=rates, paired=paired, allow_partial=args.allow_partial)
            args.json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                                     encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    for name, report in rates.items():
        show(f"{name} (p vs 0.5)", report)
    for name, report in paired.items():
        show(f"{name} - {ref} (p vs 0)", report)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
