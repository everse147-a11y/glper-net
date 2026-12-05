"""Check published point estimates from per-image scores using Python 3's standard library."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    if not path.exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def metrics(records):
    """Input tuples are (label, score or None, decision, reviewed). Units are percentages."""
    n_real = sum(label == 0 for label, *_ in records)
    n_fake = len(records) - n_real
    true_neg = sum(y == 0 and d == 0 for y, _, d, _ in records)
    true_pos = sum(y == 1 and d == 1 for y, _, d, _ in records)
    result = dict(ba=50 * (true_neg / n_real + true_pos / n_fake),
                  review=100 * sum(row[3] for row in records) / len(records))
    if records[0][1] is None:
        assert all(r[1] is None for r in records), "Mixed scored and decision-only predictions"
        return result
    bins = defaultdict(lambda: [0, 0])
    for label, score, _, _ in records:
        if score is None or not math.isfinite(score):
            raise ValueError("Missing or nonfinite ranking score")
        bins[score][label] += 1
    seen_neg = wins = 0
    for score in sorted(bins):
        neg, pos = bins[score]
        wins += pos * (seen_neg + neg / 2)
        seen_neg += neg
    found = seen = area = 0
    for score in sorted(bins, reverse=True):
        neg, pos = bins[score]
        found += pos
        seen += neg + pos
        area += (pos / n_fake) * (found / seen)
    result.update(auroc=100 * wins / (n_real * n_fake), ap=100 * area)
    return result


def average(dicts):
    return {k: mean(d[k] for d in dicts) for k in dicts[0]}


def add(checks, key, expected, value):
    expected = float(expected)
    value = float(value)
    delta = abs(expected - value)
    checks.append(dict(comparison=key, archived=expected, recomputed=value, absolute_difference=delta,
                       passed=math.isfinite(delta) and delta < 1e-8))


def replay_heads(folder, checks):
    prefix = "three_arm_" if folder.name == "r42" else ""
    buckets = defaultdict(list)
    for r in read(folder / (prefix + "predictions.csv")):
        identity = r.get("group") or r.get("groups") or (r["split"] + "/" + r["view"])
        value = (int(r["label"]), float(r.get("logit") or r["score"]), int(r["prediction"]), False)
        for g in identity.split("|"):
            buckets[g, r["method"], r["seed"]].append(value)
    by = defaultdict(list)
    for (g, m, _), rows in buckets.items():
        by[g, m].append(metrics(rows))
    avg = {k: average(records) for k, records in by.items()}
    for r in read(folder / (prefix + "summary.csv")):
        g = r.get("group") or (r["split"] + "/" + r["view"])
        m = r["method"]
        if (g, m) in avg:
            row = avg[g, m]
        elif g.endswith(("/two_views", "/two_views_mean")):
            group = g.rsplit("/", 1)[0]
            row = average([avg[group + "/" + v, m] for v in ("native", "standardized")])
        else:
            raise ValueError(f"{folder.name}: no predictions for {g}/{m}")
        for metric in ("auroc", "ap", "ba"):
            expected = r[metric] if metric in r else r[metric + "_pct_mean"]
            add(checks, f"{folder.parts[-2]}/{folder.name}/{g}/{m}/{metric}", expected, row[metric])


def replay_uploads(folder, checks):
    by = defaultdict(list)
    for r in read(folder / "expanded_predictions.csv"):
        key = tuple(r[k] for k in ("cohort", "view", "operating_point", "method", "seed"))
        by[key].append((int(r["label"]), float(r["score"]) if r["score"] else None, int(r["decision"]),
                        r["reviewed"].lower() == "true"))
    seed_stats = defaultdict(list)
    for k, rows in by.items():
        seed_stats[k[:-1]].append(metrics(rows))
    avg = {k: average(ds) for k, ds in seed_stats.items()}
    for r in read(folder / "mean_metrics.csv"):
        c, v, o, m = (r[x] for x in ("cohort", "view", "operating_point", "method"))
        if v == "processed_mean":
            row = average([avg[c, f"L{edge}_Q{q}", o, m] for edge in (512, 1024) for q in (95, 75, 50)])
        else:
            row = avg[c, v, o, m]
        for metric in ("auroc", "ap", "ba", "review"):
            target = r[metric + "_pct"]
            if target:
                add(checks, f"r44/{c}/{v}/{o}/{m}/{metric}", target, row[metric])


def replay_review(folder, checks):
    by = defaultdict(list)
    for r in read(folder / "predictions.csv"):
        by[r["cohort"], r["seed"]].append(r)
    for r in read(folder / "mean_metrics.csv"):
        c, m = r["cohort"], r["method"]
        avg = []
        for (cohort, _), rows in by.items():
            if cohort != c:
                continue
            route = m.split("_")[0]
            rec = [(int(v["label"]), None, int(v[m + "_decision"]), int(v[route + "_review"])
                    if m not in ("old", "recal") else 0) for v in rows]
            avg.append(metrics(rec))
        stats = average(avg)
        for metric in ("ba", "review"):
            add(checks, f"r43/{c}/{m}/{metric}", r[metric + "_pct"], stats[metric])


def replay_timing(folder, checks):
    by = defaultdict(list)
    for r in read(folder / "timing_requests.csv"):
        by[r["cohort"], r["view"], r["method"]].append(r)
    for r in read(folder / "cost_summary.csv"):
        c, v, m = (r[k] for k in ("cohort", "view", "method"))
        values = by[c, v, m]
        sorted_ms = sorted(float(x["ms"]) for x in values)
        idx = (len(sorted_ms) - 1) * 0.95
        lo = int(idx)
        p95 = sorted_ms[lo] + (idx - lo) * (sorted_ms[math.ceil(idx)] - sorted_ms[lo])
        checks_for_row = dict(requests=len(values), unique_images=len({x["image_id"] for x in values}),
                              mean_ms=mean(sorted_ms), p95_ms=p95,
                              peak_allocated_gib=max(float(x["peak_allocated_gib"]) for x in values),
                              review_pct=100 * mean(int(x["reviewed"]) for x in values))
        full_ms = mean(float(x["ms"]) for x in by[c, v, "DOUBLE_LOCAL"])
        checks_for_row["mean_time_saved_vs_double_pct"] = 100 * (1 - mean(sorted_ms) / full_ms)
        for metric, value in checks_for_row.items():
            add(checks, f"r44/time/{c}/{v}/{m}/{metric}", r[metric], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="release data directory")
    parser.add_argument("--out", type=Path, default=Path("replay-output"), help="report directory")
    args = parser.parse_args()
    checks = []
    for group in ("r30/confirmation29", "r30/nearest_common", "r40", "r41", "r42"):
        replay_heads(args.data / group, checks)
    replay_uploads(args.data / "r44/analysis", checks)
    legacy_count = len(checks)
    if legacy_count != 1629:
        raise ValueError(f"Expected 1629 primary comparisons; found {legacy_count}")
    for group in ("r31/confirmation29", "r31/historical7"):
        replay_heads(args.data / group, checks)
    replay_review(args.data / "r43", checks)
    replay_timing(args.data / "r44/benchmark", checks)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "checks.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=checks[0])
        writer.writeheader()
        writer.writerows(checks)
    result = dict(status="passed" if all(r["passed"] for r in checks) else "failed", checks=len(checks),
                  primary_archive_checks=legacy_count, maximum_absolute_difference=max(r["absolute_difference"] for r in checks),
                  scope="Point estimates and stored-request timing summaries. Bootstrap intervals are provided as archived estimates.")
    message = json.dumps(result, indent=2)
    (args.out / "summary.json").write_text(message + "\n", encoding="utf-8")
    print(message)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
