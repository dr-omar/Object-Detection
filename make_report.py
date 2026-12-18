#!/usr/bin/env python3
"""Generate the paper's tables and Pareto figure from result JSON.

    python make_report.py --results results/ --out paper_assets/

Writes table_accuracy.tex, table_latency.tex, tables.md, and pareto.pdf, plus
separation notes stating which orderings the confidence intervals actually
support. Paste the .tex files into the manuscript rather than retyping numbers.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bench import report
from bench.registry import REGISTRY


def merge_repeats(results_dir: Path) -> dict[str, dict]:
    """Group per-repeat latency files and collect medians for CI computation."""
    merged: dict[str, dict] = defaultdict(dict)
    repeats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    repeats_model: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    accuracy_files: dict[str, list[str]] = {}
    skipped_excluded: set[str] = set()

    for path in sorted(results_dir.glob("*.json")):
        if path.name == "environment.json":
            continue
        data = json.loads(path.read_text())
        key = data.get("model")
        if not key:
            continue
        # An excluded model can still have result files on disk from before the
        # exclusion. Drop them here so the table's model count matches the
        # paper's stated model count.
        spec = REGISTRY.get(key)
        if spec is not None and spec.excluded:
            skipped_excluded.add(key)
            continue
        if "accuracy" in data:
            # Several accuracy runs can exist per model: subset smoke tests,
            # precision ablations, and runs from before a bug was fixed.
            # Rank by coverage first, then recency. Recency matters because a
            # stale result from a broken run has the same n_images as the fixed
            # one and would otherwise win on filename order alone.
            cand = (data["accuracy"].get("n_images", 0), path.stat().st_mtime)
            prev = merged[key].get("_acc_rank")
            if prev is None or cand > prev:
                merged[key]["accuracy"] = data["accuracy"]
                merged[key]["accuracy_source"] = path.name
                merged[key]["_acc_rank"] = cand
            accuracy_files.setdefault(key, []).append(path.name)
        if "latency" in data:
            merged[key].setdefault("latency", {}).update(data["latency"])
            for config, block in data["latency"].items():
                repeats[key][config].append(block["end_to_end"]["median_ms"])
                repeats_model[key][config].append(block["model_only"]["median_ms"])

    for key, per_config in repeats.items():
        merged[key]["repeats"] = {c: v for c, v in per_config.items()}
    for key, per_config in repeats_model.items():
        merged[key]["repeats_model"] = {c: v for c, v in per_config.items()}

    # Surface shadowed runs. A stale file silently outranking a fresh one is
    # indistinguishable from a broken model in the final table.
    for key, files in accuracy_files.items():
        if len(files) > 1:
            chosen = merged[key].get("accuracy_source")
            ignored = [f for f in files if f != chosen]
            print(f"  NOTE {key}: {len(files)} accuracy files; using {chosen}")
            for f in ignored:
                print(f"       ignoring {f}")

    for key in sorted(skipped_excluded):
        print(f"  NOTE ignoring on-disk results for excluded model '{key}'")

    for data in merged.values():
        data.pop("_acc_rank", None)
    return dict(merged)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper_assets")
    ap.add_argument("--config", default="bs1_fp16")
    ap.add_argument("--compare", nargs=2, action="append", default=[],
                    metavar=("A", "B"),
                    help="check whether two models are actually separated")
    args = ap.parse_args()

    results = merge_repeats(Path(args.results))
    if not results:
        raise SystemExit(f"no results found in {args.results}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    (out / "table_validation.tex").write_text(report.validation_table(results))
    (out / "table_accuracy.tex").write_text(report.accuracy_table(results))
    (out / "table_latency.tex").write_text(
        report.latency_table(results, config=args.config))
    (out / "tables.md").write_text(
        "## Validation vs published\n\n"
        + report.validation_table(results, fmt="markdown")
        + "\n\n## Accuracy\n\n" + report.accuracy_table(results, fmt="markdown")
        + "\n\n## Latency, memory, energy\n\n"
        + report.latency_table(results, config=args.config, fmt="markdown") + "\n")

    excl = report.exclusion_notes()
    if excl:
        print("\nExcluded models:")
        for line in excl:
            print("  " + line)
        (out / "exclusions.txt").write_text("\n".join(excl))

    consistency = report.consistency_check(results)
    if consistency:
        print("\nEVALUATION CONSISTENCY:")
        for line in consistency:
            print("  " + line)
        (out / "consistency_check.txt").write_text("\n".join(consistency))

    checks = report.sanity_check(results)
    if checks:
        print("\nSanity check against published AP:")
        for line in checks:
            print("  " + line)
        (out / "sanity_check.txt").write_text("\n".join(checks))
        broken = [c for c in checks if c.startswith("BROKEN")]
        if broken:
            print(f"\n  {len(broken)} model(s) are broken. Fix them with "
                  f"diagnose.py before using any of these tables.")

    stability = report.stability_check(results, config=args.config)
    if stability:
        print("\nLatency stability across repeats:")
        for line in stability:
            print("  " + line)
        (out / "stability_check.txt").write_text("\n".join(stability))
        bad = [s for s in stability if s.strip().startswith(("UNSTABLE", "THIN"))]
        if bad:
            print(f"\n  {len(bad)} model(s) have unusable latency data. "
                  f"Lock clocks, close other GPU consumers, and re-run.")

    plot = report.pareto_plot(results, out / "pareto.pdf", config=args.config)
    report.pareto_plot(results, out / "pareto_model_only.pdf",
                       config=args.config, metric="model_only")

    notes = []
    for a, b in args.compare:
        notes.append(report.significance_note(results, a, b, config=args.config))
    if notes:
        (out / "separation_notes.txt").write_text("\n".join(notes))

    n_repeats = {
        k: len(v.get("repeats", {}).get(args.config, []))
        for k, v in results.items()
    }
    print(f"models: {len(results)}")
    print(f"repeats per model ({args.config}): {n_repeats}")
    for k, n in n_repeats.items():
        if 0 < n < 3:
            print(f"  NOTE: {k} has {n} repeat(s); at least 3 are needed "
                  f"for a confidence interval.")
    print(f"wrote tables to {out}")
    if plot:
        print(f"wrote {plot}")
    for note in notes:
        print(f"  - {note}")


if __name__ == "__main__":
    main()
