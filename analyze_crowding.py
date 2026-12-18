#!/usr/bin/env python3
"""Accuracy stratified by scene crowding.

The central argument for end-to-end detectors is that NMS mishandles crowded
scenes: it cannot distinguish a duplicate prediction from two genuinely
overlapping objects, so it deletes true positives exactly where objects are
dense. If that argument is right, the advantage of NMS-free models over
NMS-bearing ones should *widen* as scenes get more crowded.

Nobody appears to have tested that prediction directly. Aggregate COCO AP cannot
show it, because crowded images are a minority of the set and their contribution
is averaged away.

This script re-scores saved detections within crowding bins, so the comparison
costs no additional inference.

Usage
-----
    python run_accuracy.py --models all --save-detections
    python analyze_crowding.py --results results/ --out paper_assets/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_BINS = [(1, 5), (6, 10), (11, 20), (21, 50), (51, 10_000)]


def bin_label(lo: int, hi: int) -> str:
    return f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"


def image_object_counts(coco, img_ids) -> dict[int, int]:
    """Count non-crowd ground-truth instances per image."""
    counts = {}
    for img_id in img_ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
        counts[img_id] = len(anns)
    return counts


def evaluate_bin(coco, detections, img_ids):
    from pycocotools.cocoeval import COCOeval

    subset = [d for d in detections if d["image_id"] in set(img_ids)]
    if not subset or not img_ids:
        return None
    coco_dt = coco.loadRes(subset)
    ev = COCOeval(coco, coco_dt, iouType="bbox")
    ev.params.imgIds = list(img_ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]),
            "APS": float(ev.stats[3]), "n_images": len(img_ids)}


def bootstrap_gap(coco, detections_by_model, free, bear, img_ids, n_boot,
                  seed=0):
    """Bootstrap a CI for the group gap by resampling images within a bin.

    AP is not an average of per-image scores, so it cannot be bootstrapped by
    resampling scores; the whole evaluation has to be re-run on each resample.

    The subtlety that makes a naive implementation wrong: drawing with
    replacement produces repeated image ids, and COCOeval evaluates each id
    once. Appending an image's detections twice while evaluating it once turns
    the second copy into false positives and depresses AP. The symptom is a
    confidence interval that does not contain its own point estimate.

    Each draw therefore gets a fresh synthetic image id, with its ground-truth
    annotations and its detections cloned under that id, so a repeated image is
    genuinely a second independent image to the evaluator.
    """
    import contextlib
    import io
    import random

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not img_ids:
        return float("nan"), float("nan")

    models = list(free) + list(bear)
    base_imgs = {i: coco.loadImgs(i)[0] for i in img_ids}
    base_anns = {i: coco.loadAnns(coco.getAnnIds(imgIds=i, iscrowd=None))
                 for i in img_ids}
    categories = coco.loadCats(coco.getCatIds())

    dets_by = {}
    for key in models:
        per_img = {}
        for det in detections_by_model.get(key, []):
            per_img.setdefault(det["image_id"], []).append(det)
        dets_by[key] = per_img

    rng = random.Random(seed)
    gaps = []

    for _ in range(n_boot):
        sample = [rng.choice(img_ids) for _ in img_ids]

        images, anns, ann_id = [], [], 1
        det_map = {k: [] for k in models}
        for new_id, orig in enumerate(sample, start=1):
            img = dict(base_imgs[orig])
            img["id"] = new_id
            images.append(img)
            for a in base_anns[orig]:
                a2 = dict(a)
                a2["id"] = ann_id
                a2["image_id"] = new_id
                ann_id += 1
                anns.append(a2)
            for k in models:
                for det in dets_by[k].get(orig, []):
                    d2 = dict(det)
                    d2["image_id"] = new_id
                    det_map[k].append(d2)

        if not anns:
            continue

        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = {"images": images, "annotations": anns,
                          "categories": categories}
            gt.createIndex()

            scores = {}
            for k in models:
                if not det_map[k]:
                    continue
                ev = COCOeval(gt, gt.loadRes(det_map[k]), iouType="bbox")
                ev.params.imgIds = [im["id"] for im in images]
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
                scores[k] = 100 * float(ev.stats[0])

        a = [scores[k] for k in free if k in scores]
        c = [scores[k] for k in bear if k in scores]
        if a and c:
            gaps.append(sum(a) / len(a) - sum(c) / len(c))

    if not gaps:
        return float("nan"), float("nan")
    gaps.sort()
    lo = gaps[int(0.025 * len(gaps))]
    hi = gaps[min(len(gaps) - 1, int(0.975 * len(gaps)))]
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--ann-file",
                    default="data/coco/annotations/instances_val2017.json")
    ap.add_argument("--out", default="paper_assets")
    ap.add_argument("--min-bin", type=int, default=50,
                    help="minimum images per bin; smaller bins are merged "
                         "upward because they cannot support a claim")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="bootstrap resamples for a CI on the group gap "
                         "(200 is reasonable; costs a few minutes)")
    args = ap.parse_args()

    from pycocotools.coco import COCO

    coco = COCO(args.ann_file)

    # Fixed bin edges assume a distribution the dataset may not have. On COCO
    # val2017 the 51+ bin holds 5 images, which cannot support any claim; a
    # sign change there is noise, not a finding. Merge undersized bins upward
    # before scoring rather than reporting them and hoping the reader checks n.
    all_ids = sorted(coco.getImgIds())
    all_counts = image_object_counts(coco, all_ids)
    bins = list(DEFAULT_BINS)
    while len(bins) > 1:
        lo, hi = bins[-1]
        n_last = sum(1 for c in all_counts.values() if lo <= c <= hi)
        if n_last >= args.min_bin:
            break
        plo, phi = bins[-2]
        print(f"  merging bin {bin_label(lo, hi)} (n={n_last} < "
              f"{args.min_bin}) into {bin_label(plo, phi)}")
        bins = bins[:-2] + [(plo, hi)]
    globals()["DEFAULT_BINS"] = bins
    files = sorted(Path(args.results).glob("*__accuracy*.json"))
    if not files:
        raise SystemExit(f"no accuracy results in {args.results}; "
                         "run run_accuracy.py --save-detections first")

    table: dict[str, dict[str, float]] = {}
    bin_counts: dict[str, int] = {}
    bin_ids: dict[str, list] = {}
    detections_by_model: dict[str, list] = {}
    for path in files:
        data = json.loads(path.read_text())
        dets = data.get("accuracy", {}).get("detections")
        if not dets:
            print(f"  skip {path.name}: no saved detections "
                  "(re-run with --save-detections)")
            continue

        key = data["model"]
        img_ids = sorted({d["image_id"] for d in dets})
        counts = image_object_counts(coco, img_ids)
        print(f"\n=== {data.get('label', key)} ===")

        row, counts_row = {}, {}
        for lo, hi in DEFAULT_BINS:
            ids = [i for i, c in counts.items() if lo <= c <= hi]
            res = evaluate_bin(coco, dets, ids)
            if res:
                lbl = bin_label(lo, hi)
                row[lbl] = 100 * res["AP"]
                counts_row[lbl] = res["n_images"]
                bin_ids[lbl] = ids
                print(f"  {lbl:>7} objects/img  "
                      f"n={res['n_images']:5d}  AP={100*res['AP']:.1f}")
        table[key] = row
        bin_counts.update(counts_row)
        detections_by_model[key] = dets

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- group the models by whether they need NMS -----------------------
    from bench.registry import REGISTRY

    free = [k for k in table if REGISTRY.get(k) and REGISTRY[k].end_to_end
            and REGISTRY[k].year >= 2024]
    bear = [k for k in table if REGISTRY.get(k) and not REGISTRY[k].end_to_end]
    bins = [bin_label(lo, hi) for lo, hi in DEFAULT_BINS]

    gap_lines = []
    if free and bear:
        gap_lines.append("NMS-free (real-time DETR) vs NMS-bearing (YOLO)")
        gap_lines.append(f"  free   : {', '.join(sorted(free))}")
        gap_lines.append(f"  bearing: {', '.join(sorted(bear))}")
        gap_lines.append("")
        gap_lines.append(f"{'bin':>8} {'n_img':>6} {'NMS-free':>9} "
                         f"{'NMS-bear':>9} {'gap':>7}"
                         + ("  95% CI" if args.bootstrap else ""))
        for b in bins:
            a = sum(table[k][b] for k in free) / len(free)
            c = sum(table[k][b] for k in bear) / len(bear)
            line = (f"{b:>8} {bin_counts.get(b, 0):>6} {a:9.1f} {c:9.1f} "
                    f"{a - c:+7.2f}")
            if args.bootstrap:
                lo_ci, hi_ci = bootstrap_gap(
                    coco, detections_by_model, free, bear,
                    bin_ids.get(b, []), args.bootstrap)
                sig = "" if lo_ci <= 0 <= hi_ci else "  *"
                line += f"  [{lo_ci:+.2f}, {hi_ci:+.2f}]{sig}"
                # A CI that excludes its own point estimate is arithmetically
                # impossible for a correct bootstrap; surface it rather than
                # letting it be read as a narrow interval.
                if lo_ci == lo_ci and not (lo_ci <= a - c <= hi_ci):
                    line += "  <!> CI excludes point estimate - bootstrap invalid"
            gap_lines.append(line)
        gap_lines.append("")
        gap_lines.append("The standard argument for end-to-end detection "
                         "predicts this gap widens from top to bottom.")
        if args.bootstrap:
            gap_lines.append("* = 95% bootstrap CI excludes zero.")
        print("\n" + "\n".join(gap_lines))
        (out / "crowding_gap.txt").write_text("\n".join(gap_lines))

    (out / "crowding.json").write_text(json.dumps(
        {"ap": table, "n_images": bin_counts}, indent=2))

    lines = ["| Model | " + " | ".join(f"{b} obj" for b in bins) + " |",
             "|" + "|".join(["---"] * (len(bins) + 1)) + "|",
             "| _images in bin_ | "
             + " | ".join(f"_{bin_counts.get(b, 0)}_" for b in bins) + " |"]
    for key, row in table.items():
        lines.append("| " + key + " | "
                     + " | ".join(f"{row.get(b, float('nan')):.1f}" for b in bins)
                     + " |")
    (out / "crowding.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out/'crowding.md'}")
    print("\nInterpretation: if the NMS-free argument holds, the gap between the "
          "DETR-family models and the YOLO reference points should grow from the "
          "left column to the right. If it does not, that is a finding worth "
          "reporting, because it contradicts the field's standard justification.")


if __name__ == "__main__":
    main()
