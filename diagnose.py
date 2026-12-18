#!/usr/bin/env python3
"""Pinpoint why a model scores 0.0 AP.

An AP of exactly 0.0 across every metric means COCOeval ran and matched nothing.
There are only four ways that happens, and this script distinguishes them by
printing the actual intermediate values for one image:

  A. No detections survive the score threshold.
  B. Boxes are in the wrong coordinate space (normalized, wrong scale, xywh
     interpreted as xyxy, or transposed axes).
  C. Class names do not map to COCO category ids, so detections are discarded.
  D. Class ids map to the wrong categories, so boxes land on the wrong labels.

Usage
-----
    python diagnose.py --model yolo11l
    python diagnose.py --model yolo11l --image-id 139
    python diagnose.py --model all            # sweep every registered model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from bench import registry
from bench.accuracy import _normalize, build_name_to_catid


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def diagnose(key: str, coco, coco_root: str, img_id: int, precision: str,
             threshold: float) -> None:
    from PIL import Image

    print("\n" + "=" * 68)
    print(f"MODEL: {key}")
    print("=" * 68)

    try:
        adapter = registry.build(key, dtype=precision)
        adapter.load()
    except Exception as exc:
        print(f"  LOAD FAILED: {type(exc).__name__}: {exc}")
        return

    info = getattr(adapter, "loading_info", None)
    if info:
        miss = list(info.get("missing_keys") or [])
        unexp = list(info.get("unexpected_keys") or [])
        print(f"checkpoint: {len(miss)} missing, {len(unexp)} unexpected key(s)")
        for k in miss[:8]:
            print(f"    MISSING (randomly initialised): {k}")
        if len(miss) > 8:
            print(f"    ... and {len(miss) - 8} more")

    meta = coco.loadImgs(img_id)[0]
    image = Image.open(Path(coco_root) / meta["file_name"]).convert("RGB")
    H, W = meta["height"], meta["width"]
    print(f"image {img_id}: {meta['file_name']}  {W}x{H} (WxH)")

    gt = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
    gt_boxes = [(a["bbox"][0], a["bbox"][1],
                 a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3])
                for a in gt]
    gt_names = [coco.loadCats(a["category_id"])[0]["name"] for a in gt]
    print(f"ground truth: {len(gt)} objects -> {sorted(set(gt_names))[:8]}")

    # -- run the model -----------------------------------------------------
    cpu = adapter.preprocess([image])
    from collections.abc import Mapping
    if isinstance(cpu, Mapping):
        for k, v in cpu.items():
            if hasattr(v, "shape"):
                print(f"preprocess['{k}']: shape={tuple(v.shape)} dtype={v.dtype} "
                      f"range=[{float(v.min()):.3f}, {float(v.max()):.3f}]")
    outputs = adapter.forward(adapter.to_device(cpu))
    print(f"raw output type: {type(outputs).__name__}")
    if isinstance(outputs, (list, tuple)):
        for i, o in enumerate(outputs[:3]):
            if hasattr(o, "shape"):
                print(f"  output[{i}]: shape={tuple(o.shape)}")
    elif hasattr(outputs, "logits"):
        print(f"  logits {tuple(outputs.logits.shape)}, "
              f"boxes {tuple(outputs.pred_boxes.shape)}")

    if hasattr(adapter, "nms_source"):
        try:
            import ultralytics
            ver = ultralytics.__version__
        except Exception:
            ver = "?"
        print(f"NMS implementation: {adapter.nms_source} (ultralytics {ver})")

    res = adapter.postprocess(outputs, [(H, W)], threshold)[0]
    boxes, scores, labels = res["boxes"], res["scores"], res["labels"]
    n = len(scores)
    print(f"\n[A] detections above threshold {threshold}: {n}")
    if n == 0:
        print("    ==> CAUSE A: nothing survives the threshold. "
              "Check score activation (sigmoid vs softmax) and conf_thres.")
        return

    # -- B: coordinate space ----------------------------------------------
    x1, y1, x2, y2 = (boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3])
    print(f"\n[B] box ranges vs image {W}x{H}")
    print(f"    x: [{x1.min():.1f}, {x2.max():.1f}]   "
          f"y: [{y1.min():.1f}, {y2.max():.1f}]")
    widths, heights = (x2 - x1), (y2 - y1)
    print(f"    median box: {np.median(widths):.1f} x {np.median(heights):.1f} px "
          f"({100*np.median(widths)/W:.1f}% x {100*np.median(heights)/H:.1f}% of image)")

    if x2.max() <= 1.5 and y2.max() <= 1.5:
        print("    ==> CAUSE B: boxes look NORMALIZED (0-1). "
              "They are never scaled to pixels.")
    elif (widths < 0).any() or (heights < 0).any():
        print("    ==> CAUSE B: negative widths. Output is xywh being read as xyxy.")
    elif x2.max() > 3 * W or y2.max() > 3 * H:
        print(f"    ==> CAUSE B: boxes overflow the image. Likely scaled by the "
              f"wrong factor (model input was {getattr(adapter, 'imgsz', '?')}).")
    elif np.median(widths) < 0.02 * W and np.median(heights) < 0.02 * H:
        print("    ==> CAUSE B: boxes are microscopic. Scale factor applied "
              "in the wrong direction.")
    else:
        print("    box geometry looks plausible.")

    # -- C/D: label mapping ------------------------------------------------
    name_to_catid = build_name_to_catid(coco)
    print(f"\n[C] label mapping (top {min(8, n)} detections by score)")
    order = np.argsort(scores)[::-1][:8]
    unmapped = 0
    for i in order:
        raw = adapter.label_name(labels[i])
        cat = name_to_catid.get(_normalize(raw))
        if cat is None:
            unmapped += 1
        best = max((iou_xyxy(boxes[i], g) for g in gt_boxes), default=0.0)
        mark = "UNMAPPED" if cat is None else f"cat={cat}"
        print(f"    score={scores[i]:.3f}  id={int(labels[i]):>3}  "
              f"name={raw!r:<18} {mark:<12} best IoU vs GT={best:.3f}")

    all_names = {adapter.label_name(l) for l in labels}
    n_unmapped_total = sum(
        1 for nm in all_names if _normalize(nm) not in name_to_catid)
    if n_unmapped_total:
        print(f"    ==> CAUSE C: {n_unmapped_total}/{len(all_names)} distinct class "
              f"names do not match COCO names. These detections are discarded.")

    # -- D: classification head convention --------------------------------
    # DETR scores queries with softmax over (classes + a no-object class).
    # DAB-DETR, Deformable DETR, DINO and the RT-DETR family use sigmoid focal
    # loss with no no-object class. Decoding one convention with the other
    # misranks every query and shifts label indices, which shows up as very low
    # AP that survives only on large objects.
    if hasattr(outputs, "logits") and hasattr(outputs, "pred_boxes"):
        import torch

        logits = outputs.logits[0].float()          # (num_queries, num_labels)
        cfg = getattr(adapter.model, "config", None)
        n_lbl = logits.shape[-1]
        print(f"\n[D] classification head")
        print(f"    logits shape: {tuple(logits.shape)}  "
              f"config.num_labels={getattr(cfg, 'num_labels', '?')}  "
              f"len(id2label)={len(getattr(cfg, 'id2label', {}) or {})}")
        print(f"    processor: {type(adapter.processor).__name__}")

        def decode(scores, tag):
            flat = scores.flatten()
            top = flat.topk(min(10, flat.numel()))
            qi = (top.indices // n_lbl).tolist()
            li = (top.indices % n_lbl).tolist()
            best = 0.0
            for q, l in zip(qi[:5], li[:5]):
                box = outputs.pred_boxes[0, q].float().tolist()
                cx, cy, bw, bh = box
                xyxy = np.array([(cx - bw / 2) * W, (cy - bh / 2) * H,
                                 (cx + bw / 2) * W, (cy + bh / 2) * H])
                best = max(best, max((iou_xyxy(xyxy, g) for g in gt_boxes),
                                     default=0.0))
            names = []
            for l in li[:5]:
                try:
                    names.append(adapter.label_name(l))
                except Exception:
                    names.append(f"id{l}")
            print(f"    {tag:<8} top score={top.values[0]:.3f}  "
                  f"labels={names}")
            print(f"    {tag:<8} best IoU among top-5 boxes = {best:.3f}")
            return best

        iou_sig = decode(logits.sigmoid(), "sigmoid")
        iou_sm = decode(logits.softmax(-1)[:, :-1], "softmax")

        # Note: when one object dominates the image both conventions can find
        # it, so "similar" means inconclusive rather than proof of correctness.
        if max(iou_sig, iou_sm) < 0.3:
            print("    ==> neither convention localizes; fault is in box "
                  "decoding, not classification.")
        elif iou_sig > iou_sm + 0.15:
            print("    ==> this model is SIGMOID/focal-loss scored. If the "
                  "processor applies softmax, that is the bug.")
        elif iou_sm > iou_sig + 0.15:
            print("    ==> this model is SOFTMAX scored.")
        else:
            print("    both conventions localize similarly; not the fault.")

    # -- overall verdict ---------------------------------------------------
    ious = [max((iou_xyxy(b, g) for g in gt_boxes), default=0.0) for b in boxes[:50]]
    hits = sum(1 for v in ious if v >= 0.5)
    print(f"\n[VERDICT] {hits}/{len(ious)} of the top detections reach IoU>=0.5 "
          f"with any ground-truth box.")
    if hits == 0 and n_unmapped_total == 0:
        frac_w = float(np.median(widths)) / W
        frac_h = float(np.median(heights)) / H
        overflow = (x1.min() < -0.05 * W) or (x2.max() > 1.05 * W) or \
                   (y1.min() < -0.05 * H) or (y2.max() > 1.05 * H)
        print("    Boxes localize nothing despite correct labels.")
        if frac_w > 0.3 and frac_h > 0.3 and overflow:
            print("    Boxes are oversized AND overflow the frame while classes "
                  "are right: the class head loaded but the box head did not. "
                  "Check the 'checkpoint:' line above for missing keys.")
        else:
            print("    The fault is in preprocessing or box decoding, not in "
                  "label mapping.")
    elif hits > 0 and n_unmapped_total == 0:
        print("    Localization works and labels map. If AP is still 0, the fault "
              "is downstream: check category_id assignment and image_id keys.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--coco-root", default="data/coco/val2017")
    ap.add_argument("--ann-file",
                    default="data/coco/annotations/instances_val2017.json")
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "amp"])
    ap.add_argument("--threshold", type=float, default=0.001)
    args = ap.parse_args()

    from pycocotools.coco import COCO

    coco = COCO(args.ann_file)
    img_id = args.image_id or sorted(coco.getImgIds())[0]

    keys = registry.available() if args.model == "all" else args.model.split(",")
    failures = []
    for key in keys:
        try:
            diagnose(key, coco, args.coco_root, img_id, args.precision,
                     args.threshold)
        except Exception as exc:
            import traceback
            print(f"\n  DIAGNOSTIC CRASHED for {key}: "
                  f"{type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
            failures.append(key)

    if failures:
        print(f"\n{len(failures)} model(s) crashed during diagnosis: "
              f"{', '.join(failures)}")
        print("A crash here is a harness bug, not a model result.")


if __name__ == "__main__":
    sys.exit(main())
