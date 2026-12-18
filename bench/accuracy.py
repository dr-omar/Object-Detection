"""COCO val2017 accuracy evaluation.

Every model is scored through one `COCOeval` call with one set of detections
converted the same way, so differences reflect the models rather than differences
in evaluation code.

Size-stratified metrics are mandatory here, not optional. Small-object accuracy
is the specific weakness the whole DETR line has been trying to repair, and
headline AP averages it away.

Category mapping is done by class *name* against the annotation file rather than
by index. Detectors in this family disagree on label indexing: some emit the
91-entry COCO id space with gaps, others a contiguous 80-class space. Mapping by
index silently mislabels predictions and depresses AP in a way that looks like a
model difference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

METRIC_NAMES = [
    "AP", "AP50", "AP75", "APS", "APM", "APL",
    "AR1", "AR10", "AR100", "ARS", "ARM", "ARL",
]


# Detectors in this family disagree on class *spelling*, not just indexing.
# The RT-DETR family ships PASCAL VOC names for six COCO categories. Mapping by
# name without these aliases silently discards every detection in those classes,
# understating AP by several points with no error raised.
ALIASES = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "sofa": "couch",
    "tvmonitor": "tv",
    "tv monitor": "tv",
    "television": "tv",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "cellphone": "cell phone",
    "mobile phone": "cell phone",
    "remote control": "remote",
    "wineglass": "wine glass",
    "hotdog": "hot dog",
    "teddybear": "teddy bear",
    "hairdrier": "hair drier",
    "hair dryer": "hair drier",
    "tennis racquet": "tennis racket",
    "sportsball": "sports ball",
    "trafficlight": "traffic light",
    "firehydrant": "fire hydrant",
    "stopsign": "stop sign",
    "parkingmeter": "parking meter",
}


def _normalize(name: str) -> str:
    base = name.lower().strip().replace("_", " ").replace("-", " ")
    base = " ".join(base.split())
    return ALIASES.get(base, base)


def build_name_to_catid(coco) -> dict[str, int]:
    """Index COCO categories by normalized name, and by space-stripped name.

    The space-stripped index catches concatenations ("diningtable") that no
    alias list would exhaustively cover.
    """
    lookup: dict[str, int] = {}
    for c in coco.loadCats(coco.getCatIds()):
        canon = _normalize(c["name"])
        lookup[canon] = c["id"]
        lookup[canon.replace(" ", "")] = c["id"]
    return lookup


def evaluate(adapter, coco_root: str, ann_file: str, limit: int | None = None,
             threshold: float = 0.001, max_dets: int = 100,
             image_size: int | None = None,
             progress_every: int = 250,
             return_detections: bool = False) -> dict[str, Any]:
    """Run the model over val2017 and score it.

    `image_size`, when set, forces a fixed square resize so that accuracy is
    measured under the same input condition as latency. Leaving it unset uses
    each model's native preprocessing, which reproduces published numbers but
    makes accuracy and latency non-comparable across models. Report which was
    used; do not mix them in one table.
    """
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(ann_file)
    name_to_catid = build_name_to_catid(coco)
    img_ids = sorted(coco.getImgIds())
    if limit:
        img_ids = img_ids[:limit]

    detections: list[dict] = []
    unmapped: set[str] = set()

    for n, img_id in enumerate(img_ids):
        meta = coco.loadImgs(img_id)[0]
        path = Path(coco_root) / meta["file_name"]
        image = Image.open(path).convert("RGB")
        orig_h, orig_w = meta["height"], meta["width"]

        if image_size is not None:
            image = image.resize((image_size, image_size))

        inputs = adapter.to_device(adapter.preprocess([image]))
        outputs = adapter.forward(inputs)
        result = adapter.postprocess(outputs, [(orig_h, orig_w)], threshold)[0]

        order = result["scores"].argsort()[::-1][:max_dets]
        for idx in order:
            x1, y1, x2, y2 = [float(v) for v in result["boxes"][idx]]
            name = _normalize(adapter.label_name(result["labels"][idx]))
            cat_id = name_to_catid.get(name) or name_to_catid.get(
                name.replace(" ", ""))
            if cat_id is None:
                unmapped.add(name)
                continue
            detections.append({
                "image_id": int(img_id),
                "category_id": int(cat_id),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(result["scores"][idx]),
            })

        if progress_every and (n + 1) % progress_every == 0:
            print(f"  {n + 1}/{len(img_ids)} images", flush=True)

    if not detections:
        raise RuntimeError(
            "no detections produced; check the score threshold and label mapping")

    coco_dt = coco.loadRes(detections)
    ev = COCOeval(coco, coco_dt, iouType="bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    metrics = {k: float(v) for k, v in zip(METRIC_NAMES, ev.stats)}
    out = {
        "metrics": metrics,
        "n_images": len(img_ids),
        "n_detections": len(detections),
        "image_size_forced": image_size,
        "score_threshold": threshold,
        "unmapped_labels": sorted(unmapped),
    }
    if return_detections:
        out["detections"] = detections
    return out


def save(result: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
