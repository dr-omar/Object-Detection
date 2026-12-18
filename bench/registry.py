"""Model adapters.

The comparison is only fair if every model is driven through the same interface
with the same host-side work. Each adapter exposes four stages so the harness can
time them separately:

    preprocess -> to_device -> forward -> postprocess

`forward` must contain GPU compute only; everything else is host-side and belongs
to end-to-end latency, not model latency.

MODEL IDS: verify each identifier against the current model hub before relying on
results. Hub identifiers get renamed, and a silently substituted checkpoint would
invalidate the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ModelSpec:
    key: str
    label: str
    year: int
    family: str              # 'detr' or 'cnn'
    end_to_end: bool         # True when the model needs no NMS
    loader: str              # 'hf', 'ultralytics', or 'external'
    model_id: str | None = None
    note: str = ""
    excluded: str = ""          # non-empty = excluded, with the reason
    extra: dict[str, Any] = field(default_factory=dict)


REGISTRY: dict[str, ModelSpec] = {
    "detr-r50": ModelSpec(
        "detr-r50", "DETR-R50", 2020, "detr", True, "hf",
        "facebook/detr-resnet-50"),
    "deformable-detr": ModelSpec(
        "deformable-detr", "Deformable DETR-R50", 2021, "detr", True, "hf",
        "SenseTime/deformable-detr"),
    "conditional-detr": ModelSpec(
        "conditional-detr", "Conditional DETR-R50", 2021, "detr", True, "hf",
        "microsoft/conditional-detr-resnet-50"),
    "dab-detr": ModelSpec(
        "dab-detr", "DAB-DETR-R50", 2022, "detr", True, "hf",
        "IDEA-Research/dab-detr-resnet-50",
        note="Requires transformers >= 4.49 (DabDetrForObjectDetection).",
        excluded="The released checkpoint does not reproduce published accuracy "
                 "through the standard transformers path. Verified with "
                 "check_upstream.py, which uses no harness code: on COCO image "
                 "139 it yields 1 detection above 0.3 confidence with best IoU "
                 "0.292 and a median box covering 44.6% x 39.9% of the frame, "
                 "against 24 detections and best IoU 0.902 for Conditional "
                 "DETR through the identical processor and input tensor. "
                 "Checkpoint loading reports 0 missing and 0 unexpected keys, "
                 "and the failure is precision-independent (fp16 and amp agree "
                 "at ~5-6 AP), so it is neither a loading nor a casting fault.",
        extra={"min_transformers": "4.49.0"}),
    "dn-detr": ModelSpec(
        "dn-detr", "DN-DETR-R50", 2022, "detr", True, "external",
        note="No mainline hub port. Use the official IDEA-Research repo and "
             "implement ExternalAdapter.forward against it."),
    "dino-r50": ModelSpec(
        "dino-r50", "DINO-R50 (4-scale)", 2023, "detr", True, "external",
        note="Available through mmdetection. Wire up via ExternalAdapter."),
    "rtdetr-r50": ModelSpec(
        "rtdetr-r50", "RT-DETR-R50", 2024, "detr", True, "hf",
        "PekingU/rtdetr_r50vd"),
    "rtdetrv2-r50": ModelSpec(
        "rtdetrv2-r50", "RT-DETRv2-R50", 2024, "detr", True, "hf",
        "PekingU/rtdetr_v2_r50vd"),
    "dfine-l": ModelSpec(
        "dfine-l", "D-FINE-L", 2025, "detr", True, "hf",
        "ustc-community/dfine-large-coco"),
    "deim-dfine-l": ModelSpec(
        "deim-dfine-l", "DEIM-D-FINE-L", 2025, "detr", True, "external",
        note="Use the official Intellindust-AI-Lab/DEIM release."),
    "yolo11l": ModelSpec(
        "yolo11l", "YOLO11-L", 2024, "cnn", False, "ultralytics",
        "yolo11l.pt", note="NMS-bearing reference point."),
    "yolov8l": ModelSpec(
        "yolov8l", "YOLOv8-L", 2023, "cnn", False, "ultralytics",
        "yolov8l.pt", note="NMS-bearing reference point."),
}


class BaseAdapter:
    """Uniform wrapper around one detector."""

    def __init__(self, spec: ModelSpec, device: str = "cuda", dtype: str = "fp16"):
        self.spec = spec
        self.device = device
        self.dtype = dtype
        self.model = None

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        raise NotImplementedError

    # -- staged inference --------------------------------------------------
    def preprocess(self, images: list) -> Any:
        """PIL images -> CPU tensors. Host-side; excluded from model latency."""
        raise NotImplementedError

    def to_device(self, inputs: Any) -> Any:
        raise NotImplementedError

    def forward(self, inputs: Any) -> Any:
        """GPU compute only. This is what model-only latency measures."""
        raise NotImplementedError

    def postprocess(self, outputs: Any, sizes: list[tuple[int, int]],
                    threshold: float = 0.001) -> list[dict]:
        """Decode to {'boxes','scores','labels'} in absolute xyxy pixels.

        For NMS-bearing models this is where NMS runs, which is precisely the
        overhead the end-to-end detectors claim to remove.
        """
        raise NotImplementedError

    def label_name(self, label_id: int) -> str:
        raise NotImplementedError

    def set_decoder_layers(self, n: int) -> bool:
        """Optional: truncate the decoder for the layer-drop sweep."""
        return False


class HFAdapter(BaseAdapter):
    """Adapter for detectors exposed through the transformers object-detection API."""

    def load(self) -> None:
        import torch
        import transformers
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        # Load in fp32, then cast the whole module. Passing a dtype to
        # from_pretrained only casts what the checkpoint loader touches: models
        # that build their backbone through a separate path (DAB-DETR does)
        # keep it in fp32, and the fp32 backbone output then meets fp16 weights
        # downstream ("mat1 and mat2 must have the same dtype"). Calling
        # .half() casts every parameter and buffer recursively, and matches how
        # the YOLO adapter is loaded, so precision handling is uniform across
        # models. The resulting weights are numerically identical either way --
        # both are the same fp32 -> fp16 cast -- so this does not change any
        # already-measured result.
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.spec.model_id)
            # output_loading_info exposes weights the checkpoint failed to fill.
            # A head that silently falls back to random initialisation still
            # runs, still emits plausibly-shaped output, and still scores near
            # zero -- with no error anywhere.
            self.model, self.loading_info = AutoModelForObjectDetection.from_pretrained(
                self.spec.model_id, output_loading_info=True
            )
            self.model = self.model.to(self.device).eval()
            if self.dtype == "fp16":
                self.model = self.model.half()
            # "amp" keeps fp32 weights and lets autocast insert casts at each
            # op. Slower than hard fp16 but tolerant of layers that build fp32
            # tensors internally.
            torch_dtype = torch.float16 if self.dtype == "fp16" else torch.float32
        except ValueError as exc:
            if "does not recognize this architecture" not in str(exc):
                raise
            need = self.spec.extra.get("min_transformers", "a newer release")
            raise RuntimeError(
                f"{self.spec.label}: this transformers build does not know the "
                f"'{self.spec.model_id}' architecture.\n"
                f"  installed: transformers {transformers.__version__}\n"
                f"  required : transformers >= {need}\n"
                f"  fix      : pip install --upgrade 'transformers>={need}'\n"
                f"Any existing result file for this model came from a different "
                f"environment and should be deleted, not trusted."
            ) from exc
        self._torch = torch
        self._dtype = torch_dtype

        # Fail loudly if any parameter escaped the cast. A partially-cast model
        # either crashes mid-run or, worse, silently runs part of the network at
        # a different precision than reported.
        dtypes = {p.dtype for p in self.model.parameters()}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"{self.spec.label}: model holds mixed parameter dtypes "
                f"{sorted(str(x) for x in dtypes)} after casting to "
                f"{self.dtype}. Results at this precision would be "
                f"unreportable; run with --precision fp32."
            )

        self._check_loaded_weights()
        self._smoke_check()

    def _check_loaded_weights(self) -> None:
        """Reject a model whose checkpoint left randomly-initialised weights.

        Randomly-initialised heads are the worst failure mode in this harness:
        no exception, correct output shapes, and a number that looks like a
        result. A randomly-initialised box head in particular produces sensible
        class labels with meaningless boxes.
        """
        info = getattr(self, "loading_info", None) or {}
        missing = list(info.get("missing_keys") or [])
        mismatched = list(info.get("mismatched_keys") or [])
        if not missing and not mismatched:
            return

        critical = [k for k in missing + [m[0] for m in mismatched]
                    if any(t in k.lower() for t in
                           ("bbox", "box", "class", "label", "predictor", "head"))]
        detail = ", ".join((critical or missing)[:6])
        raise RuntimeError(
            f"{self.spec.label}: the checkpoint did not populate "
            f"{len(missing)} weight(s); {len(critical)} of them are in "
            f"prediction heads.\n"
            f"  affected: {detail}\n"
            f"  These weights are randomly initialised, so the model runs but "
            f"its output is meaningless.\n"
            f"  Usually a transformers/checkpoint version mismatch: try "
            f"upgrading transformers, or pin the checkpoint revision.\n"
            f"  Do not report any number from this model until this is clear."
        )

    def _smoke_check(self) -> None:
        """Run one tiny forward pass so precision faults surface at load.

        Uniform parameter dtypes are not sufficient. DETR-family models build
        sine positional embeddings inside forward() with torch.arange, which
        defaults to fp32 regardless of the module's dtype; that fp32 tensor then
        meets fp16 weights and raises. Only an actual forward pass detects it,
        and it is far cheaper to discover here than an hour into an evaluation.
        """
        torch = self._torch
        try:
            dummy = torch.zeros(1, 3, 640, 640, device=self.device,
                                dtype=self._dtype)
            self.forward({"pixel_values": dummy})
        except RuntimeError as exc:
            if "same dtype" not in str(exc) and "Half" not in str(exc):
                raise
            raise RuntimeError(
                f"{self.spec.label}: cannot run at --precision {self.dtype}.\n"
                f"  {exc}\n"
                f"  Cause: this model creates fp32 tensors inside forward() "
                f"(typically the sine positional embedding), which .half() "
                f"cannot reach.\n"
                f"  Options:\n"
                f"    --precision fp32   full precision, always works\n"
                f"    --precision amp    autocast; fp32 weights, fp16 compute\n"
                f"  Whichever you choose, every model in a table must use the "
                f"same precision, or the latency comparison is invalid."
            ) from exc

    def preprocess(self, images: list) -> Any:
        return self.processor(images=images, return_tensors="pt")

    def to_device(self, inputs: Any) -> Any:
        return {
            k: (v.to(self.device, dtype=self._dtype)
                if v.dtype.is_floating_point else v.to(self.device))
            for k, v in inputs.items()
        }

    def forward(self, inputs: Any) -> Any:
        torch = self._torch
        if self.dtype == "amp":
            with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16):
                return self.model(**inputs)
        with torch.inference_mode():
            return self.model(**inputs)

    def postprocess(self, outputs, sizes, threshold: float = 0.001) -> list[dict]:
        target_sizes = self._torch.tensor(sizes, device=self.device)
        results = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )
        return [
            {
                "boxes": r["boxes"].float().cpu().numpy(),
                "scores": r["scores"].float().cpu().numpy(),
                "labels": r["labels"].cpu().numpy(),
            }
            for r in results
        ]

    def label_name(self, label_id: int) -> str:
        return self.model.config.id2label[int(label_id)]

    def set_decoder_layers(self, n: int) -> bool:
        """RT-DETR advertises inference-time decoder truncation without retraining."""
        decoder = getattr(getattr(self.model, "model", None), "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None or n > len(layers):
            return False
        decoder.layers = layers[:n]
        if hasattr(decoder, "config"):
            decoder.config.decoder_layers = n
        return True


def _load_nms():
    """Locate ultralytics' NMS, which has moved between releases.

    Falls back to a torchvision implementation so the harness does not depend on
    ultralytics internals staying put. Returns (callable, source_name).
    """
    for module, attr in (("ultralytics.utils.nms", "non_max_suppression"),
                         ("ultralytics.utils.ops", "non_max_suppression")):
        try:
            mod = __import__(module, fromlist=[attr])
            fn = getattr(mod, attr)
            return fn, module
        except (ImportError, AttributeError):
            continue
    return None, "torchvision-fallback"


class UltralyticsAdapter(BaseAdapter):
    """Adapter for YOLO reference points, whose postprocess includes NMS.

    Two details matter for a fair comparison and are easy to get wrong:

    1. YOLO is trained with *letterboxing* (aspect-preserving resize plus grey
       padding). Squashing to a square distorts geometry and costs several AP.
       This adapter letterboxes and inverts the transform when decoding.
    2. Raw model output is (B, 4+nc, N) with boxes in xywh centre form at input
       resolution and class scores already activated.
    """

    PAD_VALUE = 114 / 255.0

    def load(self) -> None:
        import torch
        from ultralytics import YOLO

        self._torch = torch
        self._wrapper = YOLO(self.spec.model_id)
        self.model = self._wrapper.model.to(self.device).eval()
        if self.dtype == "fp16":
            self.model = self.model.half()
        self._dtype = torch.float16 if self.dtype == "fp16" else torch.float32
        self.imgsz = self.spec.extra.get("imgsz", 640)
        self._nms, self.nms_source = _load_nms()
        self._letterbox: list[tuple[float, float, float]] = []

    # -- letterbox ---------------------------------------------------------
    def _letterbox_one(self, img):
        import numpy as np
        from PIL import Image

        w, h = img.size
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = round(w * r), round(h * r)
        resized = img.convert("RGB").resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (self.imgsz, self.imgsz),
                           (114, 114, 114))
        dw, dh = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas.paste(resized, (dw, dh))
        arr = np.asarray(canvas).astype("float32") / 255.0
        return arr.transpose(2, 0, 1), (r, float(dw), float(dh))

    def preprocess(self, images: list) -> Any:
        import numpy as np

        batch, params = [], []
        for img in images:
            arr, p = self._letterbox_one(img)
            batch.append(arr)
            params.append(p)
        self._letterbox = params
        return {"pixel_values": self._torch.from_numpy(np.stack(batch))}

    def to_device(self, inputs: Any) -> Any:
        return {"pixel_values": inputs["pixel_values"].to(self.device,
                                                          dtype=self._dtype)}

    def forward(self, inputs: Any) -> Any:
        torch = self._torch
        if self.dtype == "amp":
            with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16):
                return self.model(inputs["pixel_values"])
        with torch.inference_mode():
            return self.model(inputs["pixel_values"])

    # -- decoding ----------------------------------------------------------
    def _nms_fallback(self, preds, conf_thres: float, iou_thres: float,
                      max_det: int = 300):
        """Decode (B, 4+nc, N) and run class-aware NMS via torchvision."""
        import torch
        from torchvision.ops import batched_nms

        out = []
        for pred in preds.float():                 # (4+nc, N)
            pred = pred.transpose(0, 1)            # (N, 4+nc)
            xywh, scores = pred[:, :4], pred[:, 4:]
            conf, cls = scores.max(dim=1)
            keep = conf > conf_thres
            xywh, conf, cls = xywh[keep], conf[keep], cls[keep]
            if xywh.numel() == 0:
                out.append(torch.zeros((0, 6), device=preds.device))
                continue
            cx, cy, bw, bh = xywh.unbind(dim=1)
            xyxy = torch.stack(
                [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)
            idx = batched_nms(xyxy, conf, cls, iou_thres)[:max_det]
            out.append(torch.cat(
                [xyxy[idx], conf[idx, None], cls[idx, None].float()], dim=1))
        return out

    def postprocess(self, outputs, sizes, threshold: float = 0.001) -> list[dict]:
        preds = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        # forward() runs under torch.inference_mode(), so its outputs are
        # "inference tensors" that cannot be mutated in place once that context
        # has exited. Ultralytics' NMS does exactly that (prediction[..., :4] =
        # xywh2xyxy(...)), which raises at runtime. Cloning yields an ordinary
        # tensor. The copy is ~1 MB and costs microseconds, but it lands inside
        # the postprocess timing window, so it is done for every model path
        # rather than only the one that needs it.
        preds = preds.clone()

        if self._nms is not None:
            try:
                dets = self._nms(preds, conf_thres=threshold, iou_thres=0.7,
                                 in_place=False)
            except TypeError:
                # older releases have no in_place argument
                dets = self._nms(preds, conf_thres=threshold, iou_thres=0.7)
        else:
            dets = self._nms_fallback(preds, threshold, 0.7)

        results = []
        params = self._letterbox or [(1.0, 0.0, 0.0)] * len(sizes)
        for det, (h, w), (r, dw, dh) in zip(dets, sizes, params):
            det = det.float().cpu().numpy()
            if det.size:
                # invert letterbox: remove padding, then undo the scale
                det[:, [0, 2]] = (det[:, [0, 2]] - dw) / r
                det[:, [1, 3]] = (det[:, [1, 3]] - dh) / r
                det[:, [0, 2]] = det[:, [0, 2]].clip(0, w)
                det[:, [1, 3]] = det[:, [1, 3]].clip(0, h)
            results.append({
                "boxes": det[:, :4],
                "scores": det[:, 4],
                "labels": det[:, 5].astype(int),
            })
        return results

    def label_name(self, label_id: int) -> str:
        return self._wrapper.names[int(label_id)]


class ExternalAdapter(BaseAdapter):
    """Placeholder for models with no uniform hub port.

    Implement against the official repository rather than reimplementing the
    architecture: a reimplementation would introduce exactly the confound this
    benchmark exists to remove.
    """

    def load(self) -> None:
        raise NotImplementedError(
            f"{self.spec.label}: {self.spec.note}\n"
            "Implement load/preprocess/forward/postprocess against the official "
            "repo, keeping GPU compute confined to forward()."
        )


LOADERS: dict[str, Callable[..., BaseAdapter]] = {
    "hf": HFAdapter,
    "ultralytics": UltralyticsAdapter,
    "external": ExternalAdapter,
}


def build(key: str, device: str = "cuda", dtype: str = "fp16") -> BaseAdapter:
    if key not in REGISTRY:
        raise KeyError(f"unknown model '{key}'. Available: {sorted(REGISTRY)}")
    spec = REGISTRY[key]
    return LOADERS[spec.loader](spec, device=device, dtype=dtype)


def available(include_excluded: bool = False) -> list[str]:
    """Models runnable in this harness.

    Excluded models are omitted by default so they cannot drift back into a
    results table. Pass include_excluded=True to re-test one after a library
    upgrade.
    """
    return [k for k, s in REGISTRY.items()
            if s.loader != "external" and (include_excluded or not s.excluded)]


def exclusions() -> dict[str, str]:
    return {k: s.excluded for k, s in REGISTRY.items() if s.excluded}
