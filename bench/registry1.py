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
        note="Requires a recent transformers release."),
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
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        if self.spec.key == "dab-detr":
            torch_dtype = torch.float32
        else:
            torch_dtype = {"fp32": torch.float32, "fp16": torch.float16}[self.dtype]
        

        # torch_dtype = {"fp32": torch.float32, "fp16": torch.float16}[self.dtype]
        self.processor = AutoImageProcessor.from_pretrained(self.spec.model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(
            self.spec.model_id, torch_dtype=torch_dtype
        ).to(self.device).eval()
        self._torch = torch
        self._dtype = torch_dtype

    def preprocess(self, images: list) -> Any:
        return self.processor(images=images, return_tensors="pt")

    def to_device(self, inputs: Any) -> Any:
        return {
            k: (v.to(self.device, dtype=self._dtype)
                if v.dtype.is_floating_point else v.to(self.device))
            for k, v in inputs.items()
        }

    def forward(self, inputs: Any) -> Any:
        with self._torch.inference_mode():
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
        with self._torch.inference_mode():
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


def available() -> list[str]:
    return [k for k, s in REGISTRY.items() if s.loader != "external"]
