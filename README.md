# DETR benchmark harness

Controlled re-measurement of the DETR family on a single hardware and software
stack, for Section 5 of the review paper.

The published latency numbers for these models are not comparable with one
another: they were measured on different GPUs, under different runtimes and
precisions, at different input resolutions, and under different definitions of
which operations count. This harness measures every model the same way.

## What it measures

| Benchmark | Script | What it establishes |
|---|---|---|
| Accuracy on COCO val2017, size-stratified | `run_accuracy.py` | Whether accuracy rankings hold under one evaluation path |
| Latency: model-only vs end-to-end | `run_latency.py` | Separates GPU compute from pipeline overhead |
| Δ_post (pipeline overhead) | `run_latency.py` | Directly tests the anti-NMS argument |
| Peak memory | `run_latency.py` | Deployability on constrained devices |
| Energy per image | `run_latency.py` | Absent from the literature; often binds before latency at the edge |
| Batch-size scaling | `--batch-size` | Whether the ranking is a batch-1 artifact |
| Precision sweep | `--precision` | Whether FP16 penalties differ across architectures |
| Decoder-layer truncation | `--decoder-layers` | Tests RT-DETR's claim of retraining-free speed tuning |
| Accuracy vs scene crowding | `analyze_crowding.py` | Tests whether the NMS-free advantage widens with density |

The last two are the ones most likely to produce a genuinely new result. The
crowding analysis in particular tests the field's standard justification for
end-to-end detection, which as far as I can tell has never been measured
directly — aggregate COCO AP averages crowded scenes away.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data/coco && cd data/coco
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ../..
```

## Run order

**Start here.** `run_all.py` is the entry point; it runs the four stages in order
with the right flags and stops on the first failure.

```bash
python run_all.py --smoke     # ~2 min stack check, results not publishable
python run_all.py             # full run
python run_all.py --dry-run   # print commands, execute nothing
```

Resume a partial run with `--skip`, e.g. `--skip accuracy` to reuse existing
accuracy results and redo only timing.

The individual stages, if you prefer to drive them yourself:

```bash
# 1. Smoke test on 50 images. Confirm "unmapped_labels" comes back empty
#    before spending GPU hours; a non-empty list means detections are being
#    discarded and AP is silently understated.
python run_accuracy.py --models rtdetr-r50 --limit 50

# 2. Full accuracy, saving detections for the crowding analysis.
python run_accuracy.py --models all --save-detections

# 3. Latency: three independent repeats as separate processes.
for r in 1 2 3; do
  python run_latency.py --models all --repeat-id $r --lock-clocks
done

# 4. Optional sweeps
python run_latency.py --models rtdetr-r50 --decoder-layers 6,5,4,3,2,1
python run_latency.py --models all --batch-size 8 --repeat-id 1
python run_latency.py --models all --precision fp32 --repeat-id 1

# 5. Tables and figure
python make_report.py --results results/ --out paper_assets/ \
    --compare rtdetr-r50 dfine-l --compare dfine-l yolo11l
python analyze_crowding.py --results results/ --out paper_assets/
```

`make_report.py` writes `table_accuracy.tex` and `table_latency.tex` ready to
paste into the manuscript. Paste them; do not retype numbers.

## Methodological choices, and why

**CUDA events, not wall clock, for model-only latency.** Kernel launches are
asynchronous, so a wall-clock timer around an unsynchronized forward pass
measures launch overhead rather than execution.

**Median and IQR, not mean.** Latency distributions are right-skewed — a
scheduler hiccup adds a long tail but nothing pulls the distribution left — so
the mean estimates something no user experiences.

**Repeats as separate processes.** Repeating inside one process shares allocator
state, autotuner caches, and thermal history, which understates real variance.

**Clock locking and thermal soak.** A cold GPU boosts higher than a hot one, so
without soaking, measured latency depends on what ran before it. If clock locking
fails (it needs elevated privileges), the harness warns; report that the variance
was uncontrolled rather than quietly ignoring it.

**Category mapping by name, not index.** Models in this family disagree on label
indexing — some emit the 91-entry COCO id space with gaps, others a contiguous
80-class space. Mapping by index silently mislabels everything and depresses AP
in a way that looks like a model difference.

**Score threshold 0.001.** COCO AP rewards low-confidence detections; a
deployment-style threshold of 0.5 understates AP substantially and unevenly.

**Report CI separation before claiming an ordering.** `make_report.py --compare`
states whether two models' confidence intervals actually separate. Differences
reported in the primary literature are sometimes smaller than run-to-run spread,
and that is a publishable finding in itself.

## The accuracy/latency resolution trade-off

`run_accuracy.py` defaults to each model's native preprocessing, which reproduces
published numbers but means accuracy and latency were measured at different input
sizes. Passing `--image-size 640` forces the same fixed input used for latency,
making the two directly comparable at the cost of departing from published
protocol. **Run both and report both.** Do not mix them within one table.

## Known limitations

- **DN-DETR, DINO, and DEIM have no mainline hub port.** They are registered as
  `external` and raise a clear error with a pointer to the official repo. Wire
  them up through `ExternalAdapter`, keeping GPU compute confined to `forward()`.
  Do not reimplement the architectures — a reimplementation reintroduces exactly
  the confound this harness removes.
- **Checkpoint provenance is uncontrolled.** Released weights carry their
  authors' training recipes, including different pre-training corpora, so
  accuracy differences confound architecture with training data. Unavoidable
  without retraining everything under a common recipe; state it in the paper.
- **Runtime maturity is uncontrolled.** Newer models have had more TensorRT
  export attention, so latency partly reflects engineering effort.
- **NVIDIA only.** Conclusions may not transfer to other inference silicon.
- **These scripts are untested against live models.** They were written and
  syntax-checked without GPU access; the statistics and reporting paths are
  unit-tested with synthetic data, but every adapter path needs a real run.
  Expect to fix hub identifiers and processor API details on first execution.

## Silent failure modes this harness checks for

Ranked by how much damage they do, worst first:

1. **Class names that do not map.** The RT-DETR family ships PASCAL VOC
   spellings for six COCO classes (`aeroplane`, `motorbike`, `sofa`,
   `tvmonitor`, `diningtable`, `pottedplant`). Mapping by name without aliases
   discards every detection in those classes and understates AP by several
   points with no error. `bench/accuracy.py` carries an alias table and a
   space-stripped fallback index; `run_accuracy.py` now refuses to write a
   result when any class name fails to map.
2. **Randomly-initialised weights.** A checkpoint that fails to populate a head
   still runs, still emits correct output shapes, and still produces a number.
   Correct class labels with oversized, frame-overflowing boxes is the
   signature of a loaded class head and an unloaded box head. Checked at load
   via `output_loading_info`.
3. **Stale result files** shadowing fresh ones (checked in `make_report.py`).
4. **Mixed evaluation conditions** in one table (checked in `make_report.py`).
5. **Mixed parameter dtypes** after casting (checked at load).
6. **Runtime dtype faults** that uniform parameters do not reveal (checked by a
   load-time forward pass).

Every one of these produces a plausible-looking number rather than an error.
That is why each is checked rather than trusted.

## PyTorch eager, not TensorRT -- and why it matters

This harness times models under PyTorch eager execution. The real-time DETR
papers report their headline speed comparisons under TensorRT FP16 with the
NMS-bearing baselines' NMS included. Those are different measurements, and a
result here that disagrees with a published one may be a difference of execution
stack rather than a contradiction.

State the execution stack next to every latency claim. A finding of the form
"X is not faster than Y" is only valid as "under PyTorch eager execution on
<GPU>, X is not faster than Y"; extending it to compiled deployment requires
adding a TensorRT path to the harness.

## Reading the latency table

`t_pre + t_infer + t_post = t_e2e`. `t_infer` exceeds `t_model` by 10-30 ms
because CUDA-event timing measures kernel execution only, while the end-to-end
stage also carries host-to-device transfer, launch overhead, and
synchronisation.

**`t_pre` is not a property of the detector.** It reflects each project's
preprocessing implementation: the RT-DETR processor resizes to a fixed
640x640 (~2.4 ms) while the DETR processors resize to 800x1333 (~7-8 ms), and
the YOLO figure is this harness's own PIL letterbox. Because `t_e2e` contains
`t_pre`, the end-to-end frontier partly credits preprocessing choices to the
architecture. `make_report.py` therefore emits both `pareto.pdf` (end-to-end,
what deployment sees) and `pareto_model_only.pdf` (network only). Report both
and say which is which.

## Getting stable latency numbers

Latency is the fragile measurement in this harness. Differences between these
models are 1-2 ms; an unprepared machine varies by tens of ms, so the noise
swamps the effect and no amount of averaging recovers it.

Before a latency run:

1. `--lock-clocks` (needs an elevated shell on Windows). Check
   `results/environment.json` for `"clocks_locked": true` -- the flag is
   recorded in every latency record too.
2. Close every other GPU consumer: browsers, video calls, anything with
   hardware acceleration. A background tab compositing at 60 Hz is enough.
3. Leave `--soak-seconds` at its default. The soak now runs a real minimum
   duration; a run reporting `"sufficient": false` did not warm the device.
4. Run the three repeats back to back, not hours apart.

`make_report.py` gates on this: repeats spanning more than 10% of their mean are
marked `UNSTABLE` and must not be published.

## Precision modes

`--precision fp16` hard-casts the model. Some DETR-family models build fp32
tensors inside `forward()` (the sine positional embedding is the usual culprit),
which `.half()` cannot reach, and they raise `mat1 and mat2 must have the same
dtype`. Two fallbacks:

- `--precision fp32` -- full precision, always works, slowest
- `--precision amp` -- autocast: fp32 weights, fp16 compute, tolerant of
  internally-created fp32 tensors

Precision is detected at load time, not mid-run. **Every model in one table must
use the same precision**, or the latency comparison is meaningless. If one model
requires `amp`, run them all with `amp`.

## Never mix evaluation conditions in one table

A 500-image subset and a full 5000-image run produce numbers that look equally
authoritative and are not comparable; subset AP is noisy by several points.
`make_report.py` now compares `n_images`, input size, and score threshold across
models and prints `MISMATCH` when they differ. Use `--limit` only for smoke
tests, and re-run the full set before reporting anything.

## First: confirm you are running the current code

```bash
python verify_install.py
```

This also preflights every model architecture against the installed
transformers, downloading only config files. A model whose architecture the
installed build does not recognize cannot have produced any result in this
environment; delete result files it appears to have generated elsewhere rather
than trusting them.

Copying a subset of files, or extracting into a new folder while running from an
old one, produces tracebacks pointing at line numbers that no longer exist. This
checks the fixed components are actually loaded and exits non-zero if not.

## COCO cannot test the crowding hypothesis

COCO val2017 has 313 images with 21-50 objects and **5** with more than 50.
Any claim about behaviour in dense scenes rests on a handful of images there, so
`analyze_crowding.py` merges bins below `--min-bin` (default 50) rather than
reporting them.

Testing whether the NMS-free advantage widens with density needs a dataset built
for it -- CrowdHuman averages ~23 people per image with heavy overlap. Treat the
COCO crowding numbers as evidence of *no widening within COCO's range*, not as a
test of the crowded-scene argument.

## Excluded models

`bench/registry.py` carries an `excluded` field with the reason. Excluded models
are dropped from `available()` so they cannot drift back into a results table,
and `make_report.py` prints the exclusions every run. To re-test one after a
library upgrade, call `available(include_excluded=True)`.

Currently excluded: **DAB-DETR** -- the released checkpoint does not reproduce
published accuracy through the standard library path. Evidence and the
paper-ready write-up are in `paper_exclusion_appendix.tex`.

## Is it the harness, or the model?

`diagnose.py` runs inside the harness, so it cannot clear the harness of
suspicion. `check_upstream.py` imports only transformers and PIL and follows the
documented usage path with no harness code:

```bash
python check_upstream.py --model IDEA-Research/dab-detr-resnet-50
```

Compare against a model known to work in this harness:

```bash
python check_upstream.py --model microsoft/conditional-detr-resnet-50
```

If the upstream path works, fix the harness. If it fails too, the defect is in
the model or library: exclude that model from the paper with a stated reason.
Eight models with a documented exclusion is a stronger result than nine with one
number you cannot account for.

## When a model scores 0.0 (or far below published AP)

Run the diagnostic. It prints the actual intermediate values for one image and
names which of the four failure modes you have:

```bash
python diagnose.py --model yolo11l          # one model
python diagnose.py --model all              # sweep everything
```

`make_report.py` also compares every measured AP against the published value and
refuses to let a broken row pass silently. A model that reproduces its published
number validates the harness for that code path; a model far below it is a
harness bug until proven otherwise, never a finding.

## Verify before trusting

Model identifiers in `bench/registry.py` need checking against the current hub —
identifiers get renamed, and a silently substituted checkpoint invalidates the
comparison. Confirm each resolves to the checkpoint you intend, and record the
resolved commit hash in `environment.json`.
