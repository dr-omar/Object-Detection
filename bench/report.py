"""Turn result JSON into the paper's tables and figures.

Generating tables from the raw results rather than transcribing them by hand
removes the transcription errors that are otherwise invisible to reviewers, and
means a re-run updates the paper mechanically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registry import REGISTRY
from .stats import across_runs


def load_results(results_dir: str | Path) -> dict[str, dict]:
    """Load every *.json in a results directory, keyed by model."""
    out: dict[str, dict] = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        if path.name.startswith("_") or path.name == "environment.json":
            continue
        data = json.loads(path.read_text())
        key = data.get("model", path.stem.split("__")[0])
        out.setdefault(key, {}).update(data)
    return out


def _label(key: str) -> str:
    return REGISTRY[key].label if key in REGISTRY else key


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "---"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "---" if f != f else f"{f:.{digits}f}"


def accuracy_table(results: dict[str, dict], fmt: str = "latex") -> str:
    """Table 4: accuracy on COCO val2017."""
    cols = ["AP", "AP50", "AP75", "APS", "APM", "APL"]
    rows = []
    for key, data in results.items():
        m = (data.get("accuracy") or {}).get("metrics")
        if not m:
            continue
        rows.append([_label(key)] + [_fmt(100 * m[c], 1) for c in cols])

    header = ["Model", "AP", "AP$_{50}$", "AP$_{75}$", "AP$_S$", "AP$_M$", "AP$_L$"]
    if fmt == "markdown":
        header = ["Model", "AP", "AP50", "AP75", "APS", "APM", "APL"]
        return _markdown(header, rows)
    return _latex(
        header, rows, "p{2.7cm}ccccc c",
        "Accuracy on COCO \\texttt{val2017} under the common evaluation protocol.",
        "tab:acc")


def latency_table(results: dict[str, dict], config: str = "bs1_fp16",
                  fmt: str = "latex") -> str:
    """Table 5: latency, memory, and energy."""
    rows = []
    for key, data in results.items():
        lat = (data.get("latency") or {}).get(config)
        if not lat:
            continue
        rows.append([
            _label(key),
            f"{_fmt(lat['model_only']['median_ms'], 2)} ({_fmt(lat['model_only']['iqr_ms'], 2)})",
            _fmt(lat.get("preprocess_ms"), 2),
            _fmt(((lat.get("stages") or {}).get("inference") or {}).get("median_ms"), 2),
            _fmt(lat.get("postprocess_ms"), 2),
            f"{_fmt(lat['end_to_end']['median_ms'], 2)} ({_fmt(lat['end_to_end']['iqr_ms'], 2)})",
            _fmt(lat.get("peak_mem_gb"), 2),
            _fmt((lat.get("energy") or {}).get("j_per_image"), 2),
        ])

    header = ["Model", "$t_{\\text{model}}$", "$t_{\\text{pre}}$",
              "$t_{\\text{infer}}$", "$t_{\\text{post}}$", "$t_{\\text{e2e}}$",
              "Mem.\\ (GB)", "J/img"]
    if fmt == "markdown":
        header = ["Model", "t_model (IQR)", "t_pre", "t_infer", "t_post",
                  "t_e2e (IQR)", "Mem GB", "J/img"]
        return _markdown(header, rows)
    return _latex(
        header, rows, "p{2.2cm}ccccccc",
        "Latency (ms, median with IQR), peak memory, and energy per image. "
        "$t_{\\text{pre}}+t_{\\text{infer}}+t_{\\text{post}}=t_{\\text{e2e}}$; "
        "$t_{\\text{infer}}$ exceeds $t_{\\text{model}}$ by the host-to-device "
        "transfer and synchronisation that CUDA-event timing excludes. "
        "$t_{\\text{post}}$ is the decode stage, which for NMS-bearing models "
        "includes non-maximum suppression.",
        "tab:lat")


PUBLISHED_AP = {
    "detr-r50": 42.0, "deformable-detr": 43.8, "conditional-detr": 40.9,
    "dab-detr": 42.2, "rtdetr-r50": 53.1, "rtdetrv2-r50": 53.4,
    "dfine-l": 54.0, "yolo11l": 53.4, "yolov8l": 52.9,
}


def exclusion_notes() -> list[str]:
    from .registry import exclusions

    lines = []
    for key, reason in exclusions().items():
        lines.append(f"EXCLUDED {_label(key)}: {reason}")
    return lines


def sanity_check(results: dict[str, dict], tol: float = 1.5) -> list[str]:
    """Compare measured AP against published AP and flag deviations.

    A model reproducing its published number validates the harness for that
    code path. A model far below it is a harness bug until proven otherwise,
    not a finding. Never publish a row that fails this check.
    """
    notes = []
    for key, data in results.items():
        if data.get("invalid_unmapped_labels"):
            notes.append(f"INVALID {_label(key):<22} written with unmapped "
                         f"class names; AP is understated -- do not publish")
            continue
        m = (data.get("accuracy") or {}).get("metrics")
        pub = PUBLISHED_AP.get(key)
        if not m or pub is None:
            continue
        got = 100 * m["AP"]
        delta = got - pub
        if got < 0.5 * pub:
            notes.append(f"BROKEN  {_label(key):<22} measured {got:5.1f} vs "
                         f"published {pub:5.1f} ({delta:+.1f}) -- harness bug, "
                         f"do not publish")
        elif abs(delta) > tol:
            notes.append(f"CHECK   {_label(key):<22} measured {got:5.1f} vs "
                         f"published {pub:5.1f} ({delta:+.1f})")
        else:
            notes.append(f"ok      {_label(key):<22} measured {got:5.1f} vs "
                         f"published {pub:5.1f} ({delta:+.1f})")
    return notes


def consistency_check(results: dict[str, dict]) -> list[str]:
    """Refuse to let models evaluated under different conditions share a table.

    A 500-image smoke test and a 5000-image full run produce numbers that look
    equally authoritative and are not comparable. Neither are runs at different
    precisions or input sizes. Mixing them silently is the most likely way for a
    wrong number to reach the manuscript, because nothing about the output
    reveals it.
    """
    conditions: dict[tuple, list[str]] = {}
    for key, data in results.items():
        acc = data.get("accuracy")
        if not acc:
            continue
        cond = (acc.get("n_images"), acc.get("image_size_forced"),
                acc.get("score_threshold"))
        conditions.setdefault(cond, []).append(_label(key))

    if len(conditions) <= 1:
        if conditions:
            (n, size, thr), models = next(iter(conditions.items()))
            return [f"ok  all {len(models)} models: n_images={n}, "
                    f"image_size={size or 'native'}, threshold={thr}"]
        return []

    lines = ["MISMATCH  models were evaluated under different conditions; "
             "these numbers are NOT comparable and must not share a table:"]
    for (n, size, thr), models in sorted(
            conditions.items(), key=lambda kv: -(kv[0][0] or 0)):
        lines.append(f"    n_images={n}, image_size={size or 'native'}, "
                     f"threshold={thr}")
        lines.append(f"      {', '.join(sorted(models))}")
    lines.append("    Re-run the smaller-n models over the full set before "
                 "reporting.")
    return lines


# t_model is the controlled quantity: CUDA-event timing of the forward pass.
# t_e2e additionally carries Python preprocessing, garbage collection, and OS
# scheduling, and is 3-4x noisier within a single run. Gating both at the same
# threshold tests the host rather than the GPU, and turns stability into
# whack-a-mole where a different model fails each session.
MAX_SPREAD_MODEL_PCT = 10.0
MAX_SPREAD_E2E_PCT = 20.0


def stability_check(results: dict[str, dict], config: str = "bs1_fp16") -> list[str]:
    """Gate latency on repeat agreement, judged separately per quantity."""
    lines = []
    for key, data in sorted(results.items()):
        runs_m = (data.get("repeats_model") or {}).get(config)
        runs_e = (data.get("repeats") or {}).get(config)
        if not runs_m and not runs_e:
            continue
        if runs_m and len(runs_m) < 3:
            lines.append(f"THIN     {_label(key):<21} only {len(runs_m)} repeat(s); "
                         f"3 are needed for an interval")
            continue

        parts, verdict = [], "ok"
        if runs_m:
            agg = across_runs(runs_m)
            sp = agg.get("spread_pct", float("nan"))
            parts.append(f"t_model {sp:4.1f}% (CI +/-{agg['ci95_ms']:.2f} ms)")
            if sp != sp or sp > MAX_SPREAD_MODEL_PCT:
                verdict = "UNSTABLE"
        if runs_e:
            agg_e = across_runs(runs_e)
            sp_e = agg_e.get("spread_pct", float("nan"))
            flag = "" if sp_e <= MAX_SPREAD_E2E_PCT else " HIGH"
            parts.append(f"t_e2e {sp_e:4.1f}%{flag}")
            if sp_e > MAX_SPREAD_E2E_PCT:
                verdict = "UNSTABLE"
        lines.append(f"{verdict:<8} {_label(key):<21} " + " | ".join(parts))

    lines.append("")
    lines.append(f"thresholds: t_model <= {MAX_SPREAD_MODEL_PCT:.0f}% "
                 f"(controlled GPU measurement), "
                 f"t_e2e <= {MAX_SPREAD_E2E_PCT:.0f}% (includes host-side work)")
    return lines


def validation_table(results: dict[str, dict], fmt: str = "latex") -> str:
    """Measured vs published AP: the evidence that the harness is sound.

    This table is what licenses the rest of the paper. A benchmark that
    reproduces published numbers for every model it reports has earned the right
    to claim that its novel measurements are real; one that does not has not.
    """
    rows, deltas = [], []
    for key, data in sorted(results.items()):
        m = (data.get("accuracy") or {}).get("metrics")
        pub = PUBLISHED_AP.get(key)
        if not m or pub is None:
            continue
        got = 100 * m["AP"]
        delta = got - pub
        deltas.append(abs(delta))
        rows.append([_label(key), f"{pub:.1f}", f"{got:.1f}", f"{delta:+.1f}"])

    header = ["Model", "Published AP", "Measured AP", "$\\Delta$"]
    if fmt == "markdown":
        return _markdown(["Model", "Published AP", "Measured AP", "Delta"], rows)

    worst = max(deltas) if deltas else float("nan")
    caption = (
        "Harness validation. Every model is re-evaluated under the common "
        "protocol of Section~\\ref{sec:protocol} and compared with the accuracy "
        "reported in its original publication. All %d models agree to within "
        "%.1f~AP, which establishes that subsequent differences between models "
        "reflect the models rather than the measurement." % (len(rows), worst))
    return _latex(header, rows, "p{3.2cm}ccc", caption, "tab:validation")


def significance_note(results: dict[str, dict], a: str, b: str,
                      config: str = "bs1_fp16") -> str:
    """State plainly whether two models are actually separated by the data."""
    from .stats import separated

    def agg(key):
        runs = (results.get(key, {}).get("repeats") or {}).get(config)
        return across_runs(runs) if runs else None

    sa, sb = agg(a), agg(b)
    if not sa or not sb:
        return (f"Repeat runs unavailable for {_label(a)} or {_label(b)}; "
                "no separation claim can be made.")
    if separated(sa, sb):
        faster, slower = (a, b) if sa["mean_ms"] < sb["mean_ms"] else (b, a)
        return (f"{_label(faster)} is faster than {_label(slower)}; the 95\\% "
                f"confidence intervals do not overlap.")
    return (f"{_label(a)} and {_label(b)} are not separated: their 95\\% "
            f"confidence intervals overlap, so the apparent ordering is within "
            f"run-to-run variation.")


def pareto_plot(results: dict[str, dict], out_path: str | Path,
                config: str = "bs1_fp16", metric: str = "end_to_end") -> str | None:
    """Latency--accuracy frontier (paper Figure 5).

    metric="end_to_end" is what a deployment sees. metric="model_only" isolates
    the network, which matters because t_pre reflects each project's
    preprocessing implementation rather than its detector: the RT-DETR
    processor resizes to a fixed 640x640 (~2.4 ms) while the DETR processors
    resize to 800x1333 (~7-8 ms). Publishing only the end-to-end frontier would
    credit that difference to the architecture. Report both.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = []
    for key, data in results.items():
        m = (data.get("accuracy") or {}).get("metrics")
        lat = (data.get("latency") or {}).get(config)
        if m and lat and lat.get(metric):
            pts.append((lat[metric]["median_ms"], 100 * m["AP"],
                        _label(key), REGISTRY.get(key).family if key in REGISTRY else "detr"))
    if not pts:
        return None

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for x, y, label, family in pts:
        marker, color = ("o", "#1f4e79") if family == "detr" else ("s", "#b45f06")
        ax.scatter(x, y, marker=marker, color=color, s=46, zorder=3)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=7.5)

    # upper-left frontier: minimum latency for each accuracy level
    frontier, best = [], float("inf")
    for x, y, *_ in sorted(pts, key=lambda p: -p[1]):
        if x < best:
            frontier.append((x, y))
            best = x
    if len(frontier) > 1:
        fx, fy = zip(*sorted(frontier))
        ax.plot(fx, fy, "--", color="grey", lw=1.0, zorder=2,
                label="Pareto frontier")
        ax.legend(fontsize=8, frameon=False)

    ax.set_xlabel("End-to-end latency $t_{e2e}$ (ms)" if metric == "end_to_end"
                  else "Model-only latency $t_{model}$ (ms)")
    ax.set_ylabel("COCO AP (%)")
    ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return str(out_path)


# -- formatting helpers ----------------------------------------------------

def _latex(header, rows, colspec, caption, label) -> str:
    lines = [
        "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}",
        f"\\label{{{label}}}", "\\footnotesize",
        f"\\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", "\\toprule",
        " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\", "\\midrule",
    ]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def _markdown(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
