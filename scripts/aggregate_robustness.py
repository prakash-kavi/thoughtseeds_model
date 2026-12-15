import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.defaults import DEFAULT_DT, MODEL_VERSION, NETWORKS, PLOT_STEPS, STATES
from viz.analysis_utils import compute_tail_statistics, validate_network_schema
from experiments.training_pipeline import ROBUSTNESS_SEEDS as SEEDS, result_path
from viz.ignition import (access_summary, breath_reentry_to_offset, detection_summary, established_wandering_recognition,
                          event_measure_summary, meta_awareness_detection_access, onset_outcomes,
                          return_effort_summary)
from viz.plotting_utils import STATE_SHORT_NAMES

OUT = ROOT / "figures" / "robustness.tex"
EVENTS = ROOT / "figures" / "event_measures.tex"
MACROS = ROOT / "figures" / "robustness_macros.tex"

MEASURES = [
    ("Breath Focus dwell (s)", "dwell", "breath_focus", 1),
    ("Mind Wandering dwell (s)", "dwell", "mind_wandering", 1),
    ("RA$\\rightarrow$BF transition", "transition", ("redirect_attention", "breath_focus"), 3),
    ("MW$\\rightarrow$MA transition", "transition", ("mind_wandering", "meta_awareness"), 3),
    ("Breath access run (s)", "access", "breath_run_seconds", 2),
    ("Mean $m_t$ over the window", "access", "clarity_session", 3),
    ("Mean $m_t$ in Breath Focus", "access", "clarity_bf", 3),
    ("Recognition-to-RA latency, within-run median (s)", "detection", "redirection_latency_seconds", 2),
    ("Return effort at MA exit (nats)", "effort", "return_effort_nats", 3),
    (r"Onsets with breath re-entry", "event", "breath_return_proportion", 2),
    (r"Recognition-to-breath latency, within-run median (s)", "event", "breath_return_latency_seconds", 1),
    ("Same-distractor overlap, within-run median (s)", "event", "overlap_seconds", 1),
]

MEASURE_GROUPS = {
    "Breath Focus dwell (s)": "Access, monitoring and regime dynamics",
    "Recognition-to-RA latency, within-run median (s)": "Recognition and return",
}

# (label, within-run summary, source, key, digits)
EVENT_ROWS = [
    (r"Recognition onsets with breath re-entry before or at recognition offset",
     "proportion of all onsets", "event", "breath_return_proportion", 2),
    (r"Recognition-to-breath latency (s), among those re-entries", "median", "event",
     "breath_return_latency_seconds", 1),
    ("Recognition-to-RA latency (s), qualifying MA episodes with a direct RA exit", "median", "detection",
     "redirection_latency_seconds", 1),
    ("Same-distractor recognition overlap (s), onsets with a distractor in the workspace", "median", "event",
     "overlap_seconds", 1),
]


def _load(phenotype: str, seed: int) -> dict:
    with result_path(phenotype, seed).open() as handle:
        run = json.load(handle)
    validate_network_schema(run, NETWORKS)
    return run


def _diffs_for_seed(seed: int) -> dict:
    expert = _load("expert", seed)
    novice = _load("novice", seed)
    e_tail = compute_tail_statistics(expert, STATES, PLOT_STEPS)
    n_tail = compute_tail_statistics(novice, STATES, PLOT_STEPS)
    e_events, n_events = event_measure_summary(expert, PLOT_STEPS), event_measure_summary(novice, PLOT_STEPS)

    out = {}
    for label, kind, key, _ in MEASURES:
        if kind == "dwell":
            e_val, n_val = (None if tail["dwell_times"][key] is None else DEFAULT_DT * tail["dwell_times"][key]
                            for tail in (e_tail, n_tail))
        elif kind == "transition":
            source, destination = key
            e_val = e_tail["transition_matrix"][source][destination]
            n_val = n_tail["transition_matrix"][source][destination]
        elif kind == "access":
            e_val = access_summary(expert, PLOT_STEPS)[key]
            n_val = access_summary(novice, PLOT_STEPS)[key]
        elif kind == "detection":
            e_val = detection_summary(expert, PLOT_STEPS)[key]
            n_val = detection_summary(novice, PLOT_STEPS)[key]
        elif kind == "effort":
            e_val = return_effort_summary(expert, PLOT_STEPS)[key]
            n_val = return_effort_summary(novice, PLOT_STEPS)[key]
        elif kind == "event":
            e_val, n_val = e_events[key], n_events[key]
        out[label] = _difference(e_val, n_val)
    return out


def _difference(e_val, n_val) -> float:
    if e_val is None or n_val is None:
        return np.nan
    tolerance = PLOT_STEPS * np.finfo(float).eps * max(abs(e_val), abs(n_val))
    return 0.0 if abs(e_val - n_val) <= tolerance else e_val - n_val


def _onset_outcome_table() -> list:
    causes = ("belief", "clarity", "both")
    outcomes = ("present", "returned", "ended", "censored")
    tables, cause_totals = {}, {cause: 0 for cause in causes}
    print("\nOnset outcomes by regime, summed over the runs, with regime exposure:")
    for phenotype in ("expert", "novice"):
        runs = [onset_outcomes(_load(phenotype, seed), PLOT_STEPS) for seed in SEEDS]
        tables[phenotype] = {}
        for state in STATES:
            raw = {o: sum(run["counts"][state][o] for run in runs) for o in ("present", "returned", *causes, "censored")}
            for cause in causes:
                cause_totals[cause] += raw[cause]
            tables[phenotype][state] = {"present": raw["present"], "returned": raw["returned"],
                                        "ended": sum(raw[c] for c in causes), "censored": raw["censored"]}
            print(f"  {phenotype:6s} {STATE_SHORT_NAMES[state]:3s} " + " ".join(f"{k}={v}" for k, v in raw.items())
                  + f" entries={sum(run['entries'][state] for run in runs)}"
                  + f" seconds={sum(run['seconds'][state] for run in runs):.0f}")
    if cause_totals["belief"] == cause_totals["both"] == 0:
        cause_note = r" Every onset that ended first did so through clarity ($m_t\le m_{\mathrm{rest}}$)."
    else:
        cause_note = (f" Of the onsets that ended first, {cause_totals['clarity']} ended through clarity,"
                      f" {cause_totals['belief']} through the belief and {cause_totals['both']} through both.")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Recognition onsets by outcome.} Counts summed over the evaluation windows of training seeds"
        r" 100--104, by the regime at onset and the outcome defined in \S S3, with $K$ the number of onsets."
        + cause_note + r" The pooled re-entry proportion differs from the per-run median in Table~2 of the main text."
        r" Counts depend on the time spent in each regime and are not detection rates.}",
        r"\small",
        r"\begin{tabular}{l c c c c c}",
        r"\hline",
        r"Regime & Present & Re-entry & Ended first & Open, no re-entry & $K$\\",
        r"\hline",
    ]
    for phenotype, rows in tables.items():
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{phenotype.title()}}}}}\\")
        for state, row in rows.items():
            lines.append(f"{STATE_SHORT_NAMES[state]} & " + " & ".join(str(row[o]) for o in outcomes)
                         + f" & {sum(row.values())}\\\\")
        totals = {o: sum(row[o] for row in rows.values()) for o in outcomes}
        lines.append("all & " + " & ".join(str(totals[o]) for o in outcomes) + f" & {sum(totals.values())}\\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\label{tab:onset_outcomes}", r"\end{table}"]
    return lines


def _reentry_offset_macros() -> list:
    lines = []
    for phenotype in ("expert", "novice"):
        records = [breath_reentry_to_offset(_load(phenotype, seed), PLOT_STEPS) for seed in SEEDS]
        timed = [[r for r in run if r["seconds"] is not None] for run in records]
        medians = [float(np.median([r["seconds"] for r in run])) for run in timed if run]
        median, spread = ("--", "--") if not medians else (
            f"{np.median(medians):.1f}",
            f"{min(medians):.1f}--{max(medians):.1f}" + ("" if len(medians) == len(SEEDS) else f", $n={len(medians)}$"))
        pooled = [r for run in timed for r in run]
        prefix = f"FiveRun{phenotype.title()}ReentryOffset"
        lines += [
            rf"\newcommand{{\{prefix}Eligible}}{{{sum(map(len, records))}}}",
            rf"\newcommand{{\{prefix}Timed}}{{{len(pooled)}}}",
            rf"\newcommand{{\{prefix}Median}}{{{median}}}",
            rf"\newcommand{{\{prefix}Range}}{{{spread}}}",
            rf"\newcommand{{\{prefix}Recurred}}{{{sum(r['recurred'] for r in pooled)}}}",
        ]
    return lines


def _event_table() -> list:
    values = {phenotype: {key: [] for _, _, _, key, _ in EVENT_ROWS} for phenotype in ("expert", "novice")}
    for phenotype in values:
        for seed in SEEDS:
            run = _load(phenotype, seed)
            summaries = {"event": event_measure_summary(run, PLOT_STEPS), "detection": detection_summary(run, PLOT_STEPS)}
            for _, _, source, key, _ in EVENT_ROWS:
                values[phenotype][key].append(summaries[source][key])

    def cell(series, digits):
        present = [v for v in series if v is not None]
        if not present:
            return "--"
        text = f"{np.median(present):.{digits}f} ({min(present):.{digits}f}--{max(present):.{digits}f})"
        return text if len(present) == len(series) else f"{text}, $n={len(present)}$"

    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{\textbf{Recognition and return across the five runs.} Cells report the median and range of"
        r" within-run summaries over the evaluation window. The proportion is a median of per-run proportions,"
        r" not pooled across runs. Definitions are in Section~\ref{sec:recognition} and eligibility in"
        r" Supplementary Section~S3.}",
        r"\label{tab:event_measures}",
        r"\small",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.40\textwidth} >{\raggedright\arraybackslash}p{0.18\textwidth} c c}",
        r"\hline",
        r"Measure & Within-run summary & Expert & Novice\\",
        r"\hline",
    ]
    for label, summary, _, key, digits in EVENT_ROWS:
        lines.append(f"{label} & {summary} & {cell(values['expert'][key], digits)} & "
                     f"{cell(values['novice'][key], digits)}\\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return lines


def _meta_awareness_detection_macros() -> list:
    lines = []
    for phenotype in ("expert", "novice"):
        runs = [meta_awareness_detection_access(_load(phenotype, seed), PLOT_STEPS) for seed in SEEDS]
        prefix = f"FiveRun{phenotype.title()}MetaAwarenessDetections"
        lines += [
            rf"\newcommand{{\{prefix}}}{{{sum(run['detections'] for run in runs)}}}",
            rf"\newcommand{{\{prefix}Distractor}}{{{sum(run['distractor'] for run in runs)}}}",
        ]
    return lines


def _established_wandering_macros() -> list:
    lines = []
    for phenotype in ("expert", "novice"):
        runs = [established_wandering_recognition(_load(phenotype, seed), PLOT_STEPS) for seed in SEEDS]
        onsets = sum(run['onsets'] for run in runs)
        minutes = sum(run['established_seconds'] for run in runs) / 60.0
        episodes = sum(run['episodes'] for run in runs)
        without = sum(run['episodes_without_onset'] for run in runs)
        longest = [x for run in runs for x in run['longest_unrecognized_seconds']]
        prefix = f"FiveRun{phenotype.title()}EstablishedMW"
        lines += [
            rf"\newcommand{{\FiveRun{phenotype.title()}Checks}}{{{sum(run['checks'] for run in runs)}}}",
            rf"\newcommand{{\{prefix}Onsets}}{{{onsets}}}",
            rf"\newcommand{{\{prefix}OnsetsPerMinute}}{{{onsets / minutes:.1f}}}",
            rf"\newcommand{{\{prefix}OnsetRuns}}{{{sum(run['onsets'] > 0 for run in runs)}/{len(runs)}}}",
            rf"\newcommand{{\{prefix}DistractorShare}}"
            rf"{{{sum(run['distractor_onsets'] for run in runs) / onsets if onsets else 0.0:.2f}}}",
            rf"\newcommand{{\{prefix}Episodes}}{{{episodes}}}",
            rf"\newcommand{{\{prefix}NoOnsetShare}}{{{without / episodes if episodes else 0.0:.2f}}}",
            rf"\newcommand{{\{prefix}LongestNinety}}{{{np.percentile(longest, 90) if longest else 0.0:.1f}}}",
        ]
    return lines


def _fmt(value: float, digits: int) -> str:
    return "--" if not np.isfinite(value) else f"{value:.{digits}f}"


def main() -> None:
    per_seed = {seed: _diffs_for_seed(seed) for seed in SEEDS}

    print(f"{'Measure':32s} {'median':>10s} {'min':>10s} {'max':>10s}  direction")
    rows = []
    for label, _, _, digits in MEASURES:
        if label in MEASURE_GROUPS:
            rows.append(rf"\multicolumn{{3}}{{l}}{{\textit{{{MEASURE_GROUPS[label]}}}}}\\")
        values = np.array([per_seed[seed][label] for seed in SEEDS], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            rows.append(f"{label} & -- & 0/0\\\\")
            continue
        median = float(np.median(values))
        lo, hi = float(values.min()), float(values.max())
        same_direction = int(np.sum(np.sign(values) == np.sign(median))) if median != 0 else int(np.sum(values == 0))
        print(f"{label:32s} {median:10.3f} {lo:10.3f} {hi:10.3f}  {same_direction}/{len(values)}")

        def fmt(value: float, sign_digits: int) -> str:
            return f"${value:+.{sign_digits}f}$"

        rows.append(
            f"{label} & {fmt(median, digits)} ({fmt(lo, digits)}--{fmt(hi, digits)}) & {same_direction}/{len(values)}\\\\"
        )

    print("\nLaTeX table rows:\n")
    for row in rows:
        print(row)

    header = [
        "% Auto-generated by scripts/aggregate_robustness.py; do not edit by hand.",
        f"% Model version: {MODEL_VERSION}.",
        rf"\def\RobustnessModelVersion{{{MODEL_VERSION}}}",
    ]
    table = [
        *header,
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Five-run qualitative robustness check.} Paired expert-minus-novice differences over the evaluation window, as the median (minimum--maximum) across training seeds 100--104. Direction counts runs with the sign of the median, or with a zero difference when the median is zero. \S S3 defines eligibility for the latency and overlap rows.}",
        r"\small",
        r"\begin{tabular}{p{0.56\textwidth} c c}",
        r"\hline",
        r"Measure & Paired difference & Direction\\",
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\label{tab:robustness}",
        r"\end{table}",
        *_onset_outcome_table(),
    ]
    macros = [
        *header,
        "% Detection events in MA pooled over the five plot windows, and those with a distractor in the workspace.",
        *_meta_awareness_detection_macros(),
        "% Monitoring checks and recognition during established Mind Wandering (at least 3 s after entry), pooled over",
        "% the five plot windows.",
        *_established_wandering_macros(),
        "% Time from first breath re-entry to recognition offset (Supplementary Section S4).",
        *_reentry_offset_macros(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(table) + "\n", encoding="utf-8")
    EVENTS.write_text("\n".join([*header[:2], *_event_table()]) + "\n", encoding="utf-8")
    MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}, {EVENTS} and {MACROS}")


if __name__ == "__main__":
    main()
