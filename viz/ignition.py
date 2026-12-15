from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config.defaults import (ACCESSIBLE_CONTENTS, DEFAULT_DT, MA_STATE, DISTRACTORS, OFF_TASK_STATE,
                             PLOT_STEPS, PRACTICE_OBJECT, PRACTICE_STATE, RETURN_STATE, STATES)
from model.policy import ReturnPolicy
from viz.plotting_utils import (DETECTION_COLOR, MONITOR_CHECK_COLOR, STATE_BAND_COLORS, STATE_SHORT_NAMES, THOUGHTSEED_COLORS,
                                 content_legend_handles, save_figure, set_plot_style)


def access_runs(content_history: Sequence[Optional[str]]) -> List[Tuple[str, int, int]]:
    runs, start = [], 0
    history = list(content_history)
    for t in range(1, len(history) + 1):
        if t == len(history) or history[t] != history[start]:
            if history[start] is not None:
                runs.append((history[start], start, t))
            start = t
    return runs


def access_onsets(content_history: Sequence[Optional[str]]) -> List[int]:
    return [start for _, start, _ in access_runs(content_history)]


def access_summary(results: Dict, window: int = PLOT_STEPS) -> Dict[str, float]:
    full_content = list(results['accessed_content_history'])
    content = full_content[-window:]
    window_start = max(0, len(full_content) - window)
    states = list(results['state_history'])[-window:]
    m = np.asarray(results['clarity_history'], dtype=float)[-window:]
    practice_runs = [end - start for name, start, end in access_runs(content) if name == PRACTICE_OBJECT]

    def fraction(mask) -> float:
        mask = np.asarray(mask, dtype=bool)
        return float(mask.mean()) if mask.size else 0.0

    in_bf = np.asarray([s == PRACTICE_STATE for s in states])
    in_mw = np.asarray([s == OFF_TASK_STATE for s in states])
    distractor = np.asarray([c in DISTRACTORS for c in content])
    return {
        'access_onsets': float(sum(start >= window_start for start in access_onsets(full_content))),
        'breath_access_percent': 100.0 * fraction([c == PRACTICE_OBJECT for c in content]),
        'breath_run_seconds': DEFAULT_DT * float(np.mean(practice_runs)) if practice_runs else 0.0,
        'distractor_access_mw_percent': 100.0 * fraction(distractor[in_mw]) if in_mw.any() else 0.0,
        'clarity_bf': float(m[in_bf].mean()) if in_bf.any() else 0.0,
        'clarity_session': float(m.mean()) if m.size else 0.0,
    }


def detected_ma_episodes(results: Dict, window: int = PLOT_STEPS) -> List[Tuple[int, int, int]]:
    states = results['state_history']
    events = results['detection_event_history']
    start_window = max(0, len(states) - window)
    episodes = []
    i = start_window
    while i < len(states):
        if states[i] != MA_STATE:
            i += 1
            continue
        start = i
        while i < len(states) and states[i] == MA_STATE:
            i += 1
        if start == start_window and start > 0 and states[start - 1] == MA_STATE:
            continue
        onset = next((t for t in range(start, i) if events[t]), None)
        if onset is not None:
            episodes.append((start, onset, i))
    return episodes


def detection_summary(results: Dict, window: int = PLOT_STEPS) -> Dict:
    states = results['state_history']
    latencies = [(i - onset) * DEFAULT_DT for _, onset, i in detected_ma_episodes(results, window)
                 if i < len(states) and states[i] == RETURN_STATE]
    return {'redirection_latency_seconds': float(np.median(latencies)) if latencies else None}


def _exit_effort(policy: ReturnPolicy, results: Dict, t: int) -> float:
    act = policy.probabilities(ReturnPolicy.precision(
        results['clarity_history'][t - 1], results['lapse_belief_history'][t - 1],
        results['detection_completed_history'][t - 1]))
    return sum(p * np.log(p / policy.habit[s]) for s, p in act.items())


def return_effort_summary(results: Dict, window: int = PLOT_STEPS) -> Dict:
    policy = ReturnPolicy(results['experience_level'], habit=results.get('return_habit'))
    window_start = max(0, len(results['state_history']) - window)
    efforts = []
    for transition in results['transitions']:
        t = transition['timestamp']
        if t >= window_start and t > 0 and transition['from'] == MA_STATE:
            efforts.append(_exit_effort(policy, results, t))
    return {
        'ma_exits': len(efforts),
        'return_effort_nats': float(np.mean(efforts)) if efforts else None,
    }


def _flag_end(held: Sequence[bool], t: int) -> int:
    end = t
    while end < len(held) and held[end]:
        end += 1
    return end


def _run_end(content: Sequence[Optional[str]], t: int) -> int:
    end = t
    while end < len(content) and content[end] == content[t]:
        end += 1
    return end


def _flag_end_cause(results: Dict, end: int) -> str:
    by_belief = results['lapse_belief_history'][end] < 0.5
    by_clarity = results['clarity_history'][end] <= float(results['resting_clarity'])
    if not (by_belief or by_clarity):
        raise ValueError(f"Flag cleared at step {end} although psi(m_t, q_t) holds.")
    return 'both' if by_belief and by_clarity else 'belief' if by_belief else 'clarity'


def _detection_onsets(events: Sequence[bool], held: Sequence[bool], start: int) -> List[int]:
    onsets = [t for t in range(start, len(events)) if events[t]]
    for t in onsets:
        if not held[t]:
            raise ValueError(f"Detection event at step {t} does not begin a recognition interval.")
    return onsets


def meta_awareness_detection_access(results: Dict, window: int = PLOT_STEPS) -> Dict[str, int]:
    states, events = results['state_history'], results['detection_event_history']
    content = results['accessed_content_history']
    n = len(states)
    steps = [t for t in range(max(0, n - window), n) if events[t] and states[t] == MA_STATE]
    return {'detections': len(steps), 'distractor': sum(content[t] in DISTRACTORS for t in steps)}


def same_distractor_overlaps(results: Dict, lo: int, hi: int) -> List[Tuple[int, int]]:
    content, events = results['accessed_content_history'], results['detection_event_history']
    held = [bool(x) for x in results['detection_completed_history']]
    return [(t, min(_flag_end(held, t), _run_end(content, t))) for t in range(lo, hi)
            if events[t] and held[t] and content[t] in DISTRACTORS]


def recognition_to_content(results: Dict, target: str, window: int = PLOT_STEPS) -> Dict:
    events, held = results['detection_event_history'], [bool(x) for x in results['detection_completed_history']]
    content = results['accessed_content_history']
    n = len(events)
    out = {'present': 0, 'returned': 0, 'ended': {'belief': 0, 'clarity': 0, 'both': 0}, 'censored': 0,
           'latency_seconds': [], 'returns': [], 'onsets': []}
    for t in _detection_onsets(events, held, max(0, n - window)):
        if content[t] == target:
            out['present'] += 1
            out['onsets'].append((t, 'present'))
            continue
        f = _flag_end(held, t)
        u = next((u for u in range(t + 1, min(f, n - 1) + 1) if content[u] == target), None)
        if u is not None:
            out['returned'] += 1
            out['latency_seconds'].append((u - t) * DEFAULT_DT)
            out['returns'].append((t, u, f))
            out['onsets'].append((t, 'returned'))
        elif f < n:
            cause = _flag_end_cause(results, f)
            out['ended'][cause] += 1
            out['onsets'].append((t, cause))
        else:
            out['censored'] += 1
            out['onsets'].append((t, 'censored'))
    return out


ONSET_OUTCOMES = ('present', 'returned', 'belief', 'clarity', 'both', 'censored')


def onset_outcomes(results: Dict, window: int = PLOT_STEPS) -> Dict:
    states = results['state_history']
    n = len(states)
    start = max(0, n - window)
    counts = {state: {outcome: 0 for outcome in ONSET_OUTCOMES} for state in STATES}
    for t, outcome in recognition_to_content(results, PRACTICE_OBJECT, window)['onsets']:
        counts[states[t]][outcome] += 1
    entries, seconds = {state: 0 for state in STATES}, {state: 0.0 for state in STATES}
    for t in range(start, n):
        seconds[states[t]] += DEFAULT_DT
        entries[states[t]] += t > 0 and states[t] != states[t - 1]
    return {'counts': counts, 'entries': entries, 'seconds': seconds}


def breath_reentry_to_offset(results: Dict, window: int = PLOT_STEPS) -> List[Dict]:
    content = results['accessed_content_history']
    n = len(content)
    records = []
    for t, u, f in recognition_to_content(results, PRACTICE_OBJECT, window)['returns']:
        censored = f == n
        records.append({'onset': t, 'reentry': u, 'offset': f,
                        'seconds': None if censored else (f - u) * DEFAULT_DT,
                        'cause': 'censored' if censored else _flag_end_cause(results, f),
                        'recurred': any(content[j] in DISTRACTORS for j in range(u, f))})
    return records


def recognized_distraction_overlap(results: Dict, window: int = PLOT_STEPS) -> List[Optional[float]]:
    events, held = results['detection_event_history'], [bool(x) for x in results['detection_completed_history']]
    content = results['accessed_content_history']
    n = len(events)
    overlaps = []
    for t in _detection_onsets(events, held, max(0, n - window)):
        if content[t] not in DISTRACTORS:
            continue
        end = min(_flag_end(held, t), _run_end(content, t))
        overlaps.append(None if end == n else (end - t) * DEFAULT_DT)
    return overlaps


def event_measure_summary(results: Dict, window: int = PLOT_STEPS) -> Dict:
    m1 = recognition_to_content(results, PRACTICE_OBJECT, window)
    onsets = m1['present'] + m1['returned'] + m1['censored'] + sum(m1['ended'].values())
    overlaps = recognized_distraction_overlap(results, window)
    observed = [s for s in overlaps if s is not None]
    median = lambda xs: float(np.median(xs)) if xs else None
    return {
        'recognition_onsets': onsets,
        'breath_returns': m1['returned'],
        'breath_return_proportion': m1['returned'] / onsets if onsets else None,
        'breath_return_latency_seconds': median(m1['latency_seconds']),
        'distractor_onsets': len(overlaps),
        'overlap_censored': len(overlaps) - len(observed),
        'overlap_seconds': median(observed),
    }


def _focal_distractor_onset(results: Dict, t: int) -> bool:
    content, states = results['accessed_content_history'], results['state_history']
    events, held = results['detection_event_history'], results['detection_completed_history']
    return bool(events[t] and held[t] and states[t] == MA_STATE and content[t] in DISTRACTORS
                and content[t - 1] == content[t] == content[t + 1])


def canonical_return_detection(results: Dict, window: int = PLOT_STEPS) -> Optional[int]:
    """The rule conditions on the regime sequence only, not on breath re-entry, recognition offset or durations."""
    states = results['state_history']
    n = len(states)
    for t in range(max(1, n - window), n - 1):
        if not _focal_distractor_onset(results, t):
            continue
        start, end = t, t
        while start > 0 and states[start - 1] == MA_STATE:
            start -= 1
        while end < n and states[end] == MA_STATE:
            end += 1
        if start == 0 or end >= n or states[start - 1] != OFF_TASK_STATE or states[end] != RETURN_STATE:
            continue
        after = end
        while after < n and states[after] == RETURN_STATE:
            after += 1
        if after < n and states[after] == PRACTICE_STATE:
            return t
    return None


ESTABLISHED_MW_SECONDS = 3.0
ED_PANEL_SECONDS = (10.0, 30.0)


def established_mw_check_onset(results: Dict, window: int = PLOT_STEPS,
                               span: Tuple[float, float] = ED_PANEL_SECONDS) -> Optional[Tuple[int, bool]]:
    """The rule does not condition on what follows the onset."""
    engaged = results.get('monitor_engaged_history')
    if not engaged:
        return None
    states, events = results['state_history'], results['detection_event_history']
    n = len(states)
    rollout_start = int(results.get('training_steps', 0))
    before, after = (int(round(s / DEFAULT_DT)) for s in span)
    established = int(round(ESTABLISHED_MW_SECONDS / DEFAULT_DT))

    def eligible(t):
        if not (events[t] and engaged[t] and states[t] == OFF_TASK_STATE):
            return False
        entry = t
        while entry > 0 and states[entry - 1] == OFF_TASK_STATE:
            entry -= 1
        return t - entry >= established and t - before >= rollout_start and t + after <= n

    for lo, in_window in ((max(rollout_start, n - window), True), (rollout_start, False)):
        t = next((u for u in range(lo, n) if eligible(u)), None)
        if t is not None:
            return t, in_window
    return None


def established_wandering_recognition(results: Dict, window: int = PLOT_STEPS) -> Dict:
    states, events = results['state_history'], results['detection_event_history']
    held, content = results['detection_completed_history'], results['accessed_content_history']
    checks = results.get('monitor_check_history') or []
    n = len(states)
    lo = max(0, n - window)
    established = int(round(ESTABLISHED_MW_SECONDS / DEFAULT_DT))
    onsets, established_steps, episodes, without, longest = [], 0, 0, 0, []
    a = 0
    while a < n:
        z = a
        while z < n and states[z] == states[a]:
            z += 1
        if states[a] == OFF_TASK_STATE:
            for t in range(max(a + established, lo), z):
                established_steps += 1
                if events[t]:
                    onsets.append(t)
            if a >= lo and z < n and z - a > established:
                episodes += 1
                without += not any(events[t] for t in range(a + established, z))
                run = best = 0
                for t in range(a, z):
                    run = 0 if held[t] else run + 1
                    best = max(best, run)
                longest.append(best * DEFAULT_DT)
        a = z
    return {'onsets': len(onsets), 'established_seconds': established_steps * DEFAULT_DT,
            'distractor_onsets': sum(content[t] in DISTRACTORS for t in onsets), 'episodes': episodes,
            'episodes_without_onset': without, 'longest_unrecognized_seconds': longest,
            'checks': int(sum(bool(x) for x in checks[lo:n]))}


def anatomy_seed(pinned_seed: int, seeds: Sequence[int], load_pair, window: int = PLOT_STEPS, qualifies=None) -> int:
    if qualifies is None:
        qualifies = lambda run, w: (canonical_return_detection(run, w) is not None
                                    and established_mw_check_onset(run, w) is not None)
    for seed in (pinned_seed, *sorted(s for s in seeds if s != pinned_seed)):
        if all(qualifies(run, window) for run in load_pair(seed)):
            return seed
    raise ValueError(f"No seed has both Fig. 5 events for both phenotypes in the final {window} steps.")


ANATOMY_GUIDES = (('Recognition onset', '0.1', '-', 0.9),
                  ('First breath re-entry', THOUGHTSEED_COLORS[PRACTICE_OBJECT], '--', 1.0),
                  ('Recognition offset', '0.1', ':', 1.1))
ANATOMY_TRACKS = ('Regime (L1)', 'Workspace (L3)', 'Lapse known (L3)', 'Monitoring clarity\n$m_t$ (L3)',
                  'Lapse belief\n$q_t$ (L3)')
ED_TRACKS = ('Regime (L1)', 'Workspace (L3)', 'Lapse known (L3)', 'Monitoring clarity\n$m_t$ (L3)')
KNOWN_BAR, CHECK_BAR, CHECK_TICK = (0.52, 0.84), (0.20, 0.32), (0.08, 0.44)
_LABELLED = dict(fontsize=6, ha='left', va='center', zorder=7,
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.9))


def _band_tracks(regime_ax, content_ax, results, lo, hi, x):
    states = results['state_history']
    for state, start, end in access_runs(states[lo:hi]):
        regime_ax.axvspan(x(lo + start), x(lo + end), ymin=0.15, ymax=0.85, color=STATE_BAND_COLORS[state],
                          linewidth=0, zorder=3)
        if x(lo + end) - x(lo + start) >= 1.2:
            regime_ax.text((x(lo + start) + x(lo + end)) / 2, 0.5, STATE_SHORT_NAMES[state], fontsize=6.5,
                           ha='center', va='center', zorder=7,
                           bbox=dict(facecolor=STATE_BAND_COLORS[state], edgecolor='none', pad=0.3))
    for name, start, end in access_runs(results['accessed_content_history'][lo:hi]):
        content_ax.axvspan(x(lo + start), x(lo + end), ymin=0.30, ymax=0.75, color=THOUGHTSEED_COLORS[name],
                           linewidth=0, zorder=3)


def _trace(ax, values, lo, hi, seconds, reference, reference_label):
    values = np.asarray(values, dtype=float)[lo:hi]
    ax.step(seconds, np.append(values, values[-1]), where='post', color='0.1', linewidth=0.8, zorder=3)
    ax.axhline(reference, color='0.45', linestyle='--', linewidth=0.6, zorder=2)
    ax.text(seconds[-1] - 0.3, reference + 0.04, reference_label, fontsize=6.5, ha='right', va='bottom',
            color='0.3', zorder=4)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.grid(axis='y', alpha=0.3)


def _bare(axes):
    for ax in axes:
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.grid(False)


def _anatomy_column(axes, results, label, before_steps, after_steps):
    states = results['state_history']
    entry = canonical_return_detection(results)
    if entry is None:
        raise ValueError(f"{label}: no focal-distractor detection with an MW -> MA -> RA -> BF lapse in the final "
                         f"{PLOT_STEPS} steps.")
    lo, hi = entry - before_steps, entry + after_steps
    if lo < int(results['training_steps']):
        raise ValueError(f"{label}: the window would reach back before the frozen rollout.")
    held = [bool(x) for x in results['detection_completed_history']]
    offset = _flag_end(held, entry)
    reentry = next((u for t, u, _ in recognition_to_content(results, PRACTICE_OBJECT)['returns'] if t == entry), None)
    if reentry is None or offset > hi or hi > len(states):
        raise ValueError(f"{label}: the breath re-entry and recognition offset must fall inside the window.")
    (_, overlap_end), = same_distractor_overlaps(results, entry, entry + 1)
    seconds = (np.arange(lo, hi + 1) - entry) * DEFAULT_DT
    x = lambda step: (step - entry) * DEFAULT_DT
    regime_ax, content_ax, known_ax, clarity_ax, belief_ax = axes
    _band_tracks(regime_ax, content_ax, results, lo, hi, x)
    content_ax.plot([0.0, x(overlap_end)], [0.88, 0.88], color='black', linewidth=2.0, solid_capstyle='butt',
                    zorder=6)
    content_ax.text(x(overlap_end) + 0.3, 0.88, f'Same-distractor overlap {x(overlap_end):.1f} s', **_LABELLED)
    known_ax.axvspan(0.0, x(offset), ymin=0.30, ymax=0.70, color=DETECTION_COLOR, linewidth=0, zorder=3)
    known_ax.text(x(offset) + 0.3, 0.5, f'{x(offset):.1f} s', **_LABELLED)
    _bare(axes[:3])
    regime_ax.set_title(label, loc='left', fontsize=8, pad=3)
    _trace(clarity_ax, results['clarity_history'], lo, hi, seconds, float(results['resting_clarity']),
           r'$m_{\mathrm{rest}}$')
    clarity_ax.set_yticks([0.5, 1.0])  # no 0.0 label, which would collide with the lapse-belief 1.0 label below
    _trace(belief_ax, results['lapse_belief_history'], lo, hi, seconds, 0.5, '1/2')
    for (_, color, style, width), step in zip(ANATOMY_GUIDES, (entry, reentry, offset)):
        for ax in axes:
            ax.axvline(x(step), color=color, linestyle=style, linewidth=width, zorder=5)
    for ax in axes:
        ax.set_xlim(seconds[0], seconds[-1])


def _ed_column(axes, results, label, before_steps, after_steps):
    found = established_mw_check_onset(results)
    if found is None:
        raise ValueError(f"{label}: no recognition onset during established MW inside a check interval.")
    entry, in_window = found
    lo, hi = entry - before_steps, entry + after_steps
    held = [bool(x) for x in results['detection_completed_history']]
    engaged = [bool(x) for x in results['monitor_engaged_history']]
    checks = [t for t in range(lo, hi) if results['monitor_check_history'][t]]
    offset = _flag_end(held, entry)
    seconds = (np.arange(lo, hi + 1) - entry) * DEFAULT_DT
    x = lambda step: (step - entry) * DEFAULT_DT
    regime_ax, content_ax, known_ax, clarity_ax = axes
    _band_tracks(regime_ax, content_ax, results, lo, hi, x)
    for start, end in _true_runs(held, lo, hi):
        known_ax.axvspan(x(start), x(end), ymin=KNOWN_BAR[0], ymax=KNOWN_BAR[1], color=DETECTION_COLOR, linewidth=0,
                         zorder=3)
    for start, end in _true_runs(engaged, lo, hi):
        known_ax.axvspan(x(start), x(end), ymin=CHECK_BAR[0], ymax=CHECK_BAR[1], color=MONITOR_CHECK_COLOR,
                         linewidth=0, zorder=3)
    for t in checks:
        known_ax.plot([x(t), x(t)], CHECK_TICK, color=MONITOR_CHECK_COLOR, linewidth=1.2, zorder=4)
    # Above the bar, so the label cannot cover a later recognition interval.
    known_ax.text(0.3, 0.95, f'{x(offset):.1f} s', **_LABELLED)
    _bare(axes[:3])
    regime_ax.set_title(label + ('' if in_window else ' (outside the plot window)'), loc='left', fontsize=8, pad=3)
    _trace(clarity_ax, results['clarity_history'], lo, hi, seconds, float(results['resting_clarity']),
           r'$m_{\mathrm{rest}}$')
    for (_, color, style, width), step in ((ANATOMY_GUIDES[0], entry), (ANATOMY_GUIDES[2], offset)):
        if lo <= step <= hi:
            for ax in axes:
                ax.axvline(x(step), color=color, linestyle=style, linewidth=width, zorder=5)
    for ax in axes:
        ax.set_xlim(seconds[0], seconds[-1])


def _true_runs(flags: Sequence[bool], lo: int, hi: int) -> List[Tuple[int, int]]:
    runs, t = [], lo
    while t < hi:
        if flags[t]:
            u = t
            while u < hi and flags[u]:
                u += 1
            runs.append((t, u))
            t = u
        else:
            t += 1
    return runs


def plot_lapse_anatomy(novice_results, expert_results, save_path: str,
                       before_seconds: float = 8.0, after_seconds: float = 16.0,
                       ed_seconds: Tuple[float, float] = ED_PANEL_SECONDS) -> None:
    set_plot_style()
    before, after = int(round(before_seconds / DEFAULT_DT)), int(round(after_seconds / DEFAULT_DT))
    ed_before, ed_after = (int(round(s / DEFAULT_DT)) for s in ed_seconds)
    ratios_a, ratios_b = [0.35, 0.6, 0.35, 0.7, 0.7], [0.35, 0.6, 0.45, 0.7]
    with plt.rc_context({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5}):
        fig = plt.figure(figsize=(5.95, 5.8))
        outer = fig.add_gridspec(2, 1, height_ratios=[sum(ratios_a) + 0.45, sum(ratios_b) + 0.45], hspace=0.28)
        blocks = []
        for spec, ratios, tracks, column, args, xlabel, step in (
                (outer[0], ratios_a, ANATOMY_TRACKS, _anatomy_column, (before, after), (before_seconds, after_seconds),
                 4.0),
                (outer[1], ratios_b, ED_TRACKS, _ed_column, (ed_before, ed_after), ed_seconds, 10.0)):
            grid = spec.subgridspec(len(tracks), 2, height_ratios=ratios, hspace=0.12, wspace=0.08)
            axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(2)] for r in range(len(tracks))])
            column(axes[:, 0], novice_results, 'Novice', *args)
            column(axes[:, 1], expert_results, 'Expert', *args)
            for r in range(len(tracks)):
                for c in range(2):
                    if r < len(tracks) - 1:
                        axes[r, c].tick_params(labelbottom=False)
                    if c == 1:
                        axes[r, c].tick_params(labelleft=False)
                axes[r, 1].set_ylim(axes[r, 0].get_ylim())
            for ax, name in zip(axes[:, 0], tracks):
                ax.set_ylabel(name, rotation=0, ha='right', va='center')
            for ax in axes[-1]:
                ax.set_xticks(np.arange(-xlabel[0], xlabel[1] + 1, step))
                ax.set_xlabel('Time from recognition onset (s)')
            blocks.append(axes)
        for letter, axes in zip('AB', blocks):
            box = axes[0, 0].get_position()
            fig.text(0.0, box.y1 + 0.012, letter, fontsize=10, fontweight='bold', ha='left', va='bottom')
        handles = content_legend_handles(ACCESSIBLE_CONTENTS) + [
            Line2D([], [], color=color, linestyle=style, linewidth=width + 0.3, label=name)
            for name, color, style, width in ANATOMY_GUIDES] + [
            Line2D([], [], color=MONITOR_CHECK_COLOR, marker='|', linestyle='none', markersize=7,
                   markeredgewidth=1.2, label='Monitoring check'),
            Patch(facecolor=MONITOR_CHECK_COLOR, label='Check interval')]
        fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=6.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.93), columnspacing=1.0, handlelength=2.0)
        save_figure(fig, save_path)
    plt.close(fig)
