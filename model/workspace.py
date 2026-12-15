from typing import Optional, Sequence

import numpy as np

from config.defaults import (
    ACCESS_ADAPTATION_TAU, ACCESS_ADAPTATION_WEIGHT, ACCESS_PRIOR_CONCENTRATION,
    ACCESS_REVERBERATION,
    ACCESS_THRESHOLD, ACCESSIBLE_MASK, CLARITY_BIAS, DEFAULT_DT, CLARITY_TAU, LAPSE_EVIDENCE, LAPSE_STATES,
    CUE_MONITOR_CENTRE, CUE_MONITOR_GAIN, RECOGNITION_CUE,
    MONITOR_CHECK_RATE, MONITOR_CHECK_SECONDS, MONITOR_CHECK_SUPPORT,
    LATENT_TAU, ON_OBJECT_STATES, ON_TASK_POSTERIOR,
    ON_TASK_WEIGHT,
    ON_TASK_CONTRAST,
    THOUGHTSEEDS,
    on_task_log_odds_contrast,
)
from config.profiles import DWELL_MEAN_SECONDS
from utils.math_utils import logit, sigmoid
from .habits import AccessPrior

_INDEX = {name: i for i, name in enumerate(THOUGHTSEEDS)}
_ON_TASK_WEIGHT = np.array([ON_TASK_WEIGHT[name] for name in THOUGHTSEEDS], dtype=np.float64)
_ON_TASK_POSTERIOR = np.array([ON_TASK_POSTERIOR[name] for name in THOUGHTSEEDS], dtype=np.float64)
_ON_TASK_CONTRAST = np.array([ON_TASK_CONTRAST[name] for name in THOUGHTSEEDS], dtype=np.float64)
_ACCESSIBLE = np.array(ACCESSIBLE_MASK, dtype=bool)
_ACCESSIBLE_CONTRAST = np.where(_ACCESSIBLE, _ON_TASK_CONTRAST, 0.0)
_CUE = _INDEX[RECOGNITION_CUE]
_DEPARTURE_EVIDENCE = frozenset(content for content, value in LAPSE_EVIDENCE.items() if value > 0)
_CHECK_STEPS = int(round(MONITOR_CHECK_SECONDS / DEFAULT_DT))
_CHECK_STREAM = 0xED


class GlobalWorkspace:
    def __init__(self, level: str, monitor_checks: bool = False) -> None:
        dwell = DWELL_MEAN_SECONDS[level]
        self._lapse_onset = DEFAULT_DT / sum(dwell[s] for s in ON_OBJECT_STATES)
        self._lapse_offset = DEFAULT_DT / sum(dwell[s] for s in LAPSE_STATES)
        self.access_prior = AccessPrior()
        self.monitor_checks = bool(monitor_checks)
        self.check_rng = np.random.default_rng(0)
        self.reset_tonic()
        self.reset()

    def reset(self) -> None:
        self.access_prior.clear_pending()
        self.accessed_content: Optional[str] = None
        self.clarity = self.resting_clarity
        self.adaptation = np.zeros(len(THOUGHTSEEDS), dtype=np.float64)
        self.detection_completed = False
        self.departure_evidenced = False
        self.lapse_belief = self._lapse_onset / (self._lapse_onset + self._lapse_offset)
        self.check = False
        self.engaged = False
        self._engaged_left = 0

    def seed_checks(self, run_seed: int) -> None:
        """Own generator, so check draws leave the model's random streams untouched."""
        self.check_rng = np.random.default_rng([int(run_seed), _CHECK_STREAM])

    def monitor_check(self) -> float:
        self.check = bool(self.monitor_checks and self.accessed_content in _DEPARTURE_EVIDENCE
                          and self.check_rng.random() < MONITOR_CHECK_RATE)
        if self.check:
            self._engaged_left = _CHECK_STEPS
        self.engaged = self._engaged_left > 0
        self._engaged_left = max(self._engaged_left - 1, 0)
        return float(MONITOR_CHECK_SUPPORT) if self.engaged else 0.0

    def reset_tonic(self) -> None:
        self.content_counts = float(ACCESS_PRIOR_CONCENTRATION) * _ACCESSIBLE.astype(np.float64)

    def learn_tonic(self) -> None:
        if self.accessed_content is not None:
            self.content_counts[_INDEX[self.accessed_content]] += 1.0

    @property
    def tonic_contrast(self) -> float:
        on_task = float(self.content_counts @ _ON_TASK_POSTERIOR / self.content_counts.sum())
        return on_task_log_odds_contrast(on_task)

    @property
    def resting_clarity(self) -> float:
        return float(sigmoid(self.tonic_contrast - float(CLARITY_BIAS)))

    @staticmethod
    def _vector(values: Sequence[float], name: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (len(THOUGHTSEEDS),) or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} needs one finite value per configured thoughtseed.")
        return array

    def access_drive(self, z_star: Sequence[float]) -> np.ndarray:
        drive = self._vector(z_star, "z_star") + self.access_prior.mean()
        drive -= ACCESS_ADAPTATION_WEIGHT * self.adaptation
        drive += (self.clarity - self.resting_clarity) * _ON_TASK_WEIGHT
        if self.accessed_content is not None:
            drive[_INDEX[self.accessed_content]] += ACCESS_REVERBERATION
        return drive

    def select_access(self, z_star: Sequence[float]) -> Optional[str]:
        drive = self.access_drive(z_star)
        candidates = _ACCESSIBLE & (drive >= ACCESS_THRESHOLD)
        winner = None
        if candidates.any():
            winner = THOUGHTSEEDS[int(np.argmax(np.where(candidates, drive, -np.inf)))]

        occupied = np.zeros(len(THOUGHTSEEDS), dtype=np.float64)
        if winner is not None:
            occupied[_INDEX[winner]] = 1.0
        rate = DEFAULT_DT / float(ACCESS_ADAPTATION_TAU)
        self.adaptation += rate * (occupied - self.adaptation)
        self.accessed_content = winner
        return winner

    def update_lapse_belief(self, previous_clarity: float) -> float:
        predicted = self.lapse_belief * (1.0 - self._lapse_offset) + (1.0 - self.lapse_belief) * self._lapse_onset
        log_odds = logit(predicted)
        if self.accessed_content in LAPSE_EVIDENCE:
            log_odds += float(previous_clarity) * (DEFAULT_DT / LATENT_TAU) * LAPSE_EVIDENCE[self.accessed_content]
        self.lapse_belief = float(sigmoid(log_odds))
        return self.lapse_belief

    def holds(self, clarity: float, lapse_belief: float) -> bool:
        return bool(float(clarity) > self.resting_clarity and float(lapse_belief) >= 0.5)

    def update_detection(self, previous_clarity: float) -> bool:
        """Runs after m_t. R_t keeps the prior alone from starting a detection."""
        self.update_lapse_belief(previous_clarity)
        self.departure_evidenced = bool(self.accessed_content in _DEPARTURE_EVIDENCE
                                        or (self.departure_evidenced and self.lapse_belief >= 0.5))
        previous = self.detection_completed
        self.detection_completed = self.holds(self.clarity, self.lapse_belief) and (previous or self.departure_evidenced)
        return self.detection_completed and not previous

    @staticmethod
    def background_contrast(z_star: Sequence[float]) -> float:
        z = GlobalWorkspace._vector(z_star, "z_star")
        accessible = z[_ACCESSIBLE].sum()
        if accessible <= 0.0:
            raise ValueError("z_star must have positive accessible activation.")
        return float(z @ _ACCESSIBLE_CONTRAST / accessible) + CUE_MONITOR_GAIN * (z[_CUE] - CUE_MONITOR_CENTRE)

    def update_clarity(self, z_star: Sequence[float]) -> float:
        drive = self.background_contrast(z_star) + self.tonic_contrast - float(CLARITY_BIAS)
        if self.monitor_checks:
            drive += self.monitor_check()
        target = sigmoid(drive)
        rate = DEFAULT_DT / float(CLARITY_TAU)
        self.clarity = self.clarity + rate * (target - self.clarity)
        return self.clarity
