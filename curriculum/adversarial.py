"""
Adversarial curriculum: mine hard tracks from random evaluation batches.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np

from curriculum.track_variants import amplify_track_failure, tag_failure_causes
from gym_pybullet_drones.utils.procedural_track import TrackConfig, generate_track


class AdversarialCurriculum:
    def __init__(
        self,
        track_generator: Callable[..., dict[str, Any]] | None = None,
        agent_evaluator: Callable[[dict[str, Any]], dict] | None = None,
        num_eval_tracks: int = 500,
        failure_percentile: int = 10,
        num_variations_per_failure: int = 10,
        base_difficulty: float = 0.5,
    ):
        self.track_generator = track_generator or (
            lambda rng, d, cfg=None: generate_track(rng, d, cfg or TrackConfig(), None)
        )
        self.agent_evaluator = agent_evaluator
        self.num_eval_tracks = int(num_eval_tracks)
        self.failure_percentile = int(failure_percentile)
        self.num_variations_per_failure = int(num_variations_per_failure)
        self.base_difficulty = float(np.clip(base_difficulty, 0.0, 1.0))
        self.track_cfg = TrackConfig()
        self._rng = np.random.default_rng(0)
        self._training_batch: list[dict[str, Any]] = []
        self._stats_history: list[dict[str, Any]] = []
        self._category_counts: dict[str, int] = {}

    def run_iteration(self) -> dict[str, Any]:
        """
        1) Sample random tracks and evaluate agent.
        2) Take worst failure_percentile% by a scalar score (gates passed, then return).
        3) Tag failures and build adversarial variations.
        4) Build next training mix: 50% random + 50% adversarial.
        """
        scores: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for i in range(self.num_eval_tracks):
            seed = int(self._rng.integers(0, 2**31 - 1))
            rng_t = np.random.default_rng(seed)
            track = self.track_generator(rng_t, self.base_difficulty, self.track_cfg)
            track["difficulty"] = float(track.get("difficulty", self.base_difficulty))
            meta = {"track_seed": seed, "track": track}
            if self.agent_evaluator is not None:
                ev = self.agent_evaluator(meta)
            else:
                ev = {"gates_passed": 0, "completed": False, "score": 0.0}
            score = float(
                ev.get("score", ev.get("gates_passed", 0))
                + (100.0 if ev.get("completed") else 0.0)
            )
            scores.append((score, track, ev))

        scores.sort(key=lambda x: x[0])
        k_fail = max(1, int(len(scores) * self.failure_percentile / 100.0))
        failures = scores[:k_fail]

        adversarial_tracks: list[dict[str, Any]] = []
        cat_totals: dict[str, int] = {}
        for _, tr, _ in failures:
            tags = tag_failure_causes(tr)
            for t in tags:
                cat_totals[t] = cat_totals.get(t, 0) + 1
            adversarial_tracks.extend(
                amplify_track_failure(
                    tr,
                    tags,
                    self._rng,
                    self.base_difficulty,
                    self.num_variations_per_failure,
                )
            )

        random_half = self.num_eval_tracks // 2
        adv_half = self.num_eval_tracks - random_half
        batch: list[dict[str, Any]] = []
        for _ in range(random_half):
            seed = int(self._rng.integers(0, 2**31 - 1))
            rng_t = np.random.default_rng(seed)
            tr = self.track_generator(rng_t, self.base_difficulty, self.track_cfg)
            tr["difficulty"] = float(tr.get("difficulty", self.base_difficulty))
            batch.append({"track": tr, "track_seed": seed, "adversarial": False})
        adv_pick = adversarial_tracks[:adv_half]
        if len(adv_pick) < adv_half:
            adv_pick.extend(
                [deepcopy(failures[i % len(failures)][1]) for i in range(adv_half - len(adv_pick))]
            )
        for tr in adv_pick[:adv_half]:
            batch.append(
                {
                    "track": tr,
                    "track_seed": int(self._rng.integers(0, 2**31 - 1)),
                    "adversarial": True,
                }
            )
        self._rng.shuffle(batch)
        self._training_batch = batch

        mean_fail_score = float(np.mean([s[0] for s in failures])) if failures else 0.0
        mean_rand_score = float(np.mean([s[0] for s in scores[k_fail:]])) if scores else 0.0
        adv_comp = float(
            np.mean([float(s[2].get("completed", False)) for s in failures])
        ) if failures else 0.0
        adv_fail_rate = 1.0 - adv_comp
        summary = {
            "failure_mean_score": mean_fail_score,
            "random_tail_mean_score": mean_rand_score,
            "num_failures": k_fail,
            "category_tags": cat_totals,
            "adversarial_fail_rate": adv_fail_rate,
            "adversarial_completion_rate": adv_comp,
        }
        self._stats_history.append(summary)
        for c, v in cat_totals.items():
            self._category_counts[c] = self._category_counts.get(c, 0) + v
        return summary

    def get_training_distribution(self) -> list[dict[str, Any]]:
        return list(self._training_batch)

    def log_stats(self) -> dict[str, Any]:
        return {
            "category_counts": dict(self._category_counts),
            "last_iterations": list(self._stats_history[-5:]),
        }

    def maybe_raise_difficulty(self, failure_rate_on_adv: float) -> float:
        """If failure rate on adversarial set < 0.1, bump base difficulty by 0.1."""
        if failure_rate_on_adv < 0.10:
            self.base_difficulty = float(min(1.0, self.base_difficulty + 0.1))
        return self.base_difficulty
