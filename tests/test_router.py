import math
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sla_ucb import Descriptor, LinearBanditConfidence, SLAUCB, fixed_features


class SLAUCBTests(unittest.TestCase):
    def test_online_bounds_match_batch_ridge(self):
        ridge = 0.4
        beta = {"quality": 0.2, "cost": 0.07}
        router = SLAUCB(3, ("quality", "cost"), minimize=("cost",), ridge=ridge, beta=beta)
        observed_features = np.array([
            [0.3, 0.2, 0.0],
            [0.2, -0.4, 0.5],
            [0.0, 0.0, 0.6],
            [0.3, 0.2, 0.0],
        ])
        observed_outcomes = np.array([[0.8, 0.2], [0.3, 0.6], [0.7, 0.3], [0.9, 0.4]])
        for features, (quality, cost) in zip(observed_features, observed_outcomes):
            router.update(features, {"cost": cost, "quality": quality})

        candidates = {"red": np.array([0.2, 0.1, -0.6]), "blue": np.array([0.0, 0.8, 0.0])}
        decision = router.select(candidates, Descriptor({"quality": 1.0}))
        design = ridge * np.eye(3) + observed_features.T @ observed_features
        coefficients = np.linalg.solve(design, observed_features.T @ observed_outcomes)
        for action, features in candidates.items():
            means = features @ coefficients
            width = np.sqrt(features @ np.linalg.solve(design, features))
            for column, name in enumerate(beta):
                margin = beta[name] * width
                np.testing.assert_allclose(
                    decision.bounds[action][name],
                    (means[column] - margin, means[column] + margin),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_theoretical_bound_uses_joint_delta_and_ridge_determinant(self):
        ridge, delta, noise, parameter_bound = 0.25, 0.1, 0.2, 0.8
        confidence = LinearBanditConfidence(
            delta=delta, noise_scale=noise, parameter_bound=parameter_bound
        )
        router = SLAUCB(2, ("quality", "safety"), ridge=ridge, beta=confidence)
        feature = np.array([0.4, -0.6])
        descriptor = Descriptor({"quality": 1.0})
        design = ridge * np.eye(2)
        rhs = np.zeros(2)

        for feedback in (None, 0.8, 0.6):
            if feedback is not None:
                router.update(feature, {"quality": feedback, "safety": 1.0})
                design += np.outer(feature, feature)
                rhs += feature * feedback
            beta = noise * math.sqrt(
                2 * math.log(2 * math.sqrt(np.linalg.det(design)) / (delta * ridge))
            ) + math.sqrt(ridge) * parameter_bound
            mean = feature @ np.linalg.solve(design, rhs)
            margin = beta * math.sqrt(feature @ np.linalg.solve(design, feature))
            decision = router.select({"model": feature}, descriptor)
            np.testing.assert_allclose(
                decision.bounds["model"]["quality"], (mean - margin, mean + margin)
            )

    def test_gate_uses_quality_lower_and_raw_cost_upper(self):
        router = SLAUCB(3, ("quality", "cost"), minimize=("cost",), beta=0.2)
        candidates = dict(zip(("low-quality", "costly", "eligible"), np.eye(3)))
        for action, (quality, cost) in zip(candidates, ((0.8, 0.2), (1.0, 0.3), (0.9, 0.25))):
            for _ in range(4):
                router.update(candidates[action], {"quality": quality, "cost": cost})

        descriptor = Descriptor({"quality": 1.0}, floors={"quality": 0.6}, ceilings={"cost": 0.3})
        decision = router.select(candidates, descriptor)
        quality_lo, quality_hi = decision.bounds["low-quality"]["quality"]
        cost_lo, cost_hi = decision.bounds["costly"]["cost"]
        self.assertLess(quality_lo, 0.6)
        self.assertGreater(quality_hi, 0.6)
        self.assertLess(cost_lo, 0.3)
        self.assertGreater(cost_hi, 0.3)
        self.assertEqual(decision.certified, ("eligible",))
        self.assertEqual((decision.action, decision.status), ("eligible", "certified"))

    def test_raw_cost_reward_uses_optimistic_negative_lower_bound(self):
        router = SLAUCB(2, ("cost",), minimize=("cost",), beta=0.2)
        candidates = {"narrower": [0.4, 0.0], "wider": [0.0, 0.8]}
        decision = router.select(candidates, Descriptor({"cost": 1.0}))
        self.assertLess(decision.bounds["wider"]["cost"][0], decision.bounds["narrower"]["cost"][0])
        self.assertEqual(decision.action, "wider")

    def test_retargeting_uses_all_learned_outcomes_without_updating(self):
        router = SLAUCB(2, ("quality", "cost", "ontime"), minimize=("cost",), beta=0.1)
        candidates = dict(zip(("quality-model", "budget-model"), np.eye(2)))
        for _ in range(5):
            router.update(candidates["quality-model"], {"quality": 0.95, "cost": 0.5, "ontime": 0.3})
            router.update(candidates["budget-model"], {"quality": 0.65, "cost": 0.1, "ontime": 0.95})

        quality = Descriptor({"quality": 1.0})
        budget = Descriptor({"cost": 1.0})
        deadline = Descriptor({"quality": 1.0}, floors={"ontime": 0.6})
        initial = router.select(candidates, quality)
        self.assertEqual(initial.action, "quality-model")
        self.assertEqual(router.select(candidates, budget).action, "budget-model")
        self.assertEqual(router.select(candidates, deadline).certified, ("budget-model",))
        self.assertEqual(router.select(candidates, quality).bounds, initial.bounds)
        self.assertIsNone(router.select({"quality-model": candidates["quality-model"]}, deadline).action)

    def test_fallback_is_explicit_and_remains_distinct_from_certification(self):
        router = SLAUCB(2, ("quality", "safety"), beta=0.0)
        candidates = dict(zip(("better-safety", "better-quality"), np.eye(2)))
        router.update(candidates["better-safety"], {"quality": 0.6, "safety": 0.8})
        router.update(candidates["better-quality"], {"quality": 0.9, "safety": 0.4})
        descriptor = Descriptor({"quality": 1.0}, floors={"safety": 0.9})
        abstain = router.select(candidates, descriptor)
        safe = router.select(candidates, descriptor, known_safe_action="better-quality")
        min_gap = router.select(candidates, descriptor, fallback="min_violation")
        self.assertEqual((abstain.action, abstain.status), (None, "abstain"))
        self.assertEqual((safe.action, safe.status), ("better-quality", "safe_baseline"))
        self.assertEqual((min_gap.action, min_gap.status), ("better-safety", "min_violation"))
        self.assertTrue(all(result.certified == () for result in (abstain, safe, min_gap)))
        with self.assertRaises(ValueError):
            router.select(candidates, descriptor, fallback="unknown")
        with self.assertRaises(ValueError):
            router.select(candidates, descriptor, known_safe_action="inactive")

    def test_invalid_observation_cannot_partially_update_any_objective(self):
        router = SLAUCB(2, ("quality", "cost"), minimize=("cost",), beta=0.2)
        router.update([0.5, 0.5], {"quality": 0.8, "cost": 0.25})
        candidates = {"model": [0.8, 0.6]}
        descriptor = Descriptor({"quality": 1.0}, ceilings={"cost": 0.4})
        before = router.select(candidates, descriptor)
        invalid_observations = (
            ([0.6, 0.8], {"quality": 1.0}),
            ([0.6, 0.8], {"quality": 1.0, "cost": 0.2, "extra": 0.0}),
            ([0.6, 0.8], {"quality": 1.0, "cost": math.nan}),
            ([0.6, 0.8], {"quality": 1.0, "cost": math.inf}),
            ([0.6], {"quality": 1.0, "cost": 0.2}),
            ([0.6, math.inf], {"quality": 1.0, "cost": 0.2}),
        )
        for features, outcomes in invalid_observations:
            with self.subTest(features=features, outcomes=outcomes):
                with self.assertRaises(ValueError):
                    router.update(features, outcomes)
                after = router.select(candidates, descriptor)
                self.assertEqual(after.bounds, before.bounds)
                self.assertEqual((after.action, after.status), (before.action, before.status))

    def test_concurrent_observations_accumulate_in_the_shared_design(self):
        router = SLAUCB(96, ("quality",), beta=0.0)
        feature = np.zeros(96)
        feature[0] = 1.0
        observations_per_worker = 32
        worker_count = 8

        def observe_batch(_):
            for _ in range(observations_per_worker):
                router.update(feature, {"quality": 1.0})

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            list(executor.map(observe_batch, range(worker_count)))

        decision = router.select({"model": feature}, Descriptor({"quality": 1.0}))
        observations = observations_per_worker * worker_count
        expected = observations / (1 + observations)
        np.testing.assert_allclose(
            decision.bounds["model"]["quality"], (expected, expected), atol=1e-12, rtol=0.0
        )

    def test_invalid_descriptors_and_candidates_are_rejected(self):
        router = SLAUCB(2, ("quality", "cost"), minimize=("cost",))
        candidates = {"model": [0.6, 0.8]}
        invalid_descriptors = (
            {"weights": {"unknown": 1.0}},
            {"weights": {"quality": -1.0}},
            {"weights": {"quality": math.inf}},
            {"weights": {"quality": 1.0}, "ceilings": {"cost": math.nan}},
            {"weights": {"quality": 1.0}, "floors": {"cost": 0.3}},
            {"weights": {"quality": 1.0}, "ceilings": {"quality": 0.8}},
        )
        for settings in invalid_descriptors:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    router.select(candidates, Descriptor(**settings))
        with self.assertRaises(ValueError):
            router.select({"model": [0.6, math.nan]}, Descriptor({"quality": 1.0}))
        for settings in ({"ridge": 0.0}, {"beta": math.inf}, {"beta": {"quality": 0.1}}):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    SLAUCB(2, ("quality", "cost"), minimize=("cost",), **settings)

    def test_fixed_feature_map_preserves_outer_product_and_uses_one_scale(self):
        query = np.array([0.3, -0.8])
        model = np.array([0.2, 0.7])
        expected = np.array([1.0, 0.3, -0.8, 0.2, 0.7, 0.06, 0.21, -0.16, -0.56])
        np.testing.assert_allclose(fixed_features(query, model, scale=2.0), expected / 2.0)
        np.testing.assert_allclose(fixed_features(query, model, scale=3.0), expected / 3.0)
        with self.assertRaises(ValueError):
            fixed_features(query, model, scale=1.0)
        with self.assertRaises(ValueError):
            fixed_features(query, [math.nan], scale=2.0)


if __name__ == "__main__":
    unittest.main()
