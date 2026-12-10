"""Retarget a trained router to several SLA descriptors for the same query."""

import numpy as np

from sla_ucb import Descriptor, SLAUCB, fixed_features


def main() -> None:
    # Synthetic outcomes from shadow probes. Latency is in seconds, and
    # quality and compliance are larger-is-better scores.
    shadow_outcomes = {
        "flagship": {"quality": 0.97, "latency": 0.65, "compliance": 0.85},
        "balanced": {"quality": 0.91, "latency": 0.30, "compliance": 0.99},
        "swift": {"quality": 0.82, "latency": 0.15, "compliance": 0.90},
    }
    query_features = [0.5]
    model_features = np.eye(len(shadow_outcomes))
    candidates = {
        name: fixed_features(query_features, model, scale=2.0)
        for name, model in zip(shadow_outcomes, model_features)
    }
    router = SLAUCB(
        n_features=len(candidates["flagship"]),
        objectives=("quality", "latency", "compliance"),
        minimize=("latency",),
        ridge=0.01,
        beta=0.1,
    )
    for _ in range(24):
        for name, features in candidates.items():
            router.update(features, shadow_outcomes[name])

    # The same estimates serve each descriptor without further updates.
    requests = (
        ("Quality-first", Descriptor({"quality": 1.0}), "flagship"),
        (
            "Low-latency",
            Descriptor({"quality": 0.35, "latency": 0.65}, ceilings={"latency": 0.38}),
            "swift",
        ),
        (
            "Compliance floor",
            Descriptor({"quality": 1.0}, floors={"compliance": 0.95}),
            "balanced",
        ),
        (
            "Tighter deadline",
            Descriptor({"quality": 1.0}, ceilings={"latency": 0.08}),
            None,
        ),
    )
    for label, descriptor, expected in requests:
        decision = router.select(candidates, descriptor)
        assert decision.action == expected, (label, decision)
        action = "abstain" if decision.action is None else decision.action
        print(f"{label:<18} {action}")


if __name__ == "__main__":
    main()
