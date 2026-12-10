<div align="center">

# SLA-UCB

### Retargetable LLM Routing under Request-Level Outcome Constraints

**Song Lai · Shunyu Yao · Ji Cheng**

**AAAI-27 Main Technical Track**

[OpenReview](https://openreview.net/forum?id=SGYtSXILZm) · [Quick start](#quick-start) · [Method](#method) · [Citation](#citation)

</div>

SLA-UCB is an LLM router that learns from the outcome vector of each selected model. At serving time, each request supplies its own reward weights and outcome thresholds. One fitted router can switch from a quality-first target to a latency-capped target between requests.

The OpenReview record may require author access.

## Method

```mermaid
flowchart LR
    A["Eligible models + fixed features"] --> B["Per-outcome ridge estimates"]
    B --> C["Lower bounds for floors<br/>Upper bounds for ceilings"]
    D["Request descriptor"] -->|Thresholds| E
    C --> E{"Any certified model?"}
    E -->|Yes| F["Maximize optimistic reward"]
    D -->|Reward weights| F
    E -->|No| G["Abstain or use a known-safe action"]
    F -. Selected outcome vector .-> B
```

The router maintains a shared ridge design matrix and one regression head per outcome. It accepts eligible candidates from the caller and uses the current descriptor to filter them before ranking. For lower-is-better outcomes such as latency, it compares the upper bound with the ceiling and uses the negated lower bound for optimistic reward. Learning updates use the selected model’s full outcome vector. Changing the descriptor leaves the fitted state intact.

## Quick start

Requires Python 3.10 or newer and NumPy.

```bash
git clone https://github.com/jicheng9617/sla-ucb.git
cd sla-ucb
python -m pip install -e .
python examples/retarget.py
```

```python
from sla_ucb import Descriptor, SLAUCB

router = SLAUCB(
    n_features=2, objectives=("quality", "latency"),
    minimize=("latency",), ridge=0.1, beta=0.15,
)
candidates = {"accurate": [1.0, 0.0], "fast": [0.0, 1.0]}

# Deterministic warm-start observations for this example.
for _ in range(20):
    router.update(candidates["accurate"], {"quality": 0.94, "latency": 1.20})
    router.update(candidates["fast"], {"quality": 0.82, "latency": 0.30})

quality_first = Descriptor(weights={"quality": 1.0})
time_limited = Descriptor(
    weights={"quality": 0.7, "latency": 0.3},
    ceilings={"latency": 0.50},
)

print(router.select(candidates, quality_first).action)  # accurate
print(router.select(candidates, time_limited).action)   # fast
```

`select` returns the selected action, its status, the tuple of certified candidates, and per-candidate bounds. An outcome can enter a new descriptor as long as its coordinate was included in the logged feedback. Supply your own fixed candidate features, or build them with `fixed_features(query, model, scale=...)` using the same scale in training and serving.

### Bounds and fallback

- A numeric `beta` or a mapping by outcome supplies empirical confidence multipliers. To use the paper’s Eq. (22), pass `LinearBanditConfidence(delta=..., noise_scale=..., parameter_bound=...)` as `beta`. Its high-probability result uses the paper’s fixed-feature linear model, noise, and parameter-norm assumptions. Use bounds that cover every outcome in its supplied units.
- Certification concerns the conditional mean. If no candidate passes, the router abstains by default. You can supply `known_safe_action` when an eligible candidate is independently known to satisfy the current descriptor. The benchmark option `fallback="min_violation"` returns an uncertified fallback and exposes that status in the decision.

### Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{lai2027slaucb,
  title     = {{SLA-UCB}: Retargetable {LLM} Routing under Request-Level Outcome Constraints},
  author    = {Lai, Song and Yao, Shunyu and Cheng, Ji},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
