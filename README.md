<div align="center">

# SLA-UCB

**Retargetable LLM Routing under Request-Level Outcome Constraints**

**Song Lai · Shunyu Yao · Ji Cheng**

**AAAI-27 Main Technical Track**

[Full paper (PDF)](full%20paper/SLA-UCB_full_paper.pdf) · [OpenReview](https://openreview.net/forum?id=SGYtSXILZm) · [Method](#method) · [Quick start](#quick-start) · [Citation](#citation) · [MIT License](LICENSE)

</div>

<p align="center">
  <img src="assets/sla-ucb-concept.png" width="880" alt="A cartoon SLA-UCB robot handles new request targets with the same learned model, filters candidates by confidence bounds, and ranks the certified candidates. The selected model supplies vector feedback. If no candidate passes, the router abstains.">
</p>

One learned router can serve a quality-first request, then a latency-capped request. Each request supplies its own reward weights and outcome thresholds.

## Method

- **Learn from vector feedback.** The selected LLM supplies a vector of measured outcomes. One shared ridge design supports a separate conditional-mean estimate for each outcome.
- **Certify before ranking.** The router checks lower confidence bounds against floors, such as minimum quality, and upper confidence bounds against ceilings, such as maximum latency. It ranks the certified candidates by optimistic reward under the request’s weights.
- **Retarget at serving time.** Changing the weights or thresholds reuses the learned estimates. A descriptor can use any outcome coordinate included in the logged feedback.

## Quick start

Requires Python 3.10 or newer and NumPy.

```bash
git clone https://github.com/jicheng9617/sla-ucb.git
cd sla-ucb
python -m pip install -e .
python examples/retarget.py
```

The demo routes three requests with one warm-started router, then abstains on a deadline it cannot certify.

```text
Quality-first      flagship
Low-latency        swift
Compliance floor   balanced
Tighter deadline   abstain
```

<details>
<summary>Python API example</summary>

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

`select` returns the selected action, its status, the certified candidates, and per-candidate bounds. Supply fixed candidate features, or build them with `fixed_features(query, model, scale=...)` using one scale across training and serving.

</details>

### Bounds and fallback

- A numeric `beta` or a mapping by outcome supplies empirical confidence multipliers. To use the paper’s Eq. (22), pass `LinearBanditConfidence(delta=..., noise_scale=..., parameter_bound=...)` as `beta`. Its high-probability result uses the paper’s fixed-feature linear model, noise, and parameter-norm assumptions. Use bounds that cover every outcome in its supplied units.
- Certification concerns the conditional mean. If no candidate passes, the router abstains by default. You can supply `known_safe_action` when an eligible candidate is independently known to satisfy the current descriptor. The benchmark option `fallback="min_violation"` returns an uncertified fallback and exposes that status in the decision.

### Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

The [OpenReview record](https://openreview.net/forum?id=SGYtSXILZm) may require author access.

```bibtex
@inproceedings{lai2027slaucb,
  title     = {{SLA-UCB}: Retargetable {LLM} Routing under Request-Level Outcome Constraints},
  author    = {Lai, Song and Yao, Shunyu and Cheng, Ji},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
