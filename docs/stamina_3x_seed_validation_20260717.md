# Threefold stamina cost: five-seed validation (2026-07-17)

## Protocol

- Cost multiplier: 3x (`configs/stamina_cost_3x.yaml`).
- Training seeds: `20260716` through `20260720`.
- Training budget: 20 iterations, 64 environments, 256 rollout decisions,
  action repeat 5, with `configs/self_play_stamina_smoke.yaml`.
- Evaluation: the same 50 initial conditions for every checkpoint, evaluation
  seed `20760716`, hidden horizon 48.
- Reported variation is sample standard deviation across five training seeds.

This is a multi-seed calibration of a short training run, not a converged game
value or a replacement for the full 100-iteration learning experiment.

## Late-training resource regime

Each seed was summarized over its final five iterations, followed by a mean
and sample standard deviation over seeds.

| Metric | Mean | Std |
|---|---:|---:|
| Escape rate | 0.9360 | 0.0272 |
| Capture rate | 0.0640 | 0.0272 |
| Block rate | 0.0000 | 0.0000 |
| Terminal time | 3.3488 | 0.3390 |
| Terminal stamina | 0.4762 | 0.0276 |
| Minimum stamina | 0.4714 | 0.0288 |
| Exhausted fraction | 0.0373 | 0.0123 |
| Exhaustions per episode | 0.2205 | 0.0716 |

The physical regime is consistent across seeds: exhaustion is possible and
meaningful but occupies only a small fraction of an episode, and no late-
training blocks occurred.

## Common-set evaluation

| Mouse vs cat | Escape | Capture | Block | Terminal stamina | Exhausted fraction |
|---|---:|---:|---:|---:|---:|
| learned vs learned | 0.920 +/- 0.073 | 0.080 +/- 0.073 | 0.000 +/- 0.000 | 0.599 +/- 0.050 | 0.013 +/- 0.022 |
| learned vs intercept | 0.628 +/- 0.063 | 0.368 +/- 0.064 | 0.004 +/- 0.009 | 0.638 +/- 0.057 | 0.010 +/- 0.011 |
| orbit-dash vs learned | 0.560 +/- 0.164 | 0.024 +/- 0.022 | 0.416 +/- 0.173 | 0.204 +/- 0.007 | 0.365 +/- 0.059 |
| orbit-dash vs intercept | 0.740 +/- 0.000 | 0.000 +/- 0.000 | 0.260 +/- 0.000 | 0.499 +/- 0.000 | 0.170 +/- 0.000 |

The learned mouse usually ends a match before exhaustion dominates. The
orbit-dash mouse consistently spends much more time exhausted, confirming that
3x discriminates between decisive and prolonged high-energy behavior. Learned
cat strength remains variable: orbit-dash block against learned cats ranges
widely, which is expected from short simultaneous self-play.

## Decision

Promote 3x from a calibration point to the working stamina candidate, while
keeping 1x, 2x, and 4x as ablations. Do not overwrite `configs/stamina.yaml`,
which preserves the original mechanics calibration. The next substantive run
should use the full training budget with 3x before adding cat burst.

Generated aggregate artifacts:

```text
outputs/stamina_cost_3x_seed_validation/individual_evaluation.csv
outputs/stamina_cost_3x_seed_validation/aggregate_evaluation.csv
outputs/stamina_cost_3x_seed_validation/aggregate_evaluation.png
outputs/stamina_cost_3x_seed_validation/aggregate_stamina.png
```
