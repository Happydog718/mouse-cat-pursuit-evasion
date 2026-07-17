# Threefold stamina cost: full-budget validation (2026-07-17)

## Protocol

- Treatment: `configs/stamina_cost_3x.yaml`.
- Control: the existing no-stamina general-sum baseline.
- Training seeds: `20260716--20260720` for both groups.
- Training: 100 iterations, 70-iteration curriculum, 64 environments, 256
  rollout decisions, action repeat 5, hidden horizons 72--120.
- Evaluation: the same 50 initial conditions per seed and matchup, evaluation
  seed `20760716`, hidden horizons 48, 96, and 192.
- Error bars: sample standard deviation across five training seeds.

Each treatment and horizon therefore contains 250 evaluation episodes. The
heuristic orbit-dash mouse is not stamina-aware and is a mechanics stress test,
not a fair estimate of an optimal stamina policy.

## Final unshaped training phase

The final 30 iterations use the full initial-state distribution and no
auxiliary shaping. Per-seed means over those iterations were aggregated across
seeds:

| Metric | Mean | Std |
|---|---:|---:|
| Escape rate | 0.6224 | 0.1762 |
| Capture rate | 0.3127 | 0.1414 |
| Block rate | 0.0649 | 0.1203 |
| Terminal time | 10.9751 | 12.3489 |
| Terminal stamina | 0.4088 | 0.0992 |
| Minimum stamina | 0.3971 | 0.1074 |
| Exhausted fraction | 0.1239 | 0.1080 |
| Exhaustions per episode | 2.2826 | 3.2154 |

Four seeds ended with zero or low block. Seed `20260720` retained a blocking
attractor, with some late iterations above 30% block. Thus 3x does not guarantee
that simultaneous self-play avoids looping.

## Learned mouse versus learned cat

| Horizon | Variant | Escape | Capture | Block |
|---:|---|---:|---:|---:|
| 48 | no stamina | 0.584 +/- 0.258 | 0.084 +/- 0.059 | 0.332 +/- 0.270 |
| 48 | stamina 3x | 0.644 +/- 0.192 | 0.316 +/- 0.187 | 0.040 +/- 0.058 |
| 96 | no stamina | 0.620 +/- 0.264 | 0.112 +/- 0.107 | 0.268 +/- 0.289 |
| 96 | stamina 3x | 0.656 +/- 0.190 | 0.320 +/- 0.185 | 0.024 +/- 0.026 |
| 192 | no stamina | 0.648 +/- 0.262 | 0.132 +/- 0.151 | 0.220 +/- 0.302 |
| 192 | stamina 3x | 0.656 +/- 0.190 | 0.336 +/- 0.186 | 0.008 +/- 0.011 |

At horizon 192, block fell by 21.2 percentage points, while escape increased by
only 0.8 points and capture increased by 20.4 points. Stamina therefore resolved
most formerly unfinished games by making them decisive, primarily through
capture rather than improved mouse escape.

The stamina learned-vs-learned terminal stamina at horizon 192 was
`0.487 +/- 0.076`, and exhausted time was `7.41% +/- 5.78%`.

## Learned mouse versus fixed intercept cat

| Horizon | Variant | Escape | Capture | Block |
|---:|---|---:|---:|---:|
| 48 | no stamina | 0.656 +/- 0.114 | 0.188 +/- 0.099 | 0.156 +/- 0.124 |
| 48 | stamina 3x | 0.580 +/- 0.154 | 0.396 +/- 0.177 | 0.024 +/- 0.054 |
| 96 | no stamina | 0.692 +/- 0.134 | 0.248 +/- 0.117 | 0.060 +/- 0.066 |
| 96 | stamina 3x | 0.580 +/- 0.154 | 0.404 +/- 0.168 | 0.016 +/- 0.036 |
| 192 | no stamina | 0.716 +/- 0.144 | 0.268 +/- 0.138 | 0.016 +/- 0.022 |
| 192 | stamina 3x | 0.580 +/- 0.154 | 0.416 +/- 0.156 | 0.004 +/- 0.009 |

Against a fixed opponent, 3x lowers unresolved games but also lowers mouse
escape by 13.6 points at horizon 192. This is direct evidence that the resource
constraint is strategically costly rather than a pure training aid.

## Interpretation

The full experiment supports a narrow conclusion:

1. Threefold stamina cost strongly reduces the unresolved-block failure mode.
2. It does not guarantee zero block; one training seed retained a blocking
   attractor and isolated trajectories persisted to horizon 192.
3. It does not materially increase long-horizon learned-vs-learned escape.
   Most removed blocks become physical captures.
4. It makes the mouse weaker against a fixed intercept cat.

Therefore stamina is an effective anti-stalling pressure and a meaningful game
mechanic, but it has not "solved" learning instability. It changes the failure
mode from indefinite waiting toward decisive capture. Before adding cat burst,
inspect the persistent blocked trajectories and compare 2x versus 3x at full
budget if preserving mouse escape strength is a priority.

Generated aggregate artifacts:

```text
outputs/stamina_cost_3x_full_validation/individual_evaluation.csv
outputs/stamina_cost_3x_full_validation/aggregate_evaluation.csv
outputs/stamina_cost_3x_full_validation/aggregate_evaluation.png
outputs/stamina_cost_3x_full_validation/aggregate_stamina.png
```
