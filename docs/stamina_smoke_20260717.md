# Stamina learning smoke experiment (2026-07-17)

## Purpose

Verify that stamina diagnostics survive PPO collection, checkpointing, scalar
evaluation, and plotting. This is a one-seed, 20-iteration integration run; it
is not a converged policy comparison or an estimate of game value.

Both runs used `configs/self_play_stamina_smoke.yaml` and seed `20260717`.
The treatment used `configs/stamina.yaml`; the control used `configs/base.yaml`.
Generated artifacts are under the ignored directories:

```text
outputs/stamina_smoke_20260717/
outputs/no_stamina_smoke_20260717/
```

## Last-five-iteration means

| Metric | Stamina | No-stamina control |
|---|---:|---:|
| Escape rate | 0.9286 | 0.9881 |
| Capture rate | 0.0714 | 0.0119 |
| Block rate | 0.0000 | 0.0000 |
| Terminal time | 3.3362 | 3.7442 |
| Terminal/minimum stamina | 0.7812 | 1.0000 |
| Exhausted fraction | 0.0000 | 0.0000 |
| Speed cost | 0.1504 | 0.0000 |
| Acceleration cost | 0.0375 | 0.0000 |
| Turning cost | 0.0310 | 0.0000 |
| Recovery | 0.0001 | 0.0000 |

The final stamina iteration completed 248 episodes at full curriculum with
94.35% escape, 5.65% capture, no block, and mean terminal time 3.3240.

## Ten-episode evaluation observations

- Learned-vs-learned escape was 100% for both variants at horizons 24 and 48.
- The stamina mouse escaped 60% against the fixed intercept cat; the control
  escaped 50%. Ten episodes are far too few to interpret this difference.
- The heuristic orbit-dash mouse escaped 100% against both learned cats, so
  neither learned cat should be treated as a strong adversary in this smoke run.
- The learned stamina mouse used almost no lateral turning in evaluation
  (`0.0001--0.0002` mean turning cost) and never exhausted.

## Interpretation

The diagnostics and training integration work. The learned mouse found short,
decisive trajectories and retained substantial energy. Because fixed actuator
limits change only after exhaustion, and the learned mouse never exhausted,
this run does **not** show that stamina changed the physical game. Differences
from the no-stamina run can also arise from stochastic training and the mouse
actor's additional two input features.

## Cost-multiplier calibration

The same seed, architecture, curriculum, and training configuration were then
run with 2x, 3x, and 4x speed, acceleration, and turning costs. Recovery, drag,
and all non-stamina settings remained unchanged. Continuous full-thrust
exhaustion times were 12.61, 6.36, 4.28, and 3.24 for 1x through 4x.

Last-five-iteration means:

| Cost | Escape | Capture | Time | Terminal stamina | Exhausted fraction | Exhaustions/episode |
|---:|---:|---:|---:|---:|---:|---:|
| 0x | 0.9881 | 0.0119 | 3.7442 | 1.0000 | 0.0000 | 0.0000 |
| 1x | 0.9286 | 0.0714 | 3.3362 | 0.7812 | 0.0000 | 0.0000 |
| 2x | 0.9608 | 0.0392 | 3.0868 | 0.6020 | 0.0054 | 0.0486 |
| 3x | 0.9048 | 0.0952 | 3.5828 | 0.4704 | 0.0386 | 0.2609 |
| 4x | 0.9276 | 0.0724 | 3.1476 | 0.3965 | 0.0656 | 0.3247 |

At horizon 48 in the ten-episode learned-vs-learned evaluation, 0x and 1x
escaped 100%, 2x escaped 90%, 3x escaped 80%, and 4x escaped 100%. The 3x mouse
had 6.78% mean exhausted time and 0.3 exhaustion events per episode; the 4x
mouse had 3.67% and 0.2. This non-monotone evaluation result reflects different
learned policies and the tiny test set, not non-monotone physical costs. These
ten-episode outcome rates are descriptive only.

The heuristic orbit-dash mouse provides a stronger mechanics check. Against
the 3x and 4x learned cats, its horizon-48 block rate was 70% and exhausted
fractions were 46.0% and 50.6%, compared with 20% block and 19.6% exhaustion at
2x. Thus the resource mechanism is material at 3x--4x and only weakly active
for the learned mouse at 2x.

The 3x full-thrust endurance of 4.28 almost equals the 4.17 time needed to cross
one radius at maximum speed. It also produced non-universal exhaustion without
training blocks, making 3x the best physically motivated candidate from this
coarse sweep. Do not make it the default from one-seed win rates: next compare
3x across multiple training seeds, retaining 2x and 4x as weak/strong controls.
