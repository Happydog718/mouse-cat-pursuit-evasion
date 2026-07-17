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

Before a full multi-seed study, run a controlled stamina-cost calibration (for
example 1x/2x/4x cost multipliers) and select a range in which exhaustion is
possible but not inevitable. Preserve the current 1x setting and the disabled
version as controls. Do not add cat burst until the resource regime is chosen.
