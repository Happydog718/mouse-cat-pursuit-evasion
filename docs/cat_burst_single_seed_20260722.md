# Cat burst single-seed full-budget run

## Protocol

- Game config: `configs/burst_only.yaml`
- Training config: `configs/self_play.yaml`
- Seed: `20260716`
- Cat burst: enabled
- Mouse stamina: disabled
- Training: 100 iterations, 64 vector environments, 256 rollout decisions,
  action repeat 5
- Hidden training horizon: uniformly sampled from 72 to 120
- Evaluation: 50 episodes per matchup at horizons 48, 96, and 192
- Output: `outputs/cat_burst_single_seed_20260722`

Training took 272 seconds on CUDA; the complete command including the scalar
evaluation took 403 seconds.

## Final evaluation

All three evaluation horizons produced the same outcome rates, so there were
no unresolved episodes beyond horizon 48.

| Mouse | Cat | Escape | Capture | Block | Burst use | Mean activation |
|---|---|---:|---:|---:|---:|---:|
| learned | learned | 94% | 6% | 0% | 100% | 0.078 |
| learned | intercept | 56% | 44% | 0% | 0% | n/a |
| orbit-dash | learned | 100% | 0% | 0% | 98% | 0.050 |
| orbit-dash | intercept | 100% | 0% | 0% | 0% | n/a |

In learned-vs-learned evaluation, mean escape time was 6.61 and mean capture
time was 12.99. Mean mode-time fractions were 20.2% normal, 28.6% burst, 29.4%
weak, and 21.8% cooldown. The fractions are episode-normalized means, so they
need not equal fixed-duration ratios.

## Same-seed no-resource comparison

The matching no-resource seed is `outputs/self_play_general_sum`.

| Horizon | Variant | Escape | Capture | Block |
|---:|---|---:|---:|---:|
| 48 | no burst | 76% | 10% | 14% |
| 48 | burst-only | 94% | 6% | 0% |
| 96 | no burst | 84% | 10% | 6% |
| 96 | burst-only | 94% | 6% | 0% |
| 192 | no burst | 90% | 10% | 0% |
| 192 | burst-only | 94% | 6% | 0% |

Burst removed short-horizon blocks, but those outcomes primarily became mouse
escapes rather than cat captures. At horizon 192, learned-cat capture fell from
10% to 6%. This run therefore does not show that the extra cat resource helped
the learned cat.

The burst-trained mouse also escaped the fixed intercept cat in only 56% of
episodes, versus 64% for the same-seed no-resource mouse at horizon 192. Thus
the 94% learned-vs-learned escape rate is not evidence of a generally stronger
mouse. It is consistent with co-adaptation to the learned cat's early burst and
subsequent weakness.

## Training dynamics

The policy briefly explored later activation during the middle of training:
mean activation reached roughly 8--12 time units around iterations 33--36.
After the curriculum finished, it moved rapidly toward immediate activation.
Across the final ten iterations:

- mean mouse win: 79.1%;
- mean capture: 13.3%;
- mean block: 7.5%;
- burst use: 100%;
- mean activation time: 0.023.

The final deterministic evaluator activated at mean time 0.078. A rendered
representative episode shows the cat entering burst almost immediately,
crossing into the forced weak interval, and the mouse escaping at time 6.25.

## Interpretation

The implementation is working and PPO can control the discrete resource, but
this seed converged to an early-burst attractor rather than a selective
interception policy. The fixed orbit-dash mouse escaped the learned cat in all
50 episodes, which is especially strong evidence that the learned burst timing
is not robust.

Do not conclude from this seed that burst is intrinsically harmful or that the
game value changed by the reported amount. Both players were retrained and one
seed cannot separate a mechanic effect from self-play equilibrium selection.
A subsequent five-seed burst-only validation found multiple incompatible
attractors and much higher mean block than the no-resource control; see
`docs/cat_burst_seed_validation_20260722.md`. Before changing rewards, useful
diagnostics would include activation-time distributions conditioned on mouse
radius, radial velocity, angular separation, and terminal outcome.
