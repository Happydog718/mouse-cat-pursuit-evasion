# Cat burst five-seed full-budget validation

## Protocol

- Seeds: `20260716--20260720`
- Game: `configs/burst_only.yaml` (cat burst enabled, mouse stamina disabled)
- Training: `configs/self_play.yaml`, 100 iterations, 64 vector environments,
  256 rollout decisions, action repeat 5
- Hidden training horizon: uniform 72--120
- Evaluation: common seed `20760716`, 50 episodes per matchup at horizons
  48, 96, and 192
- Aggregate output: `outputs/cat_burst_seed_validation`

The four additional seeds were trained in two concurrent pairs. Every run
saved all scheduled checkpoints and completed the full 600-episode scalar
evaluation. The previously completed seed `20260716` used the same configs and
evaluation seed.

## Aggregate learned-vs-learned result

Values are mean and sample standard deviation across five training seeds.

| Horizon | Escape | Capture | Block |
|---:|---:|---:|---:|
| 48 | 39.2% +/- 33.5% | 6.8% +/- 12.1% | 54.0% +/- 38.0% |
| 96 | 40.4% +/- 33.4% | 8.4% +/- 15.6% | 51.2% +/- 39.4% |
| 192 | 41.6% +/- 33.5% | 12.0% +/- 23.6% | 46.4% +/- 43.0% |

Increasing the horizon from 48 to 192 converted only 7.6 percentage points of
block: 2.4 points became escape and 5.2 became capture. Nearly half of all
episodes remained unresolved at horizon 192.

At horizon 192, mean burst use was 77.2% +/- 43.2%. Among seeds with finite
activation means, mean activation time was 0.779 +/- 0.888. These broad error
bars reflect qualitatively different learned policies rather than ordinary
sampling noise.

## Per-seed horizon-192 modes

| Seed | Escape | Capture | Block | Burst use | Mean activation | Mode |
|---:|---:|---:|---:|---:|---:|---|
| 20260716 | 94% | 6% | 0% | 100% | 0.078 | immediate burst, mouse-dominant |
| 20260717 | 46% | 0% | 54% | 0% | n/a | no burst, blocking |
| 20260718 | 42% | 54% | 4% | 98% | 0.000 | immediate burst, cat-dominant |
| 20260719 | 6% | 0% | 94% | 94% | 1.810 | burst, extreme blocking |
| 20260720 | 20% | 0% | 80% | 94% | 1.230 | burst, extreme blocking |

The same near-immediate activation can coexist with either 94% mouse escape
or 54% cat capture. Burst timing alone therefore does not identify policy
quality; the coupled mouse strategy and subsequent cat motion dominate.

## Comparison with the no-resource control

The matched no-resource five-seed aggregate used the same seeds and common
evaluation protocol.

| Variant at horizon 192 | Escape | Capture | Block |
|---|---:|---:|---:|
| no resource | 64.8% +/- 26.2% | 13.2% +/- 15.1% | 22.0% +/- 30.2% |
| cat burst only | 41.6% +/- 33.5% | 12.0% +/- 23.6% | 46.4% +/- 43.0% |

Adding burst did not raise mean learned-cat capture. Mean capture was nearly
unchanged, while mouse escape fell 23.2 points and block rose 24.4 points. In
this implementation and training protocol, burst increases equilibrium-
selection instability and relocates many outcomes into long unresolved play.
This is not evidence that the physical ability itself makes permanent denial
possible.

## Cross-opponent robustness

At horizon 192:

- learned mouse vs fixed intercept cat: escape `65.6% +/- 18.5%`, capture
  `18.8% +/- 19.5%`, block `15.6% +/- 26.0%`;
- fixed orbit-dash mouse vs learned burst cat: escape `99.6% +/- 0.9%`, capture
  `0.4% +/- 0.9%`, block `0%`.

The no-resource learned mouse vs intercept control was `71.6% / 26.8% / 1.6%`.
Thus burst-trained mice were also less decisive against the fixed cat. The
learned burst cats almost never stopped the fixed classical mouse, so their
self-play behavior is not robust interception.

## Deterministic Bernoulli audit

Training samples the Bernoulli burst action, while evaluation uses its
deterministic `p >= 0.5` action. On 4,096 common full-curriculum initial states,
mean initial activation probabilities for seeds 16--20 were respectively
`0.823`, `0.000041`, `0.781`, `0.369`, and `0.478`; fractions above 0.5 were
`92.7%`, `0%`, `96.9%`, `28.0%`, and `51.3%`.

This confirms that seed 17 genuinely learned an extremely low activation
hazard rather than being merely hidden by the deterministic threshold. Seeds
19 and 20 retain state-dependent mixed probabilities, so a future stochastic-
policy evaluation would still be a useful secondary diagnostic, but it should
not replace the common deterministic control.

## Conclusion

The one-use burst mechanic is functioning, but latest-opponent PPO self-play
does not reliably discover selective burst timing or robust interception. It
has at least four attractors: mouse-dominant immediate burst, cat-dominant
immediate burst, burst-plus-blocking, and no-burst blocking. The resource does
not solve the pre-existing seed instability and should not yet be combined
with mouse stamina for a headline experiment.

The next learning work should focus on the generic hybrid-policy learning
problem: activation-hazard diagnostics, stochastic-policy evaluation, and
opponent diversity or exploration that does not encode a prescribed
orbit/dash phase or hand-written burst trigger.
