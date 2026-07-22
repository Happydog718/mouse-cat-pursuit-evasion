# Mouse and Cat

A simulator and PPO self-play baseline for the circular-pool mouse-and-cat
pursuit-evasion game.

The current implementation includes:

- Cartesian, acceleration-limited mouse dynamics;
- cat motion restricted to the circular boundary;
- continuous within-step shore-contact interpolation;
- finite angular capture radius and continuous boundary events;
- immutable full-state observations;
- radial/orbit-dash mouse baselines;
- current-angle and velocity-ray intercept cat baselines;
- deterministic episode traces and trajectory diagnostics.
- an optional mouse stamina reserve with nonlinear speed, acceleration, and
  turning costs;
- exhaustion hysteresis, passive exhausted-state drag, and low-speed recovery;
- matching stamina dynamics in the deterministic and vectorized RL environments.
- an optional one-use cat burst with deterministic burst, weakness, cooldown,
  and return-to-normal transitions;
- a hybrid PPO cat actor with continuous angular velocity and a masked
  Bernoulli burst decision.

Delayed observations and belief estimation remain later milestones. Stamina
and cat burst are disabled in `configs/base.yaml`, so previous classical and
learning results remain reproducible.

## Run one episode

Use the project's primary Python environment directly:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\play_match.py
```

Available policy choices:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\play_match.py `
  --mouse radial `
  --cat angle-follow `
  --output outputs\radial_vs_follow.png
```

The script prints the winner, termination reason, terminal time, and angular
separation. It also writes a trajectory and control-diagnostic plot.

## Run tests

The first version uses Python's standard-library test runner, so it does not
require `pytest`:

```powershell
D:\ANACONDA\envs\py310\python.exe -m unittest discover -t . -s tests -v
```

## Mouse stamina

Use [configs/stamina.yaml](configs/stamina.yaml) to enable the first resource
mechanic. Stamina does not continuously reduce maximum speed or maximum
acceleration. While energy remains, the mouse retains its full actuator limits.
Energy drains from cubic normalized speed, squared acceleration effort, and an
extra squared lateral-turning effort. Rest or low-speed coasting restores it.

At zero stamina, active acceleration is disabled. Existing velocity is not
clipped; passive drag slows the mouse until energy reaches the restart
threshold, after which full control returns. The mouse actor observes its own
normalized stamina and exhausted flag, while the cat does not receive them.
Run the deterministic smoke check with:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\check_stamina.py
```

The parameters are an initial calibration, not a biological claim. Future
experiments should sweep the cost, recovery, drag, and restart values rather
than fitting conclusions to this one setting.

Training and evaluation CSV files report terminal/minimum stamina, exhausted
time fraction, exhaustion count, cumulative speed/acceleration/turning costs,
and cumulative recovery. The training plot includes resource-state and energy-
budget panels. A reproducible 20-iteration integration run and its limitations
are documented in
[docs/stamina_smoke_20260717.md](docs/stamina_smoke_20260717.md).
Controlled 2x, 3x, and 4x cost configurations are available under `configs/`.
The 2x run was weakly binding, while 3x and 4x produced measurable but non-
universal learned-mouse exhaustion. The physically motivated candidate is 3x,
whose 4.28 full-thrust endurance nearly matches one radius-crossing time; it
was stable across a five-seed short-training validation and is now the working
candidate for a full-budget stamina run. See
[docs/stamina_3x_seed_validation_20260717.md](docs/stamina_3x_seed_validation_20260717.md).

The subsequent five-seed full-budget comparison found that 3x reduced
learned-vs-learned horizon-192 block from `22.0%` to `0.8%`, while escape stayed
essentially unchanged (`64.8%` to `65.6%`) and capture rose from `13.2%` to
`33.6%`. It is an effective anti-stalling pressure, not a general solution to
learning instability or a free improvement in mouse performance. See
[docs/stamina_3x_full_validation_20260717.md](docs/stamina_3x_full_validation_20260717.md).

## Cat burst

Use [configs/burst_only.yaml](configs/burst_only.yaml) to enable the first cat
resource mechanic without mouse stamina, or
[configs/full_game.yaml](configs/full_game.yaml) to enable both resources. The
cat may activate one burst per episode:

```text
NORMAL -> BURST -> WEAK -> COOLDOWN -> NORMAL
```

Burst increases the angular-speed limit, weakness lowers it, and cooldown
restores ordinary speed while keeping the one-use skill unavailable. Mode
transitions are integrated inside each physics step, so contact-time capture
uses the exact piecewise cat motion. The mouse observes the cat's visible mode
but not its private timer or remaining availability. The learned cat uses a
continuous angular-velocity head and a Bernoulli activation head; invalid
activation states are masked out of PPO.

Train a burst-only learning run with:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\train_self_play.py `
  --base-config configs\burst_only.yaml `
  --output-dir outputs\cat_burst_self_play
```

Training and evaluation CSV files include burst use rate, activation time,
invalid request count, and time fractions in all four cat modes. The initial
parameters are an experimental starting point, not a calibrated optimum.

A five-seed full-budget burst-only validation found horizon-192
learned-vs-learned escape/capture/block `41.6% +/- 33.5%`,
`12.0% +/- 23.6%`, and `46.4% +/- 43.0%`. The matched no-resource result was
`64.8% / 13.2% / 22.0%`: burst did not improve mean capture and substantially
increased unresolved play. Individual seeds converged to immediate-burst,
no-burst, and blocking attractors. The fixed orbit-dash mouse escaped learned
burst cats in `99.6%` of episodes. See
[docs/cat_burst_seed_validation_20260722.md](docs/cat_burst_seed_validation_20260722.md).

## Run repeated parameter experiments

The default sweep varies the cat/mouse linear speed ratio, mouse initial
radius, initial relative angle, and small reproducible initial-condition
perturbations. It also checks a reference episode at four physics time steps.

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\run_sweep.py
```

The command writes these ignored runtime artifacts under `outputs/sweep/`:

```text
trials.csv            # one row per episode
summary.csv           # aggregated mouse win rates
convergence.csv       # time-step comparison
mouse_win_rate.png    # speed ratio / initial radius heatmap
convergence.png       # terminal-value convergence diagnostics
```

Edit [configs/sweep.yaml](configs/sweep.yaml) to change the parameter grid,
repetition count, policies, perturbation size, or convergence time steps. The
results describe the selected heuristic policies; they are not estimates of
the optimal game value.

## Configuration

The default configuration is [configs/base.yaml](configs/base.yaml). All
simulation constants are explicit; avoid adding hidden constants to policies
or dynamics.

See [AGENTS.md](AGENTS.md) for the canonical rules, architecture contract,
testing invariants, and development roadmap.

## Train with PPO self-play

The learning system uses two independent Actor-Critic networks. The mouse
directly emits normalized two-dimensional acceleration. The cat emits
normalized angular velocity and, when burst is enabled, a discrete activation
decision. Neither actor contains orbit, dash, interception, or switching rules.

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\train_self_play.py `
  --output-dir outputs\self_play_general_sum
```

Training uses 64 parallel NumPy environments and PPO on the configured CUDA
device. A two-dimensional curriculum expands both the mouse initial-radius
range and the cat/mouse relative-angle range. Radial-progress and angular-
tracking potential differences are early auxiliary rewards; both anneal to
zero at the end of the curriculum, so the final 30 iterations use terminal
win/loss reward only.

The training deadline is deliberately hidden from every learned component.
Each vector environment samples a private horizon uniformly from 72 to 120
time units; neither actor nor centralized critic receives a clock or remaining-
time feature. Escape pays the mouse `+1` and the cat `-1`; capture pays the cat
`+1` and the mouse `-1.1`; a hidden-horizon block pays the mouse `-1` and the
cat `0`. The mouse also pays a small `0.0005` cost per unit of elapsed time.
This general-sum reward makes unresolved waiting costly to the player that can
choose when to attempt shore contact without treating simulation cutoff as a
cat capture.

Important learning artifacts are:

```text
outputs/self_play_general_sum/training.csv
outputs/self_play_general_sum/training.png
outputs/self_play_general_sum/evaluation.csv
outputs/self_play_general_sum/horizon_evaluation.png
outputs/self_play_general_sum/checkpoints/final.pt
```

Evaluate or render the final checkpoint with:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\evaluate_self_play.py `
  --checkpoint outputs\self_play_general_sum\checkpoints\final.pt `
  --horizons 48 96 192

D:\ANACONDA\envs\py310\python.exe scripts\render_learned_match.py `
  --checkpoint outputs\self_play_general_sum\checkpoints\final.pt `
  --horizon 96
```

Evaluation reports `escape`, `capture`, and `block` separately at several
hidden horizons. A block is evidence that the cat delayed the tested mouse for
that long, not a proof that escape is impossible. Comparing horizons reveals
how many short-horizon blocks later resolve into escapes or captures.

For seed validation, train additional runs with `--seed`, then aggregate them:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\train_self_play.py `
  --seed 20260717 `
  --output-dir outputs\self_play_general_sum_seed_20260717

D:\ANACONDA\envs\py310\python.exe scripts\summarize_self_play_seeds.py `
  outputs\self_play_general_sum `
  outputs\self_play_general_sum_seed_20260717 `
  --output-dir outputs\self_play_seed_validation
```

Across seeds `20260716--20260720`, all policies were reevaluated on the same
50-episode test set (`evaluation_seed = 20760716`). At horizon 192, learned-vs-
learned mean escape was `64.8% +/- 26.2%`, capture `13.2% +/- 15.1%`, and block
`22.0% +/- 30.2%` (sample standard deviation across training seeds). Three of
five seeds had zero block while two retained more than 50% block, so the reward
change helps but does not reliably eliminate the looping attractor. Against
the fixed intercept cat, horizon-192 escape was `71.6% +/- 14.4%` and block was
only `1.6% +/- 2.2%`, indicating that simultaneous opponent learning is a
major source of instability.

The default config remains simultaneous self-play against the latest opponent
so that earlier results stay reproducible. A controlled historical-opponent
variant is available in `configs/self_play_history.yaml`:

```powershell
D:\ANACONDA\envs\py310\python.exe scripts\train_self_play.py `
  --training-config configs\self_play_history.yaml `
  --output-dir outputs\self_play_history
```

After each 10 training iterations, the variant freezes both current actors and
adds them to a pool of at most 10 snapshot pairs. For each learner's active
episodes, the target mixture is 70% latest opponent and 30% uniformly sampled
historical opponent. A sampled matchup remains fixed until that episode ends.
Historical actors generate actions only: their transitions are masked out of
the current actor's PPO update. `training.csv` records the pool size and the
realized transition-weighted historical fraction; this fraction can differ
from 30% when matchup episode lengths differ. No hand-written mouse or cat
policy is included in this experiment. Recurrent policies remain a later
milestone.

The controlled five-seed result does **not** support adopting this simple
uniform pool as the new default. On the same common 50-episode test set, at
horizon 192 learned-vs-learned escape fell from `64.8% +/- 26.2%` to
`47.6% +/- 16.3%`; capture rose from `13.2% +/- 15.1%` to
`28.8% +/- 22.2%`; and block changed from `22.0% +/- 30.2%` to
`23.6% +/- 32.9%`. Three of five history-pool seeds had zero block, but the
other two had 68% and 50%, so the looping attractor moved between seeds rather
than disappearing. Against the fixed intercept cat, horizon-192 escape also
fell from 71.6% to 67.6%. Keep `configs/self_play.yaml` as the validated
latest-only default and treat `configs/self_play_history.yaml` as a negative
ablation. A future pool experiment should prioritize informative or
near-matched opponents instead of uniformly sampling every snapshot.

### Discount-factor ablation

The five-seed `gamma = 1.0` experiment is reproducible with
`configs/self_play_gamma1.yaml`. It changed no other learning parameter. At
horizon 192, learned-vs-learned escape fell from `64.8% +/- 26.2%` to
`49.2% +/- 37.1%`, while block rose from `22.0% +/- 30.2%` to
`33.2% +/- 46.1%`. Against the fixed intercept cat, block rose from
`1.6% +/- 2.2%` to `18.0% +/- 40.2%`. Therefore `gamma = 1.0` is retained as
an ablation config but is not the default; `configs/self_play.yaml` remains at
the better validated `gamma = 0.9995`.

GAE still uses `lambda = 0.97` and 256-step rollouts, so changing gamma alone
does not provide full-episode Monte Carlo credit assignment. The result is
consistent with increased value-target variance without reliable removal of
the looping attractor.

### GAE-lambda ablation

`configs/self_play_lambda1.yaml` changes only `gae_lambda` from `0.97` to
`1.0`; gamma remains `0.9995`, historical sampling remains disabled, and all
rewards and training budgets match the default. The same five training seeds
and common 50-episode evaluation set showed no material improvement at horizon
192. Learned-vs-learned escape was `64.0% +/- 25.9%`, capture
`12.8% +/- 8.8%`, and block `23.2% +/- 23.9%`, compared with the default
`64.8% +/- 26.2%`, `13.2% +/- 15.1%`, and `22.0% +/- 30.2%`.

Three of five seeds still had substantial learned-vs-learned block rates
(`58%`, `32%`, and `24%`). Against the fixed intercept cat, all five seeds had
zero horizon-192 block, but mean escape fell from `71.6%` to `67.2%`.
Increasing GAE lambda alone therefore does not solve the coupled-policy
attractor. Preserve this config as a negative ablation and keep the default at
`gae_lambda = 0.97`; the next reward-focused experiment should retain a small,
policy-consistent safe-exit potential after curriculum shaping ends.

### Persistent safe-exit potential

`configs/self_play_safe_exit.yaml` restores the default `gamma = 0.9995` and
`gae_lambda = 0.97` and changes only `safe_exit_reward_scale` from `0` to
`0.02`. For 64 candidate shore points, the potential estimates the best
normalized margin between the cat's shortest boundary travel time into the
capture angle and the mouse's optimistic straight-line travel time. The mouse
receives `beta * (gamma * Phi(next) - Phi(current))`; every terminal state has
zero potential. The calculation uses Cartesian mouse position and remains
finite and rotation-invariant at the center. It is not mirrored into the cat
reward and remains active after the curriculum shaping multiplier reaches
zero.

This experiment removed the measured looping outcome but introduced a
robustness tradeoff. Across the same five seeds at horizon 192,
learned-vs-learned escape/capture/block changed from
`64.8% / 13.2% / 22.0%` to `76.8% / 23.2% / 0.0%`; all five seeds had zero
block. However, learned-mouse escape against the fixed intercept cat fell from
`71.6%` to `51.6%`, with capture rising to `48.4%`. The potential therefore
successfully turns waiting into decisive play, but its direct-to-shore time
model can favor predictable approaches and does not yet produce a generally
robust escape policy. Keep the default scale at zero while preserving this
promising ablation for a smaller-scale sweep. Future rewards must not encode
the known orbit-then-dash phases, switching time, or a prescribed trajectory;
those strategies are required to emerge from learning.

The controlled five-seed scale sweep is preserved in
`configs/self_play_safe_exit_005.yaml` and
`configs/self_play_safe_exit_010.yaml`. At horizon 192, beta `0.005` produced
learned-vs-learned escape/capture/block `51.6% / 6.0% / 42.4%`; beta `0.01`
produced `54.0% / 24.0% / 22.0%`. Their learned-mouse escape rates against the
fixed intercept cat were `74.4%` and `73.2%`, respectively. Thus the smaller
scales recover fixed-opponent performance but fail to suppress looping; beta
`0.02` suppresses looping but reduces fixed-opponent escape to `51.6%`. No
tested scale achieves both objectives, so further scalar tuning of this direct
time-margin potential is not the next priority.

### Cat-speed experiment

`configs/base_cat_ratio_3.yaml` and `configs/base_cat_ratio_4.yaml` change only
the cat maximum angular speed to `0.72` and `0.96`, giving cat/mouse maximum
speed ratios `3.0` and `4.0`; the original ratio is approximately `3.542`.
Both experiments use the original PPO rewards, `gae_lambda = 0.97`, no history
pool, and no safe-exit potential.

At horizon 192, lowering the ratio to `3.0` changed learned-vs-learned
escape/capture/block from `64.8% / 13.2% / 22.0%` to
`86.4% / 6.4% / 7.2%`. Four seeds had zero block, while one retained 36%, so
additional physical advantage greatly reduces but does not eliminate the
learning attractor. Raising the ratio to `4.0` produced
`30.4% / 12.8% / 56.8%`; every seed blocked between 34% and 86%.

In contrast, learned-mouse escape against the fixed intercept cat stayed near
constant across ratios `3.0`, `3.542`, and `4.0` (`73.6%`, `71.6%`, and
`73.2%`), with zero horizon-192 block at both new ratios. The strong speed
effect is therefore specific to coupled learned-vs-learned behavior rather
than a simple monotonic loss of physical escapability.
