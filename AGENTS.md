# Mouse and Cat Project Guide

This file is the compact source of truth for agents and developers working in
this repository. Read it before exploring the codebase. Open implementation
files only when they are relevant to the current task, and update this guide
whenever architecture, rules, or milestone status changes.

## 1. Project objective

Build an analyzable and reproducible simulation of a mouse escaping from a
circular pool while a cat moves along the boundary to intercept it.

The full problem is a partially observable hybrid pursuit-evasion game with a
large experimental horizon used to make simulation finite:

- continuous two-dimensional mouse motion inside a disk;
- one-dimensional cat motion along the circular boundary;
- mouse stamina depletion and recovery;
- a cat burst, weakness, and cooldown mode machine;
- asymmetric perception/decision delays;
- finite capture radius and a hidden, randomized training horizon.

The scientific goal is to measure how stamina, burst timing, and asymmetric
delay change the classical game's critical speed ratio, winning regions, and
optimal switching behavior.

## 2. Canonical game rules

- Pool radius: `R`.
- Mouse state uses Cartesian coordinates. Polar angle is derived only when it
  is physically meaningful; it is never used as the mouse's base dynamics.
- The mouse reaches shore at its first continuous-time intersection with
  `||position|| = R`.
- Capture occurs if the cat is within angular capture radius `delta` at the
  interpolated shore-contact time.
- Failure to reach shore before an evaluation horizon is recorded as
  `blocked`, not conflated with physical capture or proof of permanent denial.
- Training horizons are randomized and hidden from actor observations. The
  actor must not receive elapsed time, remaining time, or a deadline signal.
- A hidden-horizon block gives the mouse a negative terminal reward and the
  cat zero reward. Only physical capture gives the cat positive reward.
- The mouse pays a small elapsed-time cost. Capture is slightly worse than
  blocking so this cost cannot make an early deliberate capture preferable.
- No learned component, including centralized critics, receives elapsed time,
  remaining time, or the sampled horizon.
- Each player knows its own current state and the public game parameters.
- A player sees delayed opponent history and does not know the opponent's
  controls during the unobserved interval.
- The simulator owns true state. Policies receive observations only and must
  never read true opponent state.

### Mouse model

Default form:

```text
position_dot = velocity
velocity_dot = acceleration
||velocity|| <= max_speed
||acceleration|| <= max_acceleration
```

Stamina includes recovery, nonlinear speed cost, and acceleration/turning
cost. This prevents free high-frequency direction changes near the center.
For the first stamina milestone, keep the physical maximum speed and maximum
acceleration constant while stamina is available; do not continuously scale
either limit with stamina. Stamina is an energy reserve, not a smooth actuator
multiplier. Exhaustion may temporarily disable active acceleration until a
small restart threshold is recovered, but must not instantaneously clip the
current velocity.

### Cat model

The cat state is `(angle, angular_velocity, mode, mode_timer)`. Modes are:

```text
NORMAL -> BURST -> WEAK -> COOLDOWN -> NORMAL
```

The first minimal version may allow only one burst per episode.

### Center-point invariant

The apparent infinite angular velocity as `r -> 0` is a polar-coordinate
artifact. Do not add an artificial forbidden region around the center. Use
Cartesian dynamics, finite acceleration/turning cost, and reachable-shore
reasoning instead of tracking instantaneous mouse angle near the center.

## 3. Architecture and dependency direction

Target package layout:

```text
mouse_and_cat/
|-- AGENTS.md
|-- README.md
|-- pyproject.toml
|-- configs/
|   |-- base.yaml
|   |-- no_delay.yaml
|   |-- burst_only.yaml
|   `-- full_game.yaml
|-- src/mouse_cat/
|   |-- core/          # config, state, action, geometry, results
|   |-- dynamics/      # mouse, stamina, cat, burst, integration
|   |-- observation/   # history, delayed observation, noise, reachability
|   |-- env/           # simulator, termination, rewards, RL adapters
|   |-- policies/      # heuristic, robust, MPC, and learned policies
|   |-- render/        # plots, animations, diagnostics
|   `-- experiments/   # matches, parameter sweeps, metrics
|-- scripts/           # thin command-line entry points
`-- tests/             # unit, integration, regression tests
```

Dependency direction:

```text
core <- dynamics <- env
core <- observation <- env
env <- policies only through interfaces supplied by experiment runners
render and experiments may depend on all public interfaces
RL libraries belong in adapters/training code, never in core dynamics
```

Important separation:

1. `dynamics` advances true physical state.
2. `observation` determines what each player can see.
3. `policies` turn observations into actions.
4. `env` coordinates steps, events, termination, and rewards.
5. `experiments` run comparisons and store reproducible results.

Belief estimation belongs to a policy or estimator, not to true physics.

## 4. Core interfaces

Expected data objects:

```text
MouseState(position, velocity, stamina, exhausted)
CatState(angle, angular_velocity, mode, mode_time_remaining, burst_available)
GameState(time, mouse, cat, terminated)
MouseAction(acceleration)
CatAction(angular_velocity, activate_burst)
```

Expected policy interface:

```python
class Policy:
    def reset(self, seed: int) -> None: ...
    def act(self, observation): ...
```

State/action objects should be typed and preferably immutable. NumPy arrays
must not be shared in a way that lets policies mutate simulator state.

## 5. Simulation step contract

Every environment step follows this order:

1. Obtain actions from the current player observations.
2. Validate and clip actions; record any clipping.
3. Process cat burst activation and mode transitions.
4. Integrate cat and mouse dynamics over the physics interval.
5. Update stamina consistently with the integrated motion.
6. Detect whether the mouse crossed the circular boundary within the step.
7. Interpolate the first contact time and position.
8. Evaluate capture at that same interpolated time.
9. Append true state to the history buffer.
10. Generate delayed observations for the next decision.
11. Compute reward, termination reason, and replay diagnostics.

Do not determine capture only at discrete step endpoints.

If delay is not an integer multiple of `dt`, interpolate historical states.
Interpolate angles on the circle, never linearly across the `-pi/pi` branch.

## 6. Reproducibility and diagnostics

- All randomness is supplied by explicit seeded generators.
- A fixed configuration and seed must reproduce an episode exactly.
- Store true states, observations delivered to both players, actions, stamina,
  cat modes, rewards, and termination events in episode replays.
- Prefer normalized units with `R = 1`; retain configurable physical scales.
- Configuration files define experimental parameters. Avoid hidden constants.
- Baseline comparisons use terminal win/loss as the primary metric. Dense RL
  shaping rewards must be reported separately because they may change policy.

## 7. Required tests and invariants

Before adding learning algorithms, cover these behaviors:

- circular distance is symmetric and wrap-safe;
- mouse speed, acceleration, and stamina remain within bounds;
- cat mode transitions and timers are deterministic;
- delay buffers return the correct past state and interpolate correctly;
- boundary contact is detected inside a time step;
- capture uses cat position at contact time, not at step end;
- no NaN or undefined angle is produced at the pool center;
- policies cannot mutate true state through observations;
- identical seeds produce identical replay data;
- decreasing `dt` produces convergent baseline outcomes near ordinary cases.

## 8. Development roadmap

Current status (2026-07-22): M0, M1, M1.5, the first learning baseline, and
both independent resource mechanics in M2 are implemented.
The repository has typed immutable state/action objects, deterministic
acceleration-limited dynamics, continuous shore-contact interpolation,
full-observation baselines, episode traces, plotting, and standard-library
tests. It also has reproducible parameter sweeps, per-trial and aggregate CSV
output, mouse-win-rate heatmaps, and time-step convergence diagnostics.
Mouse stamina is implemented as an optional reserve with cubic speed cost,
squared acceleration and lateral-turning costs, low-speed recovery, exhaustion
hysteresis, and passive drag only while exhausted. It leaves maximum speed and
acceleration fixed, is disabled in `configs/base.yaml`, and is enabled by
`configs/stamina.yaml`. Deterministic and vector learning environments share
the same resource update. A stamina-enabled mouse actor observes stamina and
the exhausted flag; the cat does not. The optional one-use cat resource follows
`NORMAL -> BURST -> WEAK -> COOLDOWN -> NORMAL`, with exact within-step mode
transitions shared by scalar and vector environments. The learned cat has a
continuous angular-velocity head plus a masked Bernoulli activation head. The
cat sees its private timer and availability; the mouse sees only the visible
mode. Burst and stamina remain disabled in `configs/base.yaml`; use
`configs/burst_only.yaml` and `configs/full_game.yaml` for the new controls.
Observation delay and external Gym/PettingZoo adapters are not yet implemented.
The repository now
includes a NumPy-vectorized training
environment, independent mouse/cat Actor-Critic networks, PPO self-play,
two-dimensional curriculum learning, annealed zero-sum auxiliary rewards,
hidden randomized training horizons, time-free actor observations,
time-free critic states, general-sum terminal rewards, a mouse-only waiting
cost, multi-horizon escape/capture/block evaluation, checkpoint tools, and
learned-policy rendering and optional historical-opponent self-play. Historical
snapshots are frozen every 10 iterations, retained in a bounded pool, sampled
per episode, and excluded from current-policy PPO updates with transition
masks. Recurrent actors are not implemented yet. Sweep results measure
the chosen heuristic policies and must not
be described as an optimal game value or equilibrium.
Resource diagnostics record terminal/minimum stamina, exhausted time and
events, gross speed/acceleration/turning costs, and gross recovery in scalar
traces, vector episodes, training CSV, evaluation CSV, and training plots.
A one-seed 20-iteration stamina smoke run and matched no-stamina run completed;
see `docs/stamina_smoke_20260717.md`. The learned stamina mouse never exhausted,
so the 1x run verifies integration but does not establish a stamina effect.
Controlled 2x, 3x, and 4x runs mapped the transition: last-five-iteration mean
exhausted time was 0.5%, 3.9%, and 6.6%. The 3x full-thrust endurance (4.28)
nearly equals one radius-crossing time (4.17), making it the next multi-seed
candidate. Keep 2x/4x as weak/strong controls; do not add cat burst yet.
A five-seed short-training validation (`20260716--20260720`) confirmed that 3x
produces a stable resource regime: final-five-iteration exhausted time was
`3.73% +/- 1.23%`, with `0.220 +/- 0.072` exhaustion events per episode and no
blocks. On a common 50-episode horizon-48 test set, learned-vs-learned escape
was `92.0% +/- 7.3%`; learned-vs-intercept escape was `62.8% +/- 6.3%` with
`0.4% +/- 0.9%` block. Details are in
`docs/stamina_3x_seed_validation_20260717.md`. Treat 3x as the working candidate
for a full-budget run, but preserve 1x/2x/4x as ablations.
A five-seed full-budget 3x validation then used the original 100-iteration,
72--120 hidden-horizon protocol and common 50-episode tests at 48/96/192. At
horizon 192, learned-vs-learned escape/capture/block was
`65.6% +/- 19.0%`, `33.6% +/- 18.6%`, and `0.8% +/- 1.1%`, versus the no-stamina
baseline's `64.8%`, `13.2%`, and `22.0%`. The block reduction primarily became
capture, not escape. Against the fixed intercept cat, escape fell from `71.6%`
to `58.0%`. One seed retained a blocking attractor during training. Details are
in `docs/stamina_3x_full_validation_20260717.md`. Treat stamina as anti-stalling
pressure and a strategic cost, not as a solved learning-stability problem.
Cat burst correctness is covered by dedicated mode, interpolation, privacy,
vector, hybrid-PPO, and checkpoint tests. A full-budget five-seed burst-only
validation (`20260716--20260720`) found horizon-192 learned-vs-learned
escape/capture/block `41.6% +/- 33.5%`, `12.0% +/- 23.6%`, and
`46.4% +/- 43.0%`, versus the matched no-resource control's
`64.8% / 13.2% / 22.0%`. Burst use was `77.2% +/- 43.2%`; individual seeds
converged to mouse-dominant immediate burst, cat-dominant immediate burst,
burst-plus-blocking, and no-burst blocking attractors. The fixed orbit-dash
mouse escaped learned burst cats in `99.6% +/- 0.9%` of episodes. Burst did not
improve mean capture and increased unresolved play. Treat this as learning-
stability evidence, not proof that the physical resource is harmful or changes
the game value by this amount. Details are in
`docs/cat_burst_seed_validation_20260722.md`. Do not combine burst with stamina
for a headline experiment until generic hybrid-policy exploration or opponent
diversity is improved; preserve burst-only and no-resource runs as controls.

### M0 - Repository foundation

- Create package metadata, configuration loading, and test setup.
- Define typed state, action, result, and policy interfaces.

### M1 - Classical deterministic game

- Constant-speed or acceleration-limited motion without stamina or delay.
- Continuous boundary-event detection and finite capture radius.
- Radial/orbit-dash mouse baselines and angle/intercept cat baselines.
- Trajectory plots and deterministic regression tests.

### M2 - Resource mechanics

- Completed: add optional mouse stamina independently, without scaling actuator
  limits or changing the default no-stamina experiments.
- Completed: add the cat burst state machine independently, initially with one
  activation per episode and no burst-specific shaping reward.
- Verify each mechanic against no-resource baselines.
- Sweep speed ratios, burst duration, and weakness duration.

### M3 - Asymmetric delayed observation

- Add history buffers, independent delays, and optional noise.
- Compare naive delayed-angle, extrapolation, and reachable-set strategies.
- Test whether apparent deception survives robust cat policies.

### M4 - RL adapters and self-play

- Completed: no-delay continuous-action PPO self-play and checkpointing.
- Completed: hidden 72--120 training horizons and evaluation at 48/96/192;
  actors and critics cannot condition on the deadline.
- Five-seed validation (`20260716--20260720`) on one common evaluation seed
  found horizon-192 learned-vs-learned escape `64.8% +/- 26.2%` and block
  `22.0% +/- 30.2%`. Three seeds reached zero block; two retained more than
  50% block. Against the fixed intercept cat, block was only `1.6% +/- 2.2%`.
  The general-sum reward helps but simultaneous latest-opponent self-play still
  has distinct decisive and looping attractors. Do not report the best seed as
  the expected result.
- A controlled five-seed `gamma = 1.0` ablation performed worse: horizon-192
  learned-vs-learned escape `49.2% +/- 37.1%`, block `33.2% +/- 46.1%`, and
  fixed-intercept block `18.0% +/- 40.2%`. Keep `gamma = 0.9995` as the default;
  `configs/self_play_gamma1.yaml` preserves the rejected ablation. GAE lambda
  and rollout truncation still limit full-episode credit assignment.
- Implemented a controlled historical-opponent variant in
  `configs/self_play_history.yaml`: `gamma = 0.9995`, no heuristic policies,
  70% current / 30% historical target mix for each active learner, snapshots
  every 10 iterations, and a maximum of 10 snapshot pairs. Keep the sampled
  matchup fixed for an episode and never train on actions emitted by a frozen
  historical actor. The realized transition fraction may differ from the
  episode-level target when matchup durations differ.
- Five-seed validation rejected the simple uniform historical pool as the new
  default. At horizon 192, learned-vs-learned escape was
  `47.6% +/- 16.3%`, capture `28.8% +/- 22.2%`, and block
  `23.6% +/- 32.9%`, versus latest-only `64.8%`, `13.2%`, and `22.0%`.
  Three pool seeds had zero block, while two had 68% and 50%; instability was
  relocated, not removed. Keep `configs/self_play.yaml` as the default and
  preserve `configs/self_play_history.yaml` as a negative ablation. If this
  line is revisited, use opponent-quality or near-win-rate prioritization
  rather than uniform snapshot sampling.
- A controlled `gae_lambda = 1.0` five-seed ablation also failed to improve
  stability. Horizon-192 learned-vs-learned escape/capture/block was
  `64.0% +/- 25.9%`, `12.8% +/- 8.8%`, and `23.2% +/- 23.9%`, essentially the
  same as the `lambda = 0.97` default. Three seeds retained 58%, 32%, and 24%
  block. Against the fixed intercept cat all five had zero block, reinforcing
  that coupled-policy attractors, not GAE lambda alone, dominate the failure.
  Preserve `configs/self_play_lambda1.yaml` as a negative ablation and keep
  `gae_lambda = 0.97` as the default.
- Implemented a persistent safe-exit potential in
  `configs/self_play_safe_exit.yaml`. It uses a 64-point Cartesian shore search
  and `beta * (gamma * Phi(next) - Phi(current))`, with zero potential at all
  terminal states and no mirrored cat reward. At `beta = 0.02`, five-seed
  horizon-192 learned-vs-learned escape/capture/block improved from
  `64.8% / 13.2% / 22.0%` to `76.8% / 23.2% / 0.0%`; every seed had zero
  block. Learned-mouse escape against the fixed intercept cat fell from 71.6%
  to 51.6%, however, so the direct-to-shore margin trades looping for a more
  predictable and less robust approach. Preserve it as a promising ablation,
  but keep `safe_exit_reward_scale = 0` in the default.
- Do not encode the classical orbit-then-dash solution, phase labels, switching
  times, or prescribed trajectories in rewards or policy structure. Those
  behaviors must emerge from learning; otherwise the experiment no longer
  tests strategy discovery.
- A subsequent five-seed scale sweep found no useful scalar compromise. At
  horizon 192, beta `0.005` yielded learned-vs-learned
  escape/capture/block `51.6% / 6.0% / 42.4%`, and beta `0.01` yielded
  `54.0% / 24.0% / 22.0%`. Fixed-intercept escape recovered to 74.4% and
  73.2%, respectively, while beta `0.02` remained the only tested scale with
  zero learned-vs-learned block but only 51.6% fixed-intercept escape. Do not
  continue hand-tuning this scalar without changing the underlying generic
  learning mechanism.
- A controlled cat-speed sweep changes only cat angular speed: ratio `3.0`
  uses `0.72`, the baseline ratio `3.542` uses `0.85`, and ratio `4.0` uses
  `0.96`. Horizon-192 learned-vs-learned escape/capture/block was
  `86.4% / 6.4% / 7.2%`, `64.8% / 13.2% / 22.0%`, and
  `30.4% / 12.8% / 56.8%`, respectively. At ratio 3.0 four seeds had zero
  block and one had 36%; at ratio 4.0 every seed blocked between 34% and 86%.
  Learned-mouse escape against the fixed intercept cat remained approximately
  constant (`73.6%`, `71.6%`, `73.2%`) and both new ratios had zero block in
  that matchup. Speed advantage strongly changes the coupled-policy attractor
  but does not by itself solve seed reliability.
- Next learning work should improve exploration or opponent diversity without
  phase-specific rewards. Preserve the latest-only zero-potential run as the
  control.
- Add recurrent policies when delayed observations are introduced.
- Add standard external RL adapters only if interoperability is needed.

### M5 - Scientific analysis

- Produce winning-region and phase-diagram sweeps.
- Estimate critical speed ratios and switching thresholds.
- Run ablations for stamina, burst, delay asymmetry, noise, and policy memory.

## 9. Runtime environment

Primary Python environment:

```text
D:\ANACONDA\envs\py310\python.exe
Python 3.10.19
```

Verified core packages include NumPy, SciPy, Matplotlib, Pandas, PyYAML,
PyTorch 2.8 with CUDA 12.8, Ray, TensorBoard, OpenCV, JupyterLab, and tqdm.
The NVIDIA GeForce RTX 4060 Laptop GPU passed a CUDA tensor smoke test.

Packages known to be absent at the time this guide was created include
`pytest`, `gymnasium`, `pettingzoo`, and `stable-baselines3`. Install them only
when their milestone requires them, and record dependencies in
`pyproject.toml` rather than relying on undocumented environment state.

Use the absolute interpreter path for automated commands so execution does not
depend on shell activation.

## 10. Efficient reading order

For future tasks, use this order and stop as soon as enough context is known:

1. Read this file.
2. Read `README.md` for user-facing commands and current results, if present.
3. Inspect `git status` and a shallow file listing.
4. Open only the relevant public interfaces in `core/` and `env/`.
5. Open the specific implementation and corresponding tests being changed.
6. Avoid reading generated results, replay logs, checkpoints, or whole source
   trees unless the task explicitly requires them.

When completing a milestone or changing a rule, update sections 2, 3, 7, and
8 as appropriate. Keep this file concise; link to focused design documents if
details eventually outgrow this guide.
