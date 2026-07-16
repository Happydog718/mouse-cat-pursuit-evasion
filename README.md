# Mouse and Cat

A deterministic first-stage simulator for the circular-pool mouse-and-cat
pursuit-evasion game.

The current M1 implementation includes:

- Cartesian, acceleration-limited mouse dynamics;
- cat motion restricted to the circular boundary;
- continuous within-step shore-contact interpolation;
- finite angular capture radius and finite episode deadline;
- immutable full-state observations;
- radial/orbit-dash mouse baselines;
- current-angle and velocity-ray intercept cat baselines;
- deterministic episode traces and trajectory diagnostics.

Stamina, burst modes, delayed observations, belief estimation, and RL adapters
are intentionally deferred until the classical deterministic environment is
validated.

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
