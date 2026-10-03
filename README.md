# SCIPPlan Pandemic Planning Exploration

An exploratory Python implementation of a deterministic pandemic-planning problem inspired by Gestetner and Say's *A Metric Hybrid Planning Approach to Solving Pandemic Planning Problems with Simple SIR Models*.

This repository is a learning and verification exercise. It does **not** currently implement SCIPPlan or claim to reproduce the paper's published experiments. Its present purpose is to build a transparent numerical baseline that can later be used to check plans produced by SCIPPlan.

## Current scope

The project currently:

- simulates a simple SIR model under piecewise-constant open and lockdown actions;
- carries the epidemic state continuously between 21-day decision periods;
- checks population conservation;
- locates infection peaks between decision points using numerical event detection;
- exhaustively evaluates all `2^8 = 256` eight-period schedules;
- finds feasible schedules with the minimum number of lockdown periods;
- plots both feasible and infeasible example schedules; and
- records a preliminary runtime measurement for the exhaustive baseline.

## Model

The state variables are:

- `S`: susceptible population;
- `I`: infected population; and
- `R`: removed population.

For a period with constant transmission rate `beta`, the model is:

```text
dS/dt = -beta * S * I / (S + I)
dI/dt =  beta * S * I / (S + I) - gamma * I
dR/dt =  gamma * I
```

The action encoding is:

- `0`: open, using `beta = 0.25`;
- `1`: lockdown, using `beta = 0.15`.

The removal rate is `gamma = 0.20`.

## Experimental configuration

| Quantity | Value |
|---|---:|
| Population | 5,000 |
| Initial susceptible | 4,950 |
| Initial infected | 50 |
| Initial removed | 0 |
| Decision-period length | 21 days |
| Number of periods | 8 |
| Total horizon | 168 days |
| Infection cap | 250 |
| Final removed cap | 1,000 (20% of population) |

A schedule is considered feasible when:

```text
I(t) <= 250 for every time t in the planning horizon
R(168) <= 1000
```

The baseline objective is to minimise the number of lockdown periods. When multiple schedules use the same minimum number, the current implementation selects the schedule with the lowest final removed population.

## Continuous-time peak checking

Checking infections only at the 21-day decision boundaries could miss a violation occurring inside a period. From the infected-state equation,

```text
dI/dt = I * (beta * S / (S + I) - gamma)
```

an interior stationary point with `I > 0` occurs when:

```text
beta * S / (S + I) - gamma = 0
```

The implementation supplies this expression to SciPy's event detection. It checks the initial state, all switching boundaries, and event-located interior peaks. Solver tolerances are set to `rtol=1e-9` and `atol=1e-11`.

## Baseline result

For the current eight-period instance:

| Result | Value |
|---|---:|
| Candidate schedules | 256 |
| Feasible schedules | 80 |
| Minimum lockdown periods | 4 |
| Feasible schedules with 4 lockdowns | 14 |
| Selected schedule | `(1, 1, 1, 1, 0, 0, 0, 0)` |
| Continuous-time peak infected | 50.0 at day 0 |
| Final removed | approximately 380.68 |

The selected schedule applies lockdown for the first 84 days and remains open for the final 84 days. Under the current deterministic model, infections fall during the initial lockdown periods and remain below the initial value after reopening.

![Selected feasible baseline schedule](best_baseline_schedule.png)

The repository also includes an intentionally infeasible example, `(0, 0, 1, 1, 0, 1, 1, 1)`. Its continuous-time infection peak is approximately 288.87 at day 42, and its final removed population is approximately 2,605.32.

![Infeasible example schedule](full_schedule.png)

## Preliminary performance observation

The first implementation integrated every candidate twice: once for its trajectory and once for continuous-time peak detection. Combining both operations into one integration pass reduced the measured runtime on one local run from:

```text
2.923 seconds -> 1.803 seconds
```

This is approximately a 38.3% reduction, or a 1.62x speed-up. These numbers are preliminary, machine-dependent, and based on single runs; they are not yet a formal benchmark.

Exhaustive enumeration also scales exponentially with the number of periods, since a binary horizon of length `h` contains `2^h` schedules. It is therefore useful as a correctness baseline for small instances, not as a scalable planner.

## Running the code

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
```

Run the experiment:

```bash
python sir_baseline.py
```

The script prints the simulation and search results and generates:

- `open_vs_lockdown.png`
- `open_then_lockdown.png`
- `full_schedule.png`
- `best_baseline_schedule.png`

## Limitations

- This is a deterministic model with fixed parameters.
- Only one small eight-period instance has been evaluated.
- The exhaustive search is not SCIPPlan and does not use mixed-integer nonlinear optimisation.
- The reported speed-up is based on preliminary single-run timing.
- The current results have not yet been compared against a plan generated by SCIPPlan.
- No claim of novelty is made at this stage.

## Planned next steps

1. Install and run the public SCIPPlan implementation.
2. Obtain a SCIPPlan-generated pandemic plan and check it independently with this simulator.
3. Compare plan values and continuous-time constraint satisfaction.
4. Record solver runtime and constraint-generation behaviour as the horizon changes.
5. Only after validation, explore transmission-rate sensitivity and possible cross-scenario structure.

## References

- Ari Gestetner and Buser Say, [*A Metric Hybrid Planning Approach to Solving Pandemic Planning Problems with Simple SIR Models*](https://arxiv.org/abs/2409.11631).
- [SCIPPlan public repository](https://github.com/saybuser/SCIPPlan).

