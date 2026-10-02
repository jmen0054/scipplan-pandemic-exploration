from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# Population and initial epidemic state
# --------------------------------------------------

population = 5000.0
initial_infected = 50.0
initial_removed = 0.0

initial_susceptible = (
    population
    - initial_infected
    - initial_removed
)


# --------------------------------------------------
# Disease parameters
# --------------------------------------------------

beta_open = 0.25
beta_lockdown = 0.15
gamma = 0.20


# --------------------------------------------------
# Planning constraints
# --------------------------------------------------

infection_cap = 250.0
removed_fraction_cap = 0.20

final_removed_cap = (
    removed_fraction_cap * population
)


# --------------------------------------------------
# Planning horizon
# --------------------------------------------------

step_days = 21.0
horizon_steps = 8
total_days = step_days * horizon_steps


# --------------------------------------------------
# Initial information
# --------------------------------------------------

print(
    "Initial susceptible:",
    initial_susceptible,
)

print(
    "Initial infected:",
    initial_infected,
)

print(
    "Initial removed:",
    initial_removed,
)

print(
    "Final removed cap:",
    final_removed_cap,
)

print(
    "Total planning days:",
    total_days,
)


assert (
    initial_susceptible
    + initial_infected
    + initial_removed
    == population
)


initial_state = [
    initial_susceptible,
    initial_infected,
    initial_removed,
]


# --------------------------------------------------
# SIR differential equations
# --------------------------------------------------

def sir_derivatives(
    time,
    state,
    beta,
    gamma,
):
    susceptible, infected, removed = state

    active_population = (
        susceptible + infected
    )

    if active_population <= 0:
        new_infections = 0.0
    else:
        new_infections = (
            beta
            * susceptible
            * infected
            / active_population
        )

    susceptible_change = -new_infections

    infected_change = (
        new_infections
        - gamma * infected
    )

    removed_change = gamma * infected

    return [
        susceptible_change,
        infected_change,
        removed_change,
    ]


# --------------------------------------------------
# Reusable schedule simulator
# --------------------------------------------------

def simulate_schedule(
    schedule,
    initial_state,
    step_days,
    beta_open,
    beta_lockdown,
    gamma,
    points_per_period=200,
):
    if len(schedule) == 0:
        raise ValueError(
            "The schedule must contain "
            "at least one action."
        )

    current_state = np.array(
        initial_state,
        dtype=float,
    )

    all_times = []
    all_states = []

    for period_index, action in enumerate(
        schedule
    ):
        if action not in (0, 1):
            raise ValueError(
                "Every action must be 0 or 1."
            )

        if action == 1:
            beta = beta_lockdown
        else:
            beta = beta_open

        period_start = (
            period_index * step_days
        )

        period_end = (
            period_index + 1
        ) * step_days

        period_times = np.linspace(
            period_start,
            period_end,
            points_per_period,
        )

        period_solution = solve_ivp(
            fun=sir_derivatives,
            t_span=(
                period_start,
                period_end,
            ),
            y0=current_state,
            args=(beta, gamma),
            t_eval=period_times,
            rtol=1e-9,
            atol=1e-11,
        )

        if not period_solution.success:
            raise RuntimeError(
                period_solution.message
            )

        if period_index == 0:
            all_times.append(
                period_solution.t
            )

            all_states.append(
                period_solution.y
            )

        else:
            # Skip the duplicated switching time.
            all_times.append(
                period_solution.t[1:]
            )

            all_states.append(
                period_solution.y[:, 1:]
            )

        # Pass this period's final state
        # into the next period.
        current_state = (
            period_solution.y[:, -1]
        )

    combined_times = np.concatenate(
        all_times
    )

    combined_states = np.concatenate(
        all_states,
        axis=1,
    )

    return combined_times, combined_states


# --------------------------------------------------
# One-period open simulation
# --------------------------------------------------

open_times, open_states = simulate_schedule(
    schedule=[0],
    initial_state=initial_state,
    step_days=step_days,
    beta_open=beta_open,
    beta_lockdown=beta_lockdown,
    gamma=gamma,
)

open_final_state = open_states[:, -1]

open_final_susceptible = (
    open_final_state[0]
)

open_final_infected = (
    open_final_state[1]
)

open_final_removed = (
    open_final_state[2]
)

open_population_error = np.max(
    np.abs(
        np.sum(open_states, axis=0)
        - population
    )
)

print("\nAfter 21 open days:")

print(
    "Susceptible:",
    open_final_susceptible,
)

print(
    "Infected:",
    open_final_infected,
)

print(
    "Removed:",
    open_final_removed,
)

print(
    "Population error:",
    open_population_error,
)

assert open_population_error < 1e-6


# --------------------------------------------------
# One-period immediate-lockdown simulation
# --------------------------------------------------

lockdown_times, lockdown_states = (
    simulate_schedule(
        schedule=[1],
        initial_state=initial_state,
        step_days=step_days,
        beta_open=beta_open,
        beta_lockdown=beta_lockdown,
        gamma=gamma,
    )
)

lockdown_final_state = (
    lockdown_states[:, -1]
)

lockdown_final_susceptible = (
    lockdown_final_state[0]
)

lockdown_final_infected = (
    lockdown_final_state[1]
)

lockdown_final_removed = (
    lockdown_final_state[2]
)

lockdown_population_error = np.max(
    np.abs(
        np.sum(lockdown_states, axis=0)
        - population
    )
)

print("\nAfter 21 lockdown days:")

print(
    "Susceptible:",
    lockdown_final_susceptible,
)

print(
    "Infected:",
    lockdown_final_infected,
)

print(
    "Removed:",
    lockdown_final_removed,
)

print(
    "Population error:",
    lockdown_population_error,
)

assert lockdown_population_error < 1e-6


# --------------------------------------------------
# Two-period schedule: open, then lockdown
# --------------------------------------------------

schedule = [0, 1]

schedule_times, schedule_states = (
    simulate_schedule(
        schedule=schedule,
        initial_state=initial_state,
        step_days=step_days,
        beta_open=beta_open,
        beta_lockdown=beta_lockdown,
        gamma=gamma,
    )
)

day_21_index = np.argmin(
    np.abs(
        schedule_times - step_days
    )
)

state_at_day_21 = (
    schedule_states[:, day_21_index]
)

schedule_final_state = (
    schedule_states[:, -1]
)

schedule_final_susceptible = (
    schedule_final_state[0]
)

schedule_final_infected = (
    schedule_final_state[1]
)

schedule_final_removed = (
    schedule_final_state[2]
)

schedule_population_error = np.max(
    np.abs(
        np.sum(schedule_states, axis=0)
        - population
    )
)

print(
    "\nSchedule [0, 1]: "
    "open, then lockdown"
)

print(
    "State at day 21:",
    state_at_day_21,
)

print("State at day 42:")

print(
    "Susceptible:",
    schedule_final_susceptible,
)

print(
    "Infected:",
    schedule_final_infected,
)

print(
    "Removed:",
    schedule_final_removed,
)

print(
    "Population error:",
    schedule_population_error,
)

assert schedule_population_error < 1e-6


# --------------------------------------------------
# Plot 1: open versus immediate lockdown
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    open_times,
    open_states[1],
    label="Open",
    color="red",
    linewidth=2,
)

plt.plot(
    lockdown_times,
    lockdown_states[1],
    label="Lockdown",
    color="blue",
    linewidth=2,
)

plt.axhline(
    y=infection_cap,
    label="Infection cap",
    color="black",
    linestyle="--",
)

plt.xlabel("Time in days")
plt.ylabel("Number of infected people")

plt.title(
    "Open versus lockdown: "
    "first 21 days"
)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "open_vs_lockdown.png",
    dpi=200,
)


# --------------------------------------------------
# Plot 2: schedule [0, 1]
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    schedule_times,
    schedule_states[1],
    color="purple",
    linewidth=2,
    label="Schedule [0, 1]",
)

plt.axvline(
    x=step_days,
    color="blue",
    linestyle=":",
    label="Lockdown begins",
)

plt.axhline(
    y=infection_cap,
    color="black",
    linestyle="--",
    label="Infection cap",
)

plt.axvspan(
    step_days,
    2 * step_days,
    color="blue",
    alpha=0.1,
)

plt.xlabel("Time in days")
plt.ylabel("Number of infected people")

plt.title(
    "Schedule [0, 1]: "
    "open, then lockdown"
)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "open_then_lockdown.png",
    dpi=200,
)

plt.show()