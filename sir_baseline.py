from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt
from itertools import product
from time import perf_counter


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

initial_state = [
    initial_susceptible,
    initial_infected,
    initial_removed,
]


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
    removed_fraction_cap
    * population
)


# --------------------------------------------------
# Planning horizon
# --------------------------------------------------

step_days = 21.0
horizon_steps = 8

total_days = (
    step_days
    * horizon_steps
)


# --------------------------------------------------
# Display the initial setup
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


# Check that the initial population is correct
assert (
    initial_susceptible
    + initial_infected
    + initial_removed
    == population
)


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
        susceptible
        + infected
    )

    new_infections = (
        beta
        * susceptible
        * infected
        / active_population
    )

    susceptible_change = (
        -new_infections
    )

    infected_change = (
        new_infections
        - gamma * infected
    )

    removed_change = (
        gamma * infected
    )

    return [
        susceptible_change,
        infected_change,
        removed_change,
    ]
    
    
# --------------------------------------------------
# Event used to locate an infection peak
# --------------------------------------------------

def infection_peak_event(
    time,
    state,
    beta,
    gamma,
):
    susceptible, infected, removed = state

    active_population = (
        susceptible
        + infected
    )

    infection_growth_rate = (
        beta
        * susceptible
        / active_population
        - gamma
    )

    return infection_growth_rate


# Only detect a crossing from positive to negative.
# That corresponds to infections changing
# from increasing to decreasing.
infection_peak_event.direction = -1

# Continue solving after locating the event.
infection_peak_event.terminal = False


# --------------------------------------------------
# Simulate any open/lockdown schedule
#
# 0 means open
# 1 means lockdown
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

    for period_index, action in enumerate(schedule):
        if action not in (0, 1):
            raise ValueError(
                "Every action must be 0 or 1."
            )

        if action == 1:
            beta = beta_lockdown
        else:
            beta = beta_open

        period_start = (
            period_index
            * step_days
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
            args=(
                beta,
                gamma,
            ),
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
            # Skip the duplicated boundary point
            all_times.append(
                period_solution.t[1:]
            )

            all_states.append(
                period_solution.y[:, 1:]
            )

        # The final state of this period becomes
        # the initial state of the next period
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

    return (
        combined_times,
        combined_states,
    )
    
# --------------------------------------------------
# Locate the continuous-time infection peak
# --------------------------------------------------

def find_continuous_peak(
    schedule,
    initial_state,
    step_days,
    beta_open,
    beta_lockdown,
    gamma,
):
    current_state = np.array(
        initial_state,
        dtype=float,
    )

    # The initial state is also a possible peak.
    peak_infected = current_state[1]
    peak_time = 0.0

    for period_index, action in enumerate(
        schedule
    ):
        if action == 1:
            beta = beta_lockdown
        else:
            beta = beta_open

        period_start = (
            period_index
            * step_days
        )

        period_end = (
            period_index + 1
        ) * step_days

        period_solution = solve_ivp(
            fun=sir_derivatives,
            t_span=(
                period_start,
                period_end,
            ),
            y0=current_state,
            args=(
                beta,
                gamma,
            ),
            events=infection_peak_event,
            rtol=1e-9,
            atol=1e-11,
        )

        if not period_solution.success:
            raise RuntimeError(
                period_solution.message
            )

        # Check the state at the end of the period.
        period_end_infected = (
            period_solution.y[1, -1]
        )

        if period_end_infected > peak_infected:
            peak_infected = (
                period_end_infected
            )

            peak_time = period_end

        # Check any interior peak located
        # by the event function.
        for event_time, event_state in zip(
            period_solution.t_events[0],
            period_solution.y_events[0],
        ):
            event_infected = (
                event_state[1]
            )

            if event_infected > peak_infected:
                peak_infected = (
                    event_infected
                )

                peak_time = (
                    event_time
                )

        current_state = (
            period_solution.y[:, -1]
        )

    return (
        peak_infected,
        peak_time,
    )


# --------------------------------------------------
# One open period
# --------------------------------------------------

open_times, open_states = simulate_schedule(
    schedule=[0],
    initial_state=initial_state,
    step_days=step_days,
    beta_open=beta_open,
    beta_lockdown=beta_lockdown,
    gamma=gamma,
)

open_final_state = (
    open_states[:, -1]
)

print("\nAfter 21 open days:")

print(
    "Susceptible:",
    open_final_state[0],
)

print(
    "Infected:",
    open_final_state[1],
)

print(
    "Removed:",
    open_final_state[2],
)

open_population_error = np.max(
    np.abs(
        np.sum(
            open_states,
            axis=0,
        )
        - population
    )
)

print(
    "Population error:",
    open_population_error,
)

assert open_population_error < 1e-6


# --------------------------------------------------
# One lockdown period
# --------------------------------------------------

lockdown_times, lockdown_states = simulate_schedule(
    schedule=[1],
    initial_state=initial_state,
    step_days=step_days,
    beta_open=beta_open,
    beta_lockdown=beta_lockdown,
    gamma=gamma,
)

lockdown_final_state = (
    lockdown_states[:, -1]
)

print("\nAfter 21 lockdown days:")

print(
    "Susceptible:",
    lockdown_final_state[0],
)

print(
    "Infected:",
    lockdown_final_state[1],
)

print(
    "Removed:",
    lockdown_final_state[2],
)

lockdown_population_error = np.max(
    np.abs(
        np.sum(
            lockdown_states,
            axis=0,
        )
        - population
    )
)

print(
    "Population error:",
    lockdown_population_error,
)

assert lockdown_population_error < 1e-6

# --------------------------------------------------
# Generate every possible eight-period schedule
# --------------------------------------------------

candidate_schedules = list(
    product(
        [0, 1],
        repeat=horizon_steps,
    )
)

print(
    "\nNumber of possible schedules:",
    len(candidate_schedules),
)

print(
    "First five possible schedules:"
)

for candidate_schedule in candidate_schedules[:5]:
    print(candidate_schedule)
# --------------------------------------------------
# Test every candidate schedule
# --------------------------------------------------
search_start_time = perf_counter()
feasible_results = []

for candidate_schedule in candidate_schedules:
    candidate_times, candidate_states = (
        simulate_schedule(
            schedule=candidate_schedule,
            initial_state=initial_state,
            step_days=step_days,
            beta_open=beta_open,
            beta_lockdown=beta_lockdown,
            gamma=gamma,
        )
    )
    
    candidate_peak, candidate_peak_day = (  
        find_continuous_peak(
            schedule=candidate_schedule,
            initial_state=initial_state,
            step_days=step_days,
            beta_open=beta_open,
            beta_lockdown=beta_lockdown,
            gamma=gamma,
        )
    )

    

    candidate_final_removed = (
        candidate_states[2, -1]
    )

    infection_safe = (
        candidate_peak
        <= infection_cap
    )

    removed_safe = (
        candidate_final_removed
        <= final_removed_cap
    )

    if infection_safe and removed_safe:
        feasible_results.append(
            {
                "schedule": candidate_schedule,
                "lockdowns": sum(
                    candidate_schedule
                ),
                "peak_infected": (
                    candidate_peak
                ),
                "peak_day": (
                    candidate_peak_day
                ),
                "final_removed": (
                    candidate_final_removed
                ),
            }
        )


search_end_time = perf_counter()

search_elapsed_time = (
    search_end_time
    - search_start_time
)

average_time_per_schedule = (
    search_elapsed_time
    / len(candidate_schedules)
)

print(
    "\nExhaustive search time:",
    search_elapsed_time,
    "seconds",
)

print(
    "Average time per schedule:",
    average_time_per_schedule,
    "seconds",
)
print(
    "\nNumber of feasible schedules:",
    len(feasible_results),
)



# --------------------------------------------------
# Find schedules with the fewest lockdown periods
# --------------------------------------------------

if len(feasible_results) > 0:
    minimum_lockdowns = min(
        result["lockdowns"]
        for result in feasible_results
    )

    minimum_lockdown_results = [
        result
        for result in feasible_results
        if result["lockdowns"]
        == minimum_lockdowns
    ]

    # If several schedules use the same minimum
    # number of lockdowns, select the one with
    # the lowest final removed population.
    best_result = min(
        minimum_lockdown_results,
        key=lambda result: (
            result["final_removed"]
        ),
    )

    print(
        "Minimum number of lockdown periods:",
        minimum_lockdowns,
    )

    print(
        "Number of feasible schedules "
        "with this minimum:",
        len(minimum_lockdown_results),
    )

    print(
        "Selected baseline schedule:",
        best_result["schedule"],
    )

    print(
        "Continuous-time peak infected:",
        best_result["peak_infected"],
    )

    print(
        "Continuous-time peak day:",
        best_result["peak_day"],
    )

    print(
        "Final removed:",
        best_result["final_removed"],
    )
    
    

    
else:
    print(
        "No feasible schedule was found."
    )


    


# --------------------------------------------------
# Two-period schedule: open, then lockdown
# --------------------------------------------------

two_period_schedule = [
    0,
    1,
]

two_period_times, two_period_states = (
    simulate_schedule(
        schedule=two_period_schedule,
        initial_state=initial_state,
        step_days=step_days,
        beta_open=beta_open,
        beta_lockdown=beta_lockdown,
        gamma=gamma,
    )
)

two_period_final_state = (
    two_period_states[:, -1]
)

print(
    "\nSchedule [0, 1]: "
    "open, then lockdown"
)

print(
    "State at day 21:",
    open_final_state,
)

print("State at day 42:")

print(
    "Susceptible:",
    two_period_final_state[0],
)

print(
    "Infected:",
    two_period_final_state[1],
)

print(
    "Removed:",
    two_period_final_state[2],
)

two_period_population_error = np.max(
    np.abs(
        np.sum(
            two_period_states,
            axis=0,
        )
        - population
    )
)

print(
    "Population error:",
    two_period_population_error,
)

assert two_period_population_error < 1e-6


# --------------------------------------------------
# Complete eight-period example schedule
#
# This is only an example schedule.
# We have not optimised or selected it yet.
# --------------------------------------------------

full_schedule = [
    0,
    0,
    1,
    1,
    0,
    1,
    1,
    1,
]

full_times, full_states = simulate_schedule(
    schedule=full_schedule,
    initial_state=initial_state,
    step_days=step_days,
    beta_open=beta_open,
    beta_lockdown=beta_lockdown,
    gamma=gamma,
)

full_final_state = (
    full_states[:, -1]
)

print(
    "\nComplete eight-period schedule:",
    full_schedule,
)

print("State at day 168:")

print(
    "Susceptible:",
    full_final_state[0],
)

print(
    "Infected:",
    full_final_state[1],
)

print(
    "Removed:",
    full_final_state[2],
)
peak_index = np.argmax(
    full_states[1]
)

peak_infected = (
    full_states[1, peak_index]
)

peak_time = (
    full_times[peak_index]
)

print(
    "Approximate peak infected:",
    peak_infected,
)

print(
    "Approximate peak day:",
    peak_time,
)

continuous_full_peak, continuous_full_peak_day = (
    find_continuous_peak(
        schedule=full_schedule,
        initial_state=initial_state,
        step_days=step_days,
        beta_open=beta_open,
        beta_lockdown=beta_lockdown,
        gamma=gamma,
    )
)

print(
    "Continuous-time peak infected:",
    continuous_full_peak,
)

print(
    "Continuous-time peak day:",
    continuous_full_peak_day,
)


infection_constraint_satisfied = (
    peak_infected
    <= infection_cap
)

removed_constraint_satisfied = (
    full_final_state[2]
    <= final_removed_cap
)

schedule_feasible = (
    infection_constraint_satisfied
    and removed_constraint_satisfied
)

print(
    "Infection constraint satisfied:",
    infection_constraint_satisfied,
)

print(
    "Final removed constraint satisfied:",
    removed_constraint_satisfied,
)

print(
    "Schedule feasible:",
    schedule_feasible,
)

full_population_error = np.max(
    np.abs(
        np.sum(
            full_states,
            axis=0,
        )
        - population
    )
)

print(
    "Maximum population error:",
    full_population_error,
)

assert full_population_error < 1e-6




# --------------------------------------------------
# Plot 1: open versus immediate lockdown
# --------------------------------------------------

plt.figure(
    figsize=(9, 5)
)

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

plt.xlabel(
    "Time in days"
)

plt.ylabel(
    "Number of infected people"
)

plt.title(
    "Open versus lockdown: first 21 days"
)

plt.grid(
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "open_vs_lockdown.png",
    dpi=200,
)


# --------------------------------------------------
# Plot 2: open, then lockdown
# --------------------------------------------------

plt.figure(
    figsize=(9, 5)
)

plt.plot(
    two_period_times,
    two_period_states[1],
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

plt.xlabel(
    "Time in days"
)

plt.ylabel(
    "Number of infected people"
)

plt.title(
    "Schedule [0, 1]: "
    "open, then lockdown"
)

plt.grid(
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "open_then_lockdown.png",
    dpi=200,
)

# --------------------------------------------------
# Plot 3: complete eight-period schedule
# --------------------------------------------------

plt.figure(
    figsize=(11, 5)
)

plt.plot(
    full_times,
    full_states[1],
    color="purple",
    linewidth=2,
    label="Infected",
)

plt.axhline(
    y=infection_cap,
    color="black",
    linestyle="--",
    label="Infection cap",
)

# Mark the approximate infection peak
plt.scatter(
    peak_time,
    peak_infected,
    color="red",
    s=60,
    zorder=3,
    label="Approximate peak",
)

# Shade every lockdown period
first_lockdown_index = (
    full_schedule.index(1)
)

for period_index, action in enumerate(
    full_schedule
):
    period_start = (
        period_index
        * step_days
    )

    period_end = (
        period_index + 1
    ) * step_days

    # Add a vertical line at every decision boundary
    if period_index > 0:
        plt.axvline(
            x=period_start,
            color="grey",
            linestyle=":",
            alpha=0.4,
        )

    # Shade periods where action 1 means lockdown
    if action == 1:
        if period_index == first_lockdown_index:
            lockdown_label = "Lockdown period"
        else:
            lockdown_label = None

        plt.axvspan(
            period_start,
            period_end,
            color="blue",
            alpha=0.1,
            label=lockdown_label,
        )

plt.xlabel(
    "Time in days"
)

plt.ylabel(
    "Number of infected people"
)

plt.title(
    "Complete eight-period example schedule"
)

plt.xlim(
    0,
    total_days,
)

plt.grid(
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "full_schedule.png",
    dpi=200,
)

# --------------------------------------------------
# Plot 4: selected feasible baseline schedule
# --------------------------------------------------

if len(feasible_results) > 0:
    best_schedule = (
        best_result["schedule"]
    )

    best_times, best_states = simulate_schedule(
        schedule=best_schedule,
        initial_state=initial_state,
        step_days=step_days,
        beta_open=beta_open,
        beta_lockdown=beta_lockdown,
        gamma=gamma,
    )

    plt.figure(
        figsize=(11, 5)
    )

    plt.plot(
        best_times,
        best_states[1],
        color="green",
        linewidth=2,
        label="Infected",
    )

    plt.axhline(
        y=infection_cap,
        color="black",
        linestyle="--",
        label="Infection cap",
    )

    plt.scatter(
        best_result["peak_day"],
        best_result["peak_infected"],
        clip_on=False,
        color="red",
        s=60,
        zorder=3,
        label="Continuous-time peak",
    )

    lockdown_label_added = False

    for period_index, action in enumerate(
        best_schedule
    ):
        period_start = (
            period_index
            * step_days
        )

        period_end = (
            period_index + 1
        ) * step_days

        if period_index > 0:
            plt.axvline(
                x=period_start,
                color="grey",
                linestyle=":",
                alpha=0.4,
            )

        if action == 1:
            if not lockdown_label_added:
                lockdown_label = (
                    "Lockdown period"
                )

                lockdown_label_added = True

            else:
                lockdown_label = None

            plt.axvspan(
                period_start,
                period_end,
                color="blue",
                alpha=0.1,
                label=lockdown_label,
            )

    plt.xlabel(
        "Time in days"
    )

    plt.ylabel(
        "Number of infected people"
    )

    plt.title(
        "Selected feasible baseline schedule"
    )

    plt.xlim(
        0,
        total_days,
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "best_baseline_schedule.png",
        dpi=200,
    )
# Display both figures
plt.show()