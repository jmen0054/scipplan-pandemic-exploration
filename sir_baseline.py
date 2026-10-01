from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt
# Population and initial epidemic state
population = 5000.0
initial_infected = 50.0
initial_removed = 0.0

initial_susceptible = (
    population
    - initial_infected
    - initial_removed
)

# Disease parameters
beta_open = 0.25
beta_lockdown = 0.15
gamma = 0.20

# Planning constraints
infection_cap = 250.0
removed_fraction_cap = 0.20
final_removed_cap = removed_fraction_cap * population

# Planning horizon
step_days = 21.0
horizon_steps = 8
total_days = step_days * horizon_steps

print("Initial susceptible:", initial_susceptible)
print("Initial infected:", initial_infected)
print("Initial removed:", initial_removed)
print("Final removed cap:", final_removed_cap)
print("Total planning days:", total_days)

assert (
    initial_susceptible
    + initial_infected
    + initial_removed
    == population
)
def sir_derivatives(time, state, beta, gamma):
    susceptible, infected, removed = state

    active_population = susceptible + infected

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


initial_state = [
    initial_susceptible,
    initial_infected,
    initial_removed,
]

time_points = np.linspace(
    0.0,
    step_days,
    200,
)
open_solution = solve_ivp(
    fun=sir_derivatives,
    t_span=(0.0, step_days),
    y0=initial_state,
    args=(beta_open, gamma),
    rtol=1e-9,
    atol=1e-11,
    t_eval=time_points
)

final_susceptible = open_solution.y[0, -1]
final_infected = open_solution.y[1, -1]
final_removed = open_solution.y[2, -1]

print("\nAfter 21 open days:")
print("Susceptible:", final_susceptible)
print("Infected:", final_infected)
print("Removed:", final_removed)
print("Solver succeeded:", open_solution.success)
final_total = (
    final_susceptible
    + final_infected
    + final_removed
)

population_error = abs(
    final_total - population
)

print("Final total population:", final_total)
print("Population error:", population_error)

assert population_error < 1e-6
lockdown_solution = solve_ivp(
    fun=sir_derivatives,
    t_span=(0.0, step_days),
    y0=initial_state,
    args=(beta_lockdown, gamma),
    rtol=1e-9,
    atol=1e-11,
    t_eval=time_points
)

(
    lockdown_final_susceptible,
    lockdown_final_infected,
    lockdown_final_removed,
) = lockdown_solution.y[:, -1]

print("\nAfter 21 lockdown days:")
print("Susceptible:", lockdown_final_susceptible)
print("Infected:", lockdown_final_infected)
print("Removed:", lockdown_final_removed)
print("Solver succeeded:", lockdown_solution.success)

lockdown_final_total = (
    lockdown_final_susceptible
    + lockdown_final_infected
    + lockdown_final_removed
)

lockdown_population_error = abs(
    lockdown_final_total - population
)

print(
    "Population error:",
    lockdown_population_error,
)

assert lockdown_population_error < 1e-6
plt.figure(figsize=(9, 5))

plt.plot(
    open_solution.t,
    open_solution.y[1],
    label="Open",
    color="red",
    linewidth=2,
)

plt.plot(
    lockdown_solution.t,
    lockdown_solution.y[1],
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
plt.title("Open versus lockdown: first 21 days")

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "open_vs_lockdown.png",
    dpi=200,
)

plt.show()