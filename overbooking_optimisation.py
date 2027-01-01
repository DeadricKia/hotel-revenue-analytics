import pandas as pd
import numpy as np
from scipy.stats import binom


# 1. Load predictions and define assumptions

predictions = pd.read_csv("data/test_predictions.csv")
cancellation_prob = predictions["predicted_probability"].mean()

capacity = 100
max_demand = 180
bookings = 140
simulations = 10000

room_contribution = 150
relocation_cost = 350

risk_tolerance = 10

booking_limits = range(capacity, max_demand + 1)


# 2. Reusable function for exact policy evaluation

def evaluate_policy(booking_limit, probability):

    possible_arrivals = np.arange(booking_limit + 1)

    probabilities = binom.pmf(
        possible_arrivals,
        booking_limit,
        1 - probability
    )

    occupied = np.minimum(possible_arrivals, capacity)
    excess = np.maximum(possible_arrivals - capacity, 0)

    contribution = (
        occupied * room_contribution
        - excess * relocation_cost
    )

    return {
        "expected_contribution": np.sum(
            probabilities * contribution
        ),
        "overbooking_risk_pct": probabilities[
            possible_arrivals > capacity
        ].sum() * 100
    }


# 3. Monte Carlo simulation

rng = np.random.default_rng(42)

arrivals = rng.binomial(
    n=bookings,
    p=1 - cancellation_prob,
    size=simulations
)

occupied_rooms = np.minimum(arrivals, capacity)
excess_arrivals = np.maximum(arrivals - capacity, 0)

contribution = (
    occupied_rooms * room_contribution
    - excess_arrivals * relocation_cost
)

print("\n--- Monte Carlo Simulation ---")
print(f"Cancellation probability: {cancellation_prob:.2%}")
print(f"Expected arrivals: {arrivals.mean():.2f}")
print(f"Overbooking risk: {(arrivals > capacity).mean():.2%}")
print(f"Expected occupancy rate: {occupied_rooms.mean() / capacity:.2%}")
print(f"Expected relocated reservations: {excess_arrivals.mean():.2f}")
print(f"Expected net contribution: €{contribution.mean():,.2f}")


# 4. Unconstrained optimisation

results = []

for booking_limit in booking_limits:

    metrics = evaluate_policy(
        booking_limit, cancellation_prob
    )

    results.append({
        "booking_limit": booking_limit,
        **metrics
    })

optimisation_results = pd.DataFrame(results)

top_five = optimisation_results.sort_values(
    "expected_contribution",
    ascending=False
).head(5)

print("\n--- Five Best Booking Limits ---")
print(top_five.round(2).to_string(index=False))


# 5. Risk-constrained optimisation

risk_limits = [5, 10, 15, 20, 25]
risk_results = []

unconstrained_best = optimisation_results[
    "expected_contribution"
].max()

for risk_limit in risk_limits:

    feasible = optimisation_results[
        optimisation_results["overbooking_risk_pct"] <= risk_limit
    ]

    best = feasible.loc[
        feasible["expected_contribution"].idxmax()
    ]

    risk_results.append({
        "risk_limit_pct": risk_limit,
        "optimal_bookings": int(best["booking_limit"]),
        "actual_risk_pct": best["overbooking_risk_pct"],
        "expected_contribution": best["expected_contribution"],
        "contribution_sacrifice": (
            unconstrained_best - best["expected_contribution"]
        )
    })

risk_analysis = pd.DataFrame(risk_results)

print("\n--- Risk-Constrained Optimisation ---")
print(risk_analysis.round(2).to_string(index=False))


# 6. Sensitivity analysis

selected_bookings = int(
    risk_analysis.loc[
        risk_analysis["risk_limit_pct"] == risk_tolerance,
        "optimal_bookings"
    ].iloc[0]
)

scenarios = {
    "Lower cancellations": max(0, cancellation_prob - 0.05),
    "Base case": cancellation_prob,
    "Higher cancellations": min(1, cancellation_prob + 0.05)
}

stress_results = []

for name, probability in scenarios.items():

    metrics = evaluate_policy(
        selected_bookings, probability
    )

    stress_results.append({
        "scenario": name,
        "cancellation_rate_pct": probability * 100,
        **metrics
    })

stress_analysis = pd.DataFrame(stress_results)

print("\n--- Sensitivity Analysis ---")
print(stress_analysis.round(2).to_string(index=False))


# 7. Robust optimisation

robust_results = []

for booking_limit in booking_limits:

    scenario_metrics = {}

    for name, probability in scenarios.items():

        scenario_metrics[name] = evaluate_policy(
            booking_limit, probability
        )

    robust_results.append({
        "booking_limit": booking_limit,

        "worst_case_risk_pct": max(
            x["overbooking_risk_pct"]
            for x in scenario_metrics.values()
        ),

        "base_contribution": scenario_metrics[
            "Base case"
        ]["expected_contribution"],

        "worst_case_contribution": min(
            x["expected_contribution"]
            for x in scenario_metrics.values()
        )
    })

robust_analysis = pd.DataFrame(robust_results)

feasible = robust_analysis[
    robust_analysis["worst_case_risk_pct"] <= risk_tolerance
]

robust_best = feasible.loc[
    feasible["base_contribution"].idxmax()
]

print("\n--- Robust Optimal Policy ---")
print(robust_best.round(2))

# 8. Individual cancellation probabilities

city_probabilities = predictions.loc[
    predictions["hotel"] == "City Hotel",
    "predicted_probability"
].to_numpy()

scenario_rng = np.random.default_rng(123)

booking_pool = scenario_rng.choice(
    city_probabilities,
    size=max_demand,
    replace=True
)


def arrival_distribution(cancellation_probabilities):

    distribution = np.array([1.0])

    for probability in cancellation_probabilities:

        distribution = np.convolve(
            distribution,
            [probability, 1 - probability]
        )

    return distribution


robust_booking_limit = int(robust_best["booking_limit"])

individual_probabilities = booking_pool[:robust_booking_limit]

distribution = arrival_distribution(
    individual_probabilities
)

possible_arrivals = np.arange(len(distribution))

expected_arrivals = np.sum(
    possible_arrivals * distribution
)

overbooking_risk = distribution[
    possible_arrivals > capacity
].sum()

print("\n--- Individual Probability Model ---")
print(f"Accepted bookings: {robust_booking_limit}")
print(f"Average cancellation probability: {individual_probabilities.mean():.2%}")
print(f"Expected arrivals: {expected_arrivals:.2f}")
print(f"Overbooking risk: {overbooking_risk:.2%}")

# 9. Individual probability optimisation

def evaluate_individual_policy(cancellation_probabilities):

    distribution = arrival_distribution(
        cancellation_probabilities
    )

    arrivals = np.arange(len(distribution))

    occupied = np.minimum(arrivals, capacity)
    excess = np.maximum(arrivals - capacity, 0)

    contribution = (
        occupied * room_contribution
        - excess * relocation_cost
    )

    return {
        "expected_contribution": np.sum(
            distribution * contribution
        ),
        "overbooking_risk_pct": distribution[
            arrivals > capacity
        ].sum() * 100
    }


individual_results = []

for booking_limit in booking_limits:

    accepted = booking_pool[:booking_limit]

    scenario_probabilities = {
        "Lower cancellations": np.clip(accepted - 0.05, 0, 1),
        "Base case": accepted,
        "Higher cancellations": np.clip(accepted + 0.05, 0, 1)
    }

    metrics = {}

    for name, probabilities in scenario_probabilities.items():

        metrics[name] = evaluate_individual_policy(
            probabilities
        )

    individual_results.append({
        "booking_limit": booking_limit,
        "base_risk_pct": metrics["Base case"]["overbooking_risk_pct"],
        "worst_case_risk_pct": max(
            x["overbooking_risk_pct"] for x in metrics.values()
        ),
        "base_contribution": metrics["Base case"]["expected_contribution"],
        "worst_case_contribution": min(
            x["expected_contribution"] for x in metrics.values()
        )
    })

individual_analysis = pd.DataFrame(individual_results)

feasible = individual_analysis[
    individual_analysis["worst_case_risk_pct"] <= risk_tolerance
]

individual_robust_best = feasible.loc[
    feasible["base_contribution"].idxmax()
]

print("\n--- Individual Robust Optimal Policy ---")
print(individual_robust_best.round(2))

# 10. Export results for Power BI

from pathlib import Path

output_dir = Path("outputs")

output_dir.mkdir(exist_ok=True)

export_tables = {
    "booking_limits": optimisation_results,
    "risk_analysis": risk_analysis,
    "sensitivity_analysis": stress_analysis,
    "robust_analysis": robust_analysis,
    "individual_analysis": individual_analysis
}

for name, table in export_tables.items():

    table.to_csv(
        output_dir / f"{name}.csv",
        index=False
    )

    print(f"Exported: {name}.csv")