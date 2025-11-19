import numpy as np

# ---------- MODEL ASSUMPTIONS ----------
# Units: billions of euros
MEAN_REVENUE = 100.0      # expected government revenue
SD_REVENUE   = 5.0        # volatility of revenue

MEAN_EXPENSES = 98.0      # expected government spending
SD_EXPENSES   = 4.0       # volatility of expenses

N_YEARS = 10_000          # number of simulated years
# --------------------------------------


def simulate_one_year(
    mean_revenue: float,
    sd_revenue: float,
    mean_expenses: float,
    sd_expenses: float
) -> float:
    """
    Simulate one year of the Portuguese central government budget.
    Returns: balance = revenue - expenses
    (positive = surplus, negative = deficit).
    """
    revenue = np.random.normal(mean_revenue, sd_revenue)
    expenses = np.random.normal(mean_expenses, sd_expenses)
    balance = revenue - expenses
    return balance


def run_simulation(
    n_years: int,
    mean_revenue: float,
    sd_revenue: float,
    mean_expenses: float,
    sd_expenses: float
) -> None:
    balances = []

    for _ in range(n_years):
        balance = simulate_one_year(
            mean_revenue=mean_revenue,
            sd_revenue=sd_revenue,
            mean_expenses=mean_expenses,
            sd_expenses=sd_expenses
        )
        balances.append(balance)

    balances = np.array(balances)

    prob_deficit = np.mean(balances < 0)
    mean_balance = np.mean(balances)
    median_balance = np.median(balances)
    worst_5 = np.percentile(balances, 5)
    best_5 = np.percentile(balances, 95)

    print("=== Portuguese Budget Monte Carlo ===")
    print(f"Simulated years: {n_years}")
    print()
    print(f"Mean balance: {mean_balance:.2f} billion € (positive = surplus)")
    print(f"Median balance: {median_balance:.2f} billion €")
    print(f"Probability of deficit: {prob_deficit * 100:.1f}%")
    print(f"5th percentile (bad year): {worst_5:.2f} billion €")
    print(f"95th percentile (great year): {best_5:.2f} billion €")


if __name__ == "__main__":
    run_simulation(
        n_years=N_YEARS,
        mean_revenue=MEAN_REVENUE,
        sd_revenue=SD_REVENUE,
        mean_expenses=MEAN_EXPENSES,
        sd_expenses=SD_EXPENSES
    )