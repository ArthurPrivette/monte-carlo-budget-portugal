import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_FILE = "portugal_budget_history_with_party.csv"


def load_data(path=CSV_FILE):
    """Load the cleaned historical dataset."""
    df = pd.read_csv(path)

    required_cols = {"year", "revenue", "expenditure", "balance", "party"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"CSV is missing columns: {missing}")

    return df


def party_parameters(df, party_name):
    """
    Compute mean and std for revenue and expenditure
    for a given party based on its historical data.
    """
    subset = df[df["party"] == party_name]

    if subset.empty:
        raise ValueError(f"No data found for party '{party_name}'")

    rev_mean = subset["revenue"].mean()
    rev_std = subset["revenue"].std(ddof=1)

    exp_mean = subset["expenditure"].mean()
    exp_std = subset["expenditure"].std(ddof=1)

    return rev_mean, rev_std, exp_mean, exp_std


def monte_carlo_balances(rev_mean, rev_std, exp_mean, exp_std, n_sims=50000):
    """
    Monte Carlo: simulate future budget balances (revenue - expenditure)
    using normal distributions fitted to that party's history.
    """
    simulated_revenue = np.random.normal(rev_mean, rev_std, size=n_sims)
    simulated_expenditure = np.random.normal(exp_mean, exp_std, size=n_sims)
    balances = simulated_revenue - simulated_expenditure
    return balances


def summarize_results(balances, party_name):
    """Print simple summary statistics."""
    prob_deficit = np.mean(balances < 0)
    mean_balance = balances.mean()
    median_balance = np.median(balances)
    worst_5 = np.percentile(balances, 5)
    best_5 = np.percentile(balances, 95)

    print(f"\n=== Monte Carlo results for {party_name} government ===")
    print(f"Simulations: {len(balances):,}")
    print(f"Average balance: {mean_balance:.2f}")
    print(f"Median balance: {median_balance:.2f}")
    print(f"Probability of deficit: {prob_deficit * 100:.1f}%")
    print(f"5% worst: {worst_5:.2f}")
    print(f"5% best: {best_5:.2f}\n")


def plot_comparison_hist(ps_balances, psd_balances):
    """
    Plot overlapped histograms for PS and PSD on the same figure.
    """

    plt.hist(ps_balances, bins=40, alpha=0.6, edgecolor="black", label="PS")
    plt.hist(psd_balances, bins=40, alpha=0.6, edgecolor="black", label="PSD")

    # zero line (deficit vs surplus)
    plt.axvline(0, linestyle="--", color="red")

    plt.title("Monte Carlo simulation of budget balance — PS vs PSD")
    plt.xlabel("Budget balance (million euros)")
    plt.ylabel("Number of simulated years")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    df = load_data()

    parties = ["PS", "PSD"]
    balances_by_party = {}

    for party in parties:
        rev_mean, rev_std, exp_mean, exp_std = party_parameters(df, party)
        balances = monte_carlo_balances(
            rev_mean=rev_mean,
            rev_std=rev_std,
            exp_mean=exp_mean,
            exp_std=exp_std,
            n_sims=50000,
        )
        balances_by_party[party] = balances
        summarize_results(balances, party)

    # plot comparison PS vs PSD
    plot_comparison_hist(
        balances_by_party["PS"],
        balances_by_party["PSD"],
    )


if __name__ == "__main__":
    main()