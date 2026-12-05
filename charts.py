"""charts.py - three chart functions. Each returns a matplotlib Figure; nothing is saved."""
import matplotlib

matplotlib.use("Agg")                    # draw in memory, never open a window
import matplotlib.pyplot as plt

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    """Closed tickets are the ones with a resolution time."""
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution time of the four metro cities, as bars."""
    closed = _closed(tickets)
    metro = closed[closed["city"].isin(METRO)]
    means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO)
    overall = closed["resolution_hours"].mean()
    slowest = means.idxmax()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values)
    ax.set_ylim(0, means.max() * 1.15)               # the y-axis starts at 0
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours on average against %.1f hours overall"
                 % (slowest, means.max(), overall), fontsize=10)
    for position, value in enumerate(means.values):
        ax.text(position, value, "%.1f" % value, ha="center", va="bottom")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """The distribution of resolution_hours."""
    hours = _closed(tickets)["resolution_hours"]
    median = hours.median()
    p95 = hours.quantile(0.95)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(hours, bins=30)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Half of the tickets close within %.1f hours, but 1 in 20 takes over %.0f hours"
                 % (median, p95), fontsize=10)
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """The correlation matrix of the feature table."""
    corr = features.select_dtypes("number").corr()
    # strongest link with churn; retention_offer_declined is left out because it is only
    # known after a subscriber has already left
    link = corr["churned"].drop(["churned", "retention_offer_declined"]).dropna()
    best = link.abs().idxmax()

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for row in range(len(corr)):
        for col in range(len(corr)):
            ax.text(col, row, "%.2f" % corr.values[row, col], ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Correlation")
    ax.set_title("%s has the strongest link to churn among usable features (r = %.2f)"
                 % (best, link[best]), fontsize=10)
    fig.tight_layout()
    return fig