"""Five hypotheses about first funding rounds, each tested once."""
import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep


def compare_groups(df, group):
    """Exit rate where `group` is true and false.

    Older startups had more time to exit, so the odds ratio compares startups
    funded in the same year (Mantel-Haenszel).
    """
    yes, no = df.loc[group, "exited"], df.loc[~group, "exited"]
    low, high = confint_proportions_2indep(yes.sum(), len(yes), no.sum(), len(no))
    tables = []
    for _, part in df.assign(group=group).groupby("year"):
        a, b = part.loc[part["group"], "exited"], part.loc[~part["group"], "exited"]
        tables.append([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    same_year = StratifiedTable(np.array(tables, dtype=float).transpose(1, 2, 0))
    return {
        "n": [len(yes), len(no)],
        "exit_rate": [yes.mean(), no.mean()],
        "difference_ci": [low, high],
        "odds_ratio": same_year.oddsratio_pooled,
        "odds_ratio_ci": list(same_year.oddsratio_pooled_confint()),
        "p": same_year.test_null_odds().pvalue,
    }


def compare_amounts(df):
    """Welch's t-test on log amounts, because a few rounds are thousands of times larger than the rest.

    Each amount is first compared with the average of its own year.
    """
    d = df.dropna(subset=["log_amount"])
    adjusted = d["log_amount"] - d.groupby("year")["log_amount"].transform("mean")
    a, b = adjusted[d["exited"] == 1], adjusted[d["exited"] == 0]
    test = stats.ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval()
    pooled = np.sqrt((a.var() + b.var()) / 2)
    return {
        "n": [len(a), len(b)],
        "median_usd": [d.loc[d["exited"] == 1, "amount"].median(), d.loc[d["exited"] == 0, "amount"].median()],
        "times_larger": 10 ** (a.mean() - b.mean()),
        "times_larger_ci": [10**ci.low, 10**ci.high],
        "cohens_d": (a.mean() - b.mean()) / pooled,
        "t": test.statistic,
        "p": test.pvalue,
    }


def run(df):
    known_investors, known_age = df.dropna(subset=["investors"]), df.dropna(subset=["age"])
    results = {
        "H1 Startups that exit raised a larger first round": compare_amounts(df),
        "H2 Two or more investors in the first round, against one": compare_groups(known_investors, known_investors["investors"] >= 2),
        "H3 Based in the United States, against elsewhere": compare_groups(df, df["usa"] == 1),
        "H4 Funded within a year of founding, against later": compare_groups(known_age, known_age["age"] <= 1),
        "H5 Software, against other sectors": compare_groups(df, df["sector_software"] == 1),
    }
    adjusted = multipletests([r["p"] for r in results.values()], method="holm")[1]
    for r, p in zip(results.values(), adjusted):
        r["p_holm"] = p
    return results
