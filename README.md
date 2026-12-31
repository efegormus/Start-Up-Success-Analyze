# Startup Success Analysis

[![Test](https://github.com/efegormus/Start-Up-Success-Analyze/actions/workflows/test.yml/badge.svg)](https://github.com/efegormus/Start-Up-Success-Analyze/actions/workflows/test.yml)

**On the day a startup raises its first round, how much can we already tell about whether it will be acquired or go public?**

I followed 18,473 real startups that raised their first round between 2005 and 2010 and checked what had become of them by December 2015. 3,560 of them (19%) had been acquired or gone public.

## What I found

![Exit rate by size of the first round](results/exit_by_amount.png)

- **Money and company matter most.** Startups that exited had raised about 2.1 times as much in their first round as others funded in the same year. Rounds with two or more investors led to an exit 30% of the time, against 17% for rounds with one.
- **The first round helps, but does not decide.** The best models rank a startup that exits above one that does not about 69% of the time. A coin toss gets 50%.
- **It is still useful for narrowing a list.** Among the 10% that the model rated highest, 33% exited, against 14% overall.

![Model scores](results/model_scores.png)

## Hypotheses

Each was tested once. Older startups had more time to exit, so every comparison is between startups funded in the same year. All five stay below p = 0.01 after Holm's correction for testing five at once.

| Hypothesis | Result | Size of the effect |
|---|---|---|
| Startups that exit raised a larger first round | Yes | 2.1 times larger (95% interval 2.0 to 2.3) |
| Two or more investors in the first round beat one | Yes | Odds ratio 1.85 (1.70 to 2.02) |
| Startups in the United States exit more often | Yes | Odds ratio 2.18 (2.00 to 2.37) |
| Software startups exit more often than others | Yes, slightly | Odds ratio 1.28 (1.18 to 1.39) |
| Startups funded within a year of founding exit more often | **No, slightly less often** | Odds ratio 0.86 (0.78 to 0.95) |

The first row uses Welch's t-test on log amounts. The others use the Mantel-Haenszel test.

## Prediction

The models learn from startups first funded in 2005 to 2008 and are scored on 2009 and 2010, as a real forecast would be. Their settings are chosen by five-fold cross-validation on the older group only.

| Model | AUC on 2009 and 2010 | 95% interval | Exit rate in the top 10% |
|---|---|---|---|
| Logistic regression | 0.676 | 0.659 to 0.692 | 31% |
| Random forest | 0.686 | 0.669 to 0.702 | 33% |
| Gradient boosting | 0.689 | 0.672 to 0.705 | 33% |

The three are close, so the simple model loses little.

**Keeping the future out.** The data also holds each startup's total funding and number of rounds, but those are only known years later. Adding them lifts the AUC to 0.706, which would make the model look better than it could be in practice. They are left out.

![What the model relies on](results/importance.png)

## Limits

- **This shows links, not causes.** Investors may give more money to startups that were already stronger.
- **An exit is not the same as success.** Some acquisitions are rescues, and many good companies stay private. Startups still operating count as not exited.
- **Crunchbase is not complete.** Known startups have fuller records. The first round has no investor listed for 34% of startups, and no founding date is usable for 32%. Part of the investor effect may come from better record keeping.
- **The period is special.** It includes the 2008 crisis and ends in 2015.

## Run it

```
pip install -r requirements.txt
python src/run.py   # downloads about 75 MB once, then takes about a minute
pytest              # checks on small made-up tables, no download
```

| File | What it does |
|---|---|
| `src/data.py` | Downloads the data, checks it, and builds one row per startup |
| `src/hypotheses.py` | The five tests |
| `src/models.py` | Training, scoring and the check for future information |
| `src/figures.py` | The figures |
| `results/results.json` | Every number in this README |

## Data

The [Crunchbase export of 4 December 2015](https://github.com/notpeter/crunchbase-data), under Crunchbase's terms. The raw files are not copied into this repository, only results.

The first version of this project used a 133-row table that could not be traced to a source. This version replaces it, along with its code and results. The older version is still in the Git history.
