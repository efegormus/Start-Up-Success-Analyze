"""Run the whole analysis: python src/run.py"""
import json

import figures
import hypotheses
import models
from data import load


def main():
    df = load()
    report = {
        "startups": len(df),
        "exited": int(df["exited"].sum()),
        "closed": int((df["status"] == "closed").sum()),
        "missing": {c: df[c].isna().mean() for c in ["amount", "investors", "age", "country_code"]},
        "hypotheses": hypotheses.run(df),
        "prediction": models.run(df),
    }
    figures.OUT.mkdir(exist_ok=True)
    figures.draw(df, report["prediction"])
    text = json.dumps(report, indent=2, default=float)
    (figures.OUT / "results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
