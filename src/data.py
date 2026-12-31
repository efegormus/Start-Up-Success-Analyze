"""Download the Crunchbase export and build one row per startup.

Everything in the table was known on the day of the startup's first funding round.
The outcome is what had happened to it by December 2015.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent.parent / "raw"
SOURCE = "https://raw.githubusercontent.com/notpeter/crunchbase-data/master/"
SHA256 = {
    "companies.csv": "3d3a8f386f1cd64e65b6f7a4cb57b464d5ed448202c0df45d9f80645d70e2354",
    "rounds.csv": "89f575ed0d850e2890e903cde0bca8bdf66b028cac6fa298d534a252d6517315",
    "investments.csv": "9980cc2c62e22021b2c32b04ee71e5b76db8f27f47f0f7bd7f519f07789b3ca7",
    "acquisitions.csv": "5bef083fa9b47089ee084a5a1a24f7cda0d7bf6b873bfa7cd31db5d8f4f50330",
}
FIRST_YEAR, LAST_YEAR = 2005, 2010  # leaves at least five years for an outcome to appear

# Broad sectors. A startup can be in several.
SECTORS = {
    "software": ["Software", "SaaS", "Enterprise Software", "Cloud Computing", "Analytics", "Security"],
    "consumer_web": ["Curated Web", "Social Media", "Social Network Media", "E-Commerce", "Internet", "Search", "Travel"],
    "mobile": ["Mobile", "Apps", "iPhone", "Android", "iOS"],
    "games_media": ["Games", "Video", "Music", "Media", "News"],
    "ads_marketing": ["Advertising", "Sales and Marketing"],
    "biotech_health": ["Biotechnology", "Health Care", "Health and Wellness", "Medical", "Medical Devices", "Pharmaceuticals"],
    "hardware": ["Hardware + Software", "Hardware", "Semiconductors", "Manufacturing"],
    "clean_tech": ["Clean Technology", "Clean Energy", "Solar"],
    "finance": ["Finance", "FinTech", "Payments"],
}
ROUND_TYPES = ["venture", "seed", "angel", "debt_financing", "private_equity"]  # the rest become "other"
AFTER_IPO = ["post_ipo_equity", "post_ipo_debt", "secondary_market"]


def download():
    """Fetch the four files once and check that they are the ones this analysis was written for."""
    RAW.mkdir(exist_ok=True)
    for name, expected in SHA256.items():
        path = RAW / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(SOURCE + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} is not the expected file. Delete it and run again.")


def read(name):
    return pd.read_csv(RAW / name, encoding_errors="replace", low_memory=False)


def build(companies, rounds, investments, acquisitions):
    """One row per startup whose first round was in the study years."""
    rounds = rounds.assign(funded_at=pd.to_datetime(rounds["funded_at"], errors="coerce"))
    rounds = rounds.sort_values(["company_permalink", "funded_at", "funding_round_permalink"])
    first = rounds.drop_duplicates("company_permalink").set_index("company_permalink")
    investors = investments.groupby("funding_round_permalink")["investor_permalink"].nunique()

    df = companies.set_index("permalink")[
        ["status", "country_code", "state_code", "category_list", "founded_at", "funding_total_usd", "funding_rounds"]
    ].join(first[["funding_round_permalink", "funding_round_type", "funded_at", "raised_amount_usd"]], how="inner")

    sold = pd.to_datetime(acquisitions["acquired_at"], errors="coerce")
    sold = sold.groupby(acquisitions["company_permalink"]).min()
    sold = pd.to_datetime(pd.Series(df.index, index=df.index).map(sold))
    already_out = (sold < df["funded_at"]) | df["funding_round_type"].isin(AFTER_IPO)
    df = df[df["funded_at"].dt.year.between(FIRST_YEAR, LAST_YEAR) & ~already_out].copy()

    df["year"] = df["funded_at"].dt.year
    df["exited"] = df["status"].isin(["acquired", "ipo"]).astype(int)

    amount = pd.to_numeric(df["raised_amount_usd"], errors="coerce")
    df["amount"] = amount.where(amount > 0)
    df["log_amount"] = np.log10(df["amount"])
    df["investors"] = df["funding_round_permalink"].map(investors)  # missing means none were recorded
    age = (df["funded_at"] - pd.to_datetime(df["founded_at"], errors="coerce")).dt.days / 365.25
    df["age"] = age.where(age.between(0, 30))  # some founding dates are typing errors
    df["usa"] = (df["country_code"] == "USA").astype(int)
    df["california"] = (df["usa"].eq(1) & df["state_code"].eq("CA")).astype(int)
    for kind in ROUND_TYPES:
        df["round_" + kind] = (df["funding_round_type"] == kind).astype(int)
    tags = df["category_list"].fillna("").str.split("|").map(set)
    for sector, words in SECTORS.items():
        df["sector_" + sector] = tags.map(lambda t, w=set(words): int(bool(t & w)))
    return df


FEATURES = (
    ["log_amount", "investors", "age", "usa", "california"]
    + ["round_" + k for k in ROUND_TYPES]
    + ["sector_" + s for s in SECTORS]
)


def load():
    download()
    return build(*(read(name) for name in SHA256))
