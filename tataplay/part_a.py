"""part_a.py -- Part A: audit the raw tables, clean them (no imputation), store in SQLite, run the queries."""
import os, re, sqlite3
import numpy as np
import pandas as pd

RAW, CLEAN = os.path.join("data", "raw"), os.path.join("data", "clean")
os.makedirs(CLEAN, exist_ok=True)
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
CITIES = ["Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"]


def audit(name, df):
    """Print shape, dtypes and missing count/percent for every column of a raw table."""
    print(f"\n== {name}: shape {df.shape}")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())


def standardise_city(s):
    """Trim, ignore case, map historic names to the seven standard cities."""
    k = str(s).strip().lower()
    k = CITY_MAP.get(k, k)
    return k.title() if k.title() in CITIES else k.title()


def main():
    subs = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": str})
    audit("subscribers (raw)", subs)
    audit("recharges (raw)", rech)
    amt_bad = (~rech["amount_inr"].str.fullmatch(r"\d+(\.\d+)?")).sum()
    print("\n-- raw audit figures")
    print("subscribers rows", len(subs), "| exact duplicate rows", subs.duplicated().sum(),
          "| distinct ids", subs.subscriber_id.nunique())
    print("blank age", subs.age.isna().sum(), "| age outside 10-100", ((subs.age < 10) | (subs.age > 100)).sum(),
          "| blank payment_mode", subs.payment_mode.isna().sum())
    print("distinct raw city spellings", subs.city.nunique(), "| distinct raw auto_renew", subs.auto_renew.nunique(),
          "| blank next_cycle_recharge_inr", subs.next_cycle_recharge_inr.isna().sum())
    print("recharges rows", len(rech), "| exact duplicate rows", rech.duplicated().sum(),
          "| distinct recharge_id", rech.recharge_id.nunique(), "| non-numeric amount_inr", amt_bad,
          "| distinct raw status", rech.status.nunique(),
          "| orphan subscriber_id rows", (~rech.subscriber_id.isin(subs.subscriber_id)).sum())

    # ---- clean subscribers
    s = subs.drop_duplicates().copy()
    s["city"] = s["city"].map(standardise_city)
    s["auto_renew"] = s["auto_renew"].astype(str).str.strip().str.lower().map(
        {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
    s.loc[(s.age < 10) | (s.age > 100), "age"] = np.nan
    s = s.reset_index(drop=True)                      # keep the raw file order (drop_duplicates keeps first)
    print("\n-- clean subscribers:", len(s), "rows")
    print(s.city.value_counts().to_string())
    print(s.auto_renew.value_counts().to_string())
    print("missing age", s.age.isna().sum(), "| missing payment_mode", s.payment_mode.isna().sum(),
          "| churned", int(s.churned.sum()), f"({s.churned.mean() * 100:.2f}%)")

    # ---- clean recharges
    r = rech.drop_duplicates().copy()
    r = r[r.subscriber_id.isin(s.subscriber_id)].copy()
    r["status"] = r["status"].str.strip().str.lower()
    r["amount_inr"] = pd.to_numeric(r["amount_inr"].str.replace(r"(?i)^\s*inr\s*", "", regex=True), errors="coerce")
    r = r.reset_index(drop=True)
    print("\n-- clean recharges:", len(r), "rows | statuses", r.status.value_counts().to_dict(),
          "| missing amount", int(r.amount_inr.isna().sum()))

    s.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    r.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    pd.read_csv(os.path.join(RAW, "plans.csv")).to_csv(os.path.join(CLEAN, "plans.csv"), index=False)

    # ---- SQLite
    db = os.path.join("data", "tataplay.db")
    if os.path.exists(db):
        os.remove(db)
    con = sqlite3.connect(db)
    pd.read_csv(os.path.join(CLEAN, "plans.csv")).to_sql("plans", con, index=False)
    s.to_sql("subscribers", con, index=False)
    r.to_sql("recharges", con, index=False)
    con.execute("CREATE INDEX idx_rech_sub ON recharges(subscriber_id)")
    con.commit()

    os.makedirs("sql", exist_ok=True)
    with open(os.path.join("sql", "queries.sql")) as f:
        text = f.read()
    for i, q in enumerate([x.strip() for x in text.split(";") if re.search(r"select", x, re.I)], 1):
        df = pd.read_sql_query(q, con)
        print(f"\n-- query {i}\n{df.to_string(index=False)}")
    con.close()


if __name__ == "__main__":
    main()
