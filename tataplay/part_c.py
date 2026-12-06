"""part_c.py -- Part C: K-means segments, collinearity, Ridge/Lasso spend model, revenue at risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")
CH = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
K_FINAL = 4

# ------------------------------------------------------------------ 1. K-means
sc = StandardScaler().fit(subs[CH])
Z = sc.transform(subs[CH])
print("K | inertia | silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(f"{k} | {km.inertia_:.1f} | {silhouette_score(Z, km.labels_):.3f}")

# ------------------------------------------------------------------ 2. profile, name, assign
km = KMeans(n_clusters=K_FINAL, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = km.labels_
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
                                      hours=("hours_watched_per_week", "mean"),
                                      recharge=("monthly_recharge_inr", "mean"), churn=("churned", "mean"))
premium, atrisk = prof.recharge.idxmax(), prof.churn.idxmax()
names = {}
for sid in prof.index:
    if sid == premium:
        names[sid] = "Premium"
    elif sid == atrisk:
        names[sid] = "At-Risk"
rest = [s for s in prof.index if s not in names]
rest = sorted(rest, key=lambda s: prof.loc[s, "tenure"], reverse=True)
if len(rest) == 2:
    names[rest[0]], names[rest[1]] = "Loyal Households", "Value Seekers"
else:
    for s in rest:
        names[s] = f"Segment {s}"
ACTION = {"Premium": "Protect: priority support, early access to HD / sports add-ons.",
          "At-Risk": "Intervene: auto-renew setup, retention offer on first sign of failed recharges or support calls.",
          "Loyal Households": "Nurture: loyalty rewards, upsell a pack matched to family viewing.",
          "Value Seekers": "Grow: low-price add-on bundles and an upgrade path to Standard HD."}
prof["segment_name"] = prof.index.map(names)
prof["action"] = prof.segment_name.map(ACTION)
print(prof.round(2).to_string())
subs["segment_name"] = subs.segment_id.map(names)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

new = pd.DataFrame([[4, 15, 520]], columns=CH)
zn = sc.transform(new)[0]
dist = np.linalg.norm(km.cluster_centers_ - zn, axis=1)
print("new subscriber scaled:", zn.round(4), "| distances per centroid:", dist.round(3),
      "| nearest by hand:", int(dist.argmin()), "->", names[int(dist.argmin())],
      "| kmeans.predict:", int(km.predict(zn.reshape(1, -1))[0]))

# ------------------------------------------------------------------ 3. collinearity + spend model
cols4 = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[cols4].corr()
print(corr.round(3).to_string())
for i in range(4):
    for j in range(i + 1, 4):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"pair > 0.9: {cols4[i]} - {cols4[j]} = {corr.iloc[i, j]:.3f}")

F7 = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
      "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs.churned == 0]
Xs, ys = stay[F7], stay["next_cycle_recharge_inr"]
Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, random_state=42)
print("spend model rows train/test:", len(Xtr), len(Xte))
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
fitted = {}
lin = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]).fit(Xtr, ytr)
fitted["Linear"] = (lin, None, cross_val_score(Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
                                               Xtr, ytr, cv=5, scoring="r2").mean())
for nm, cls, kw in [("Ridge", Ridge, {}), ("Lasso", Lasso, {"max_iter": 10000})]:
    g = GridSearchCV(Pipeline([("sc", StandardScaler()), ("m", cls(**kw))]), {"m__alpha": ALPHAS},
                     cv=5, scoring="r2").fit(Xtr, ytr)
    fitted[nm] = (g.best_estimator_, g.best_params_["m__alpha"], g.best_score_)
for nm, (m, a, cvr2) in fitted.items():
    p = m.predict(Xte)
    print(f"{nm}: alpha {a} | CV R2 {cvr2:.4f} | test R2 {r2_score(yte, p):.4f} MAE {mean_absolute_error(yte, p):.2f} "
          f"RMSE {np.sqrt(mean_squared_error(yte, p)):.2f}")
lc = pd.Series(fitted["Lasso"][0].named_steps["m"].coef_, index=F7)
print("Lasso coefficients:\n" + lc.round(3).to_string())
print("Lasso exactly zero:", list(lc[lc == 0].index))

# stability experiment
for nm, mk in [("LinearRegression", lambda: LinearRegression()), ("Ridge(alpha=30)", lambda: Ridge(alpha=30))]:
    cs = []
    for k in range(5):
        xs = Xtr.sample(frac=0.8, random_state=k)
        m = Pipeline([("sc", StandardScaler()), ("m", mk())]).fit(xs, ytr.loc[xs.index])
        cs.append(m.named_steps["m"].coef_[F7.index("hours_watched_per_week")])
    print(f"{nm}: coef of hours_watched_per_week across 5 subsamples {np.round(cs, 2)} | "
          f"std ddof=0 {np.std(cs):.3f} | ddof=1 {np.std(cs, ddof=1):.3f}")

# ------------------------------------------------------------------ 4. revenue at risk
ts = pd.read_csv("outputs/test_scores.csv")
t = ts.merge(subs, on="subscriber_id", suffixes=("", "_s"))
ridge = fitted["Ridge"][0]
t["predicted_next_recharge_inr"] = ridge.predict(t[F7])
t["revenue_at_risk_inr"] = t.churn_probability * t.predicted_next_recharge_inr
top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
           "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print(top.round(3).to_string(index=False))
print(f"top-15 revenue at risk sum INR {top.revenue_at_risk_inr.sum():,.2f} | churned among 15: {int(top.churned.sum())}")
