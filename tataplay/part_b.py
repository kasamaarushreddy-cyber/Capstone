"""part_b.py -- Part B: churn prediction without leakage; tuning; cost-based threshold; persistence."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, LEAKAGE, NUMERIC, build_features, make_preprocessor, to_model_frame

os.makedirs("outputs", exist_ok=True)
COST_FN, COST_FP = 1200, 300


def pipe(clf):
    """Preprocessor + classifier pipeline."""
    return Pipeline([("prep", make_preprocessor()), ("clf", clf)])


def metrics(y, p):
    """Accuracy, precision, recall, F1 of the churn class."""
    return dict(acc=accuracy_score(y, p), prec=precision_score(y, p, zero_division=0),
                rec=recall_score(y, p), f1=f1_score(y, p))


def cost(y, p):
    """INR cost: 1200 per missed churner + 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return COST_FN * fn + COST_FP * fp


def best_threshold(y, proba):
    """Cheapest threshold on 0.10..0.90 step 0.05 (earliest on ties)."""
    ths = np.round(np.arange(0.10, 0.9001, 0.05), 2)
    costs = [cost(y, (proba >= t).astype(int)) for t in ths]
    i = int(np.argmin(costs))
    return ths[i], costs[i], dict(zip(ths, costs))


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    df = build_features(subs, rech)
    print(f"class balance: {int(df.churned.sum())} of {len(df)} = {df.churned.mean() * 100:.2f}%")
    print("recency_days missing:", int(df.recency_days.isna().sum()), "| n features:", len(FEATURES))

    X, y = df, df["churned"]
    tv_idx, te_idx = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)
    tr_idx, va_idx = train_test_split(tv_idx, test_size=0.25, stratify=y[tv_idx], random_state=42)
    print("split sizes train/val/test:", len(tr_idx), len(va_idx), len(te_idx),
          "| churners:", int(y[tr_idx].sum()), int(y[va_idx].sum()), int(y[te_idx].sum()))
    Xtr, Xva, Xte = (to_model_frame(df.loc[i]) for i in (tr_idx, va_idx, te_idx))
    ytr, yva, yte = y[tr_idx], y[va_idx], y[te_idx]

    # ---- leakage experiment (validation only)
    def leak_frame(i):
        d = to_model_frame(df.loc[i]).copy()
        d["closure_request_logged"] = df.loc[i, "closure_request_logged"]
        d["next_cycle_recharge_inr"] = df.loc[i, "next_cycle_recharge_inr"]
        return d
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    leak_prep = ColumnTransformer([("num", num, NUMERIC + ["next_cycle_recharge_inr"]),
                                   ("cat", cat, CATEGORICAL + ["closure_request_logged"])])
    leak = Pipeline([("prep", leak_prep), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    leak.fit(leak_frame(tr_idx), ytr)
    pl = leak.predict(leak_frame(va_idx))
    clean = pipe(RandomForestClassifier(n_estimators=100, random_state=42)).fit(Xtr, ytr)
    pc = clean.predict(Xva)
    print(f"leakage: WITH acc {accuracy_score(yva, pl):.3f} F1 {f1_score(yva, pl):.3f} | "
          f"WITHOUT acc {accuracy_score(yva, pc):.3f} F1 {f1_score(yva, pc):.3f}")

    # ---- preprocessing stats
    prep = make_preprocessor().fit(Xtr)
    n_out = prep.transform(Xtr).shape[1]
    med_age = prep.named_transformers_["num"].named_steps["imp"].statistics_[NUMERIC.index("age")]
    sc_mean = prep.named_transformers_["num"].named_steps["sc"].mean_[NUMERIC.index("tenure_months")]
    print(f"output columns {n_out} | learned median age {med_age:.1f} | scaler mean tenure {sc_mean:.2f} "
          f"vs full-data mean {df.tenure_months.mean():.2f}")
    print("NaN after transform:", int(np.isnan(prep.transform(Xva)).sum()))

    # ---- baselines and overfitting
    for name, m in [("majority", DummyClassifier(strategy="most_frequent")),
                    ("logreg", LogisticRegression(max_iter=1000)),
                    ("tree", DecisionTreeClassifier(random_state=42)),
                    ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
        p = pipe(m).fit(Xtr, ytr)
        mv, tr_acc = metrics(yva, p.predict(Xva)), accuracy_score(ytr, p.predict(Xtr))
        print(f"{name:9s} train acc {tr_acc:.3f} | val acc {mv['acc']:.3f} prec {mv['prec']:.3f} "
              f"rec {mv['rec']:.3f} F1 {mv['f1']:.3f}")
    print("depth | train acc | val F1")
    for d in range(1, 11):
        p = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(Xtr, ytr)
        print(f"{d:5d} | {accuracy_score(ytr, p.predict(Xtr)):.3f} | {f1_score(yva, p.predict(Xva)):.3f}")

    # ---- tuning
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gl = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]},
                      cv=cv, scoring="f1").fit(Xtr, ytr)
    gr = GridSearchCV(pipe(RandomForestClassifier(random_state=42)),
                      {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8],
                       "clf__max_features": [3, 4, 5]}, cv=cv, scoring="f1").fit(Xtr, ytr)
    for nm, g in [("logreg", gl), ("forest", gr)]:
        i = g.best_index_
        print(f"{nm}: combos {len(g.cv_results_['params'])} fits {len(g.cv_results_['params']) * 5} | "
              f"best {g.best_params_} | CV F1 {g.best_score_:.3f} std {g.cv_results_['std_test_score'][i]:.3f}")

    # ---- thresholds on validation, then ONE look at test
    models = {"logreg": gl.best_estimator_, "forest": gr.best_estimator_}
    chosen, val_cost = {}, {}
    for nm, m in models.items():
        th, c, curve = best_threshold(yva, m.predict_proba(Xva)[:, 1])
        chosen[nm], val_cost[nm] = th, c
        print(f"{nm}: validation-optimal threshold {th:.2f}, validation cost INR {c:,}")
    print(f"no-action test cost {COST_FN * int(yte.sum()):,} | offer-everybody test cost "
          f"{COST_FP * int((yte == 0).sum()):,}")
    for nm, m in models.items():
        p = (m.predict_proba(Xte)[:, 1] >= chosen[nm]).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
        mt = metrics(yte, p)
        print(f"{nm} TEST: TN/FP/FN/TP {tn}/{fp}/{fn}/{tp} prec {mt['prec']:.3f} rec {mt['rec']:.3f} "
              f"F1 {mt['f1']:.3f} cost INR {cost(yte, p):,}")
    sel = min(val_cost, key=val_cost.get)
    print("SELECTED (by validation cost):", sel, "threshold", chosen[sel])
    p = (models[sel].predict_proba(Xte)[:, 1] >= chosen[sel]).astype(int)
    mt = metrics(yte, p)
    print(f"selected bars: cost {cost(yte, p):,} <= 74,160 ? {cost(yte, p) <= 74160} | recall {mt['rec']:.3f} >= 0.55 ? "
          f"{mt['rec'] >= 0.55} | F1 {mt['f1']:.3f} >= 0.50 ? {mt['f1'] >= 0.50}")

    # ---- explain
    rf = gr.best_estimator_
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    print("top-5 RF importances:\n" + imp.head(5).round(3).to_string())
    lr = gl.best_estimator_
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
    print("LR coefs:", coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]].round(3).to_dict())

    # ---- persist and score
    joblib.dump(models[sel], "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    same = np.array_equal(reloaded.predict_proba(Xte), models[sel].predict_proba(Xte))
    print("reloaded model reproduces test predictions exactly:", same)
    joblib.dump({"threshold": float(chosen[sel]), "model": sel}, "outputs/churn_model_meta.joblib")
    out = pd.DataFrame({"subscriber_id": df.loc[te_idx, "subscriber_id"].values,
                        "churn_probability": reloaded.predict_proba(Xte)[:, 1],
                        "churned": yte.values})
    out.to_csv("outputs/test_scores.csv", index=False)
    print("test_scores.csv rows:", len(out))


if __name__ == "__main__":
    main()
