"""How well do the markers find chasers, and how early?

Two scorers:
- rule: count of red flags with thresholds picked by eye, no labels involved
- logit: logistic regression, 5-fold CV
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

MARKERS = ["redeposit", "escalation", "extension", "return_gap", "median_odds"]
RULES = {
    "redeposit": lambda x: x > 0.05,
    "escalation": lambda x: x > 1.3,
    "extension": lambda x: x > 1.5,
    "return_gap": lambda x: x < 0.7,
    "median_odds": lambda x: x > 3.0,
}


def rule_score(f):
    return sum(RULES[m](f[m]).fillna(False).astype(int) for m in MARKERS)


def logit_scores(f, markers=None):
    markers = markers or MARKERS
    X = f[markers + ["sessions"]].copy()
    for m in markers:
        X[m + "_missing"] = X[m].isna().astype(int)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    proba = cross_val_predict(model, X, f.chaser, cv=cv, method="predict_proba")[:, 1]
    model.fit(X, f.chaser)
    coefs = pd.Series(model[-1].coef_[0], index=X.columns)
    return proba, coefs


def evaluate(days):
    f = build(days)
    f = f[f.sessions >= 3]  # can't say anything about someone with 2 sessions
    rs = rule_score(f)
    lp, coefs = logit_scores(f)
    return f, rs, lp, coefs, {
        "days": days,
        "players": len(f),
        "chasers": int(f.chaser.sum()),
        "rule_auc": roc_auc_score(f.chaser, rs),
        "rule_ap": average_precision_score(f.chaser, rs),
        "logit_auc": roc_auc_score(f.chaser, lp),
        "logit_ap": average_precision_score(f.chaser, lp),
    }


def plot_markers(f):
    order = ["recreational", "regular", "high_roller", "chaser"]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, m in zip(axes, MARKERS):
        data = [f.loc[f.archetype == a, m].dropna() for a in order]
        ax.boxplot(data, showfliers=False, widths=0.6)
        ax.set_xticks(range(1, 5), ["rec", "reg", "high", "chaser"])
        ax.set_title(m)
    fig.suptitle("Markers by archetype, first 30 days", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "markers.png", dpi=130)


def plot_pr(f, rs, lp):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for name, sc in [("logistic regression", lp), ("red flag count", rs)]:
        p, r, _ = precision_recall_curve(f.chaser, sc)
        ax.plot(r, p, label=f"{name}  AP={average_precision_score(f.chaser, sc):.2f}",
                drawstyle="steps-post" if name.startswith("red") else "default")
    ax.axhline(f.chaser.mean(), color="grey", ls=":", label=f"base rate {f.chaser.mean():.0%}")
    ax.set(xlabel="recall", ylabel="precision", title="Finding chasers, first 30 days", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "pr_30d.png", dpi=130)


def plot_by_days(res):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(res.days, res.logit_ap, marker="o", label="logistic regression")
    ax.plot(res.days, res.rule_ap, marker="o", label="red flag count")
    ax.set(xlabel="days of history since signup", ylabel="average precision", ylim=(0, 1), xticks=res.days)
    ax.set_title("A week of history is about as good as two months", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "by_days.png", dpi=130)


if __name__ == "__main__":
    rows = []
    for days in (7, 14, 30, 60):
        f, rs, lp, coefs, r = evaluate(days)
        rows.append(r)
        if days == 30:
            plot_markers(f)
            plot_pr(f, rs, lp)
            f30, lp30, rs30 = f, lp, rs
            print("coefficients (30d):\n", coefs.round(2).sort_values())
    print("ablation (30d, average precision):")
    for name, ms in [("all five", MARKERS), ("escalation only", ["escalation"]),
                     ("all but escalation", [m for m in MARKERS if m != "escalation"])]:
        print(f"  {name:<20} {average_precision_score(f30.chaser, logit_scores(f30, ms)[0]):.3f}")
    res = pd.DataFrame(rows)
    plot_by_days(res)
    print(res.round(3).to_string(index=False))
    res.round(4).to_json(Path("data") / "results.json", orient="records")
    f30.assign(logit=lp30, rule=rs30).to_parquet(Path("data") / "scored_30.parquet")
