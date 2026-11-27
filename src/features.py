"""Behavioural markers per player, using only their first N days.

python src/features.py 30   -> data/features_30.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data")


def load():
    p = pd.read_parquet(D / "players.parquet")
    s = pd.read_parquet(D / "sessions.parquet")
    b = pd.read_parquet(D / "bets.parquet")
    return p, s, b


def window(p, s, b, days):
    s = s.merge(p[["player_id", "signup_date"]], on="player_id")
    s = s[s.start < s.signup_date + pd.Timedelta(days=days)].drop(columns="signup_date")
    b = b[b.session_id.isin(s.session_id)]
    return s, b


def escalation(b, s):
    """Median ratio: next stake after a losing bet / next stake after a winning bet. ~1 means stake ignores results."""
    b = b.sort_values(["session_id", "seq"])
    nxt = b.groupby("session_id").stake.shift(-1)
    r = (nxt / b.stake).rename("ratio")
    lost = b.payout < b.stake
    t = pd.DataFrame({"session_id": b.session_id, "ratio": r, "lost": lost}).dropna()
    t = t.merge(s[["session_id", "player_id"]], on="session_id")
    g = t.groupby(["player_id", "lost"]).ratio.mean().unstack()
    return (g.get(True) / g.get(False)).rename("escalation")


def extension(s):
    """Bets per session when the session ended down / when it ended up."""
    net = s.paid_out - s.staked
    g = s.assign(down=net < 0).groupby(["player_id", "down"]).n_bets.mean().unstack()
    return (g.get(True) / g.get(False)).rename("extension")


def return_gap(s):
    """Hours until next session after a losing session / after a winning one. <1 means they come back faster after losing."""
    s = s.sort_values(["player_id", "start"])
    gap = (s.groupby("player_id").start.shift(-1) - s.end).dt.total_seconds() / 3600
    t = pd.DataFrame({"player_id": s.player_id, "gap": gap, "down": s.paid_out < s.staked}).dropna()
    g = t.groupby(["player_id", "down"]).gap.median().unstack()
    return (g.get(True) / g.get(False)).rename("return_gap")


def build(days):
    p, s, b = load()
    s, b = window(p, s, b, days)
    f = s.groupby("player_id").agg(
        sessions=("session_id", "size"),
        redeposit=("n_deposits", lambda x: (x > 1).mean()),
        staked=("staked", "sum"),
    )
    f = f.join(escalation(b, s)).join(extension(s)).join(return_gap(s))
    sp = b.dropna(subset=["odds"]).merge(s[["session_id", "player_id"]])
    f = f.join(sp.groupby("player_id").odds.median().rename("median_odds"))
    f = f.join(p.set_index("player_id").archetype)
    f["chaser"] = (f.archetype == "chaser").astype(int)
    return f


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    f = build(days)
    f.to_parquet(D / f"features_{days}.parquet")
    print(f.groupby("archetype").median(numeric_only=True).round(2).T)
    print(f.isna().mean().round(2).to_dict())
