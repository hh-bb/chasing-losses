"""Export data for the explorer in docs/ (served by GitHub Pages)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data")
OUT = Path("docs/data.json")

sc = pd.read_parquet(D / "scored_30.parquet")
s = pd.read_parquet(D / "sessions.parquet")
p = pd.read_parquet(D / "players.parquet").set_index("player_id")

rng = np.random.default_rng(1)
top = sc.sort_values("logit", ascending=False)
pick = pd.Index(top.head(25).index).union(
    top[top.chaser == 1].sample(15, random_state=1).index).union(
    top[top.chaser == 0].sample(30, random_state=1).index)

players = []
for pid in pick:
    r = sc.loc[pid]
    ss = s[(s.player_id == pid) & (s.start < p.loc[pid, "signup_date"] + pd.Timedelta(days=30))].sort_values("start")
    players.append({
        "id": int(pid),
        "archetype": r.archetype,
        "score": round(float(r.logit), 3),
        "flags": int(r.rule),
        "markers": {k: (None if pd.isna(r[k]) else round(float(r[k]), 2))
                    for k in ["redeposit", "escalation", "extension", "return_gap", "median_odds"]},
        "sessions": {
            "day": ((ss.start - p.loc[pid, "signup_date"]).dt.total_seconds() / 86400).round(2).tolist(),
            "net": (ss.paid_out - ss.staked).round(2).tolist(),
            "staked": ss.staked.round(2).tolist(),
            "deposits": ss.n_deposits.tolist(),
            "product": ss["product"].tolist(),
        },
    })

out = {
    "players": players,
    "all_scores": [[round(float(x), 4), int(y)] for x, y in zip(sc.logit, sc.chaser)],
    "results": json.loads((D / "results.json").read_text()),
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")))
print(f"{len(players)} players, {OUT.stat().st_size / 1024:.0f} KB")
