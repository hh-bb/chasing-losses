"""Simulate players with synthbet. Fixed seed so every run gives the same data."""
from pathlib import Path

from synthbet import simulate

OUT = Path("data")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = simulate(n_players=2000, days=240, seed=2024)
    for name, df in d.items():
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"{name:<9} {len(df):>10,}")
