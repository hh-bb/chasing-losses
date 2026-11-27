# chasing-losses

Can you spot a loss chaser from their first month of play?

Loss chasing (raising stakes or playing longer to win back losses) is one of the earliest signs of problem gambling. Operators are supposed to catch it. This tests five common behavioural markers on synthetic players where the ground truth is known.

**[Try the explorer](https://hh-bb.github.io/chasing-losses/)**: move the threshold, then click through the players it flags or misses.

![precision recall](figures/pr_30d.png)

## Setup

- 2,000 players over 240 days from [synthbet](https://github.com/hh-bb/synthbet), 10% of them chasers with varying intensity (14% once light players are dropped)
- Features computed on each player's first N days only
- Players with fewer than 3 sessions dropped
- Two scorers:
  - **red flag count**: 5 thresholds picked by eye, no labels used
  - **logistic regression**: 5-fold cross-validated

## Markers

| marker | what it measures |
|---|---|
| redeposit | share of sessions with more than one deposit |
| escalation | next stake after a loss / next stake after a win |
| extension | bets per losing session / bets per winning session |
| return_gap | hours to come back after losing / after winning |
| median_odds | median sports odds taken |

![markers](figures/markers.png)

## Results

- Escalation does almost all the work:

  | model | AP |
  |---|---|
  | all five markers | 0.83 |
  | escalation only | 0.84 |
  | all but escalation | 0.69 |
- Extension points the wrong way: losing sessions are longer for everyone, because more bets means more chances to end down
- Return gap barely separates anyone
- At a 0.5 threshold the model flags 161 players: 85% precision, 64% recall. False alarms are mostly heavy regulars
- The hand-written red flag count reaches AP 0.51. Not useless, but it gets beaten by a 6-feature logistic regression

## How early?

![by days](figures/by_days.png)

| days | players | chasers | rule AP | logistic AP | logistic AUC |
|---|---|---|---|---|---|
| 7 | 608 | 138 | 0.59 | 0.87 | 0.95 |
| 14 | 1,069 | 202 | 0.57 | 0.85 | 0.95 |
| 30 | 1,550 | 214 | 0.51 | 0.83 | 0.95 |
| 60 | 1,708 | 214 | 0.51 | 0.85 | 0.96 |

A week is enough. Later windows add slower, quieter players to the pool, which keeps AP flat instead of rising.

## Caveat

The generator has these behaviours built in, so this measures how detectable they are through noise, not whether they're the right markers in real life. The real-world part is in the literature, e.g. Braverman & Shaffer (2012) on early betting patterns in internet sports betting.

## Run it

```
pip install -r requirements.txt
make
```

`make` generates the data, builds features for 7/14/30/60 days, fits the models, writes `figures/` and `docs/data.json`.

## Layout

```
src/generate.py   simulate players
src/features.py   markers per player for a window
src/model.py      scoring, evaluation, figures
src/site.py       data for the explorer
docs/             the explorer (GitHub Pages)
```
