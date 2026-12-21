# Expected shortfall: what VaR does not show

Two **simulated teaching cases** on why risk teams report expected shortfall (ES) next to value at risk (VaR). All data is synthetic.

![Same VaR with different tails, and the subadditivity problem](expected_shortfall.png)

## Definitions
- **VaR at 99%:** the loss that is exceeded on 1% of days. It says where the bad days start, not how bad they get.
- **ES at 99%:** the average loss on those worst 1% of days.

## Case 1: same VaR, different tails (2,000,000 simulated days, seed 42)
Portfolio A has normal returns. Portfolio B has fat-tailed returns (Student-t with 3 degrees of freedom), scaled so its 99% VaR matches A's. Losses are in % of portfolio value per day.

| | A: normal | B: fat-tailed |
|---|---|---|
| Daily standard deviation | 1.00 | 0.90 |
| 99% VaR | 2.33 | 2.33 |
| 97.5% ES | 2.34 | 2.59 |
| 99% ES | 2.67 | 3.59 |
| 99% ES divided by 99% VaR | 1.15x | 1.54x |
| Chance of a loss above 5% on a day | essentially 0 (1 day in 2 million) | 0.12% |

B looks calmer by standard deviation and equal by VaR, but its bad days are much worse.

For a normal distribution, 97.5% ES (2.34) is almost the same as 99% VaR (2.33). That is one reason regulators could move the main market-risk measure from 99% VaR to 97.5% ES without changing the level for well-behaved data, while capturing more of fat tails.

## Case 2: VaR can say that combining positions adds risk
Two independent bonds. Each loses 100 with probability 4% and otherwise gains 2. All figures at 95%.

| | Each bond | Sum of the two | Portfolio of both |
|---|---|---|---|
| VaR | 0 | 0 | 98 |
| ES | 79.6 | 159.2 | 101.3 |

Each bond has a default chance below the 5% cut-off, so each bond's VaR is 0. Together the chance of at least one default is 7.84%, above 5%, so the portfolio's VaR jumps to 98. VaR says diversifying made things worse. ES behaves sensibly: the portfolio's ES (101.3) is below the sum of the parts (159.2).

## Run it
```bash
pip install -r requirements.txt
python expected_shortfall_sim.py
```

## Limits
- Portfolio B is a stand-in for fat tails. A Student-t with 3 degrees of freedom allows a loss above 100% of the portfolio, which is not possible for a long-only position. Do not read its extreme days literally.
- ES depends on a few extreme observations, so it is noisier to estimate than VaR and harder to backtest.
- Returns are independent from day to day here. Real volatility clusters.
- ES is only as good as the model of the tail. If the tail is wrong, so is ES.

## Possible extensions
Estimating ES from historical data and a GARCH model, standard errors of ES, a backtest of ES, comparing VaR and ES limits on a real return series.

*For learning purposes, not financial advice.*
