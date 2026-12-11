# Partial observability (summer PV, sizing at 42% self-consumption)

50% of loads metered, transformer P/Q, PMUs at the repo's 20% buses (root excluded); 4 folds x 2 weeks, 56 test days.

## Voltage CRPS (1e-4 pu), all non-root buses

| Grid | B1 Gauss bottom-up | B2 QR bottom-up | R3a projection, diagonal W | R3b projection, full-covariance W | Full metering, arm 2'c (results4) | Share of metering gap closed by R3a |
|---|---|---|---|---|---|---|
| Alps-Periurban | 4.570 | 4.557 | 3.720 | 3.661 | 3.422 | 74% |
| Jura-Urban | 46.32 | 45.03 | 41.38 | 43.70 | 40.14 | 75% |
| Midlands-Urban | 4.440 | 4.412 | 4.095 | 4.177 | 3.881 | 60% |
| Midlands-Rural | 10.76 | 10.66 | 10.08 | 10.92 | 9.867 | 73% |

Gap closed = (B2 - R3a) / (B2 - full metering).

## R3a relative to B2 (mean daily difference, 95% bootstrap CI; negative = better)

| Grid | CRPS all | CRPS at PMU buses | CRPS other buses | 1% loss | 99% loss | Overvoltage Brier |
|---|---|---|---|---|---|---|
| Alps-Periurban | -18.4 [-19.7,-17.1] | -33.2 | -14.6 [-16.0,-13.2] | -5.7 [-11.2,+0.3] | -20.2 | -10.1 |
| Jura-Urban | -8.1 [-12.8,-3.4] | -8.0 | -8.1 [-13.1,-3.3] | -20.0 | -52.5 | -29.5 |
| Midlands-Urban | -7.2 [-8.3,-6.1] | -10.0 | -6.1 [-7.0,-5.1] | -41.2 | -14.6 | +1.7 [-2.5,+6.3] |
| Midlands-Rural | -5.4 [-6.6,-4.2] | -6.1 | -5.3 [-6.5,-4.1] | -3.7 [-7.4,-0.2] | -29.5 | +2.0 [-2.1,+6.0] |

90% coverage: B1 0.73-0.84, B2 0.73-0.81, R3a 0.81-0.83, R3b 0.76-0.85; full metering 0.87-0.91.
