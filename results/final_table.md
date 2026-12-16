# Final results

Same false-alarm target for every detector: 5% of clean runs; alarm after 3 positive steps in a row; thresholds set on 100 clean runs.

## Main comparison (test runs; LSTMs over 10 training seeds)

| Attack | Detector | Median delay (s) | Range over seeds (s) | Detected | True deviation at alarm (m) |
|---|---|---|---|---|---|
| jump | D1 NIS | 0.2 | - | 100% | 0.3 |
| jump | D2 CUSUM | 0.3 | - | 100% | 0.3 |
| jump | D3 LSTM (raw) | 38.8 | 4.1 - 56.2 | 77% | 12.6 |
| jump | D4 LSTM (residuals) | 0.3 | 0.3 - 0.5 | 100% | 0.4 |
| ramp | D1 NIS | 29.5 | - | 91% | 12.2 |
| ramp | D2 CUSUM | 13.3 | - | 100% | 4.2 |
| ramp | D3 LSTM (raw) | 75.8 | 35.7 - 81.4 | 53% | 30.5 |
| ramp | D4 LSTM (residuals) | 12.4 | 9.6 - 14.3 | 100% | 4.0 |
| staircase | D1 NIS | 25.3 | - | 94% | 10.5 |
| staircase | D2 CUSUM | 13.7 | - | 100% | 4.9 |
| staircase | D3 LSTM (raw) | 62.6 | 18.2 - 82.2 | 68% | 21.8 |
| staircase | D4 LSTM (residuals) | 8.2 | 5.2 - 9.0 | 100% | 4.0 |

False alarm rate on the 18 clean test runs: D1 11%, D2 6%, D4 9%, D3 11%.

## The single D4 kept for the demo (seed 1, chosen by validation loss)

| Attack | D1 NIS | D2 CUSUM | D4 (chosen) |
|---|---|---|---|
| jump | 0.2 s (100%) | 0.3 s (100%) | 0.4 s (100%) |
| ramp | 29.5 s (91%) | 13.3 s (100%) | 12.4 s (100%) |
| staircase | 25.3 s (94%) | 13.7 s (100%) | 7.0 s (100%) |

## Hypothesis A, data scarcity: median delay (s) and detection rate

| Training data | Ramp D4 | Ramp D3 | Staircase D4 | Staircase D3 |
|---|---|---|---|---|
| 10% | 19.8 (99%) | 73.1 (37%) | 17.8 (100%) | 46.0 (62%) |
| 25% | 15.1 (99%) | 81.3 (24%) | 14.2 (100%) | 77.3 (38%) |
| 50% | 15.1 (100%) | 76.5 (36%) | 14.6 (100%) | 60.2 (65%) |
| 100% | 12.4 (100%) | 75.8 (53%) | 8.2 (100%) | 62.6 (68%) |
