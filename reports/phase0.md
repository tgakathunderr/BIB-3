# Arena report: Phase 0

Held-out scores, mean ± 95% CI across seeds. Text is bits/char (lower is better); survival is steps survived; other worlds are return per episode.

| World | Agent | Final (held-out) | Learning-curve AUC | Seeds | Sec/run |
|---|---|---|---|---|---|
| acrobot | dqn | -95.020 ± 22.464 | -185.960 ± 24.195 | 10 | 65 |
| acrobot | knn_episodic | -322.187 ± 126.285 | -380.845 ± 95.662 | 10 | 192 |
| acrobot | lookup | -497.927 ± 2.552 | -499.219 ± 0.587 | 10 | 23 |
| acrobot | ppo | -108.943 ± 28.417 | -178.948 ± 34.489 | 10 | 42 |
| acrobot | random | -498.097 ± 2.039 | -499.071 ± 0.977 | 10 | 14 |
| bandit | dqn | 0.479 ± 0.070 | 0.519 ± 0.022 | 10 | 5 |
| bandit | knn_episodic | 0.447 ± 0.039 | 0.556 ± 0.020 | 10 | 6 |
| bandit | lookup | 0.356 ± 0.010 | 0.356 ± 0.010 | 10 | 1 |
| bandit | ppo | 0.493 ± 0.070 | 0.457 ± 0.025 | 10 | 4 |
| bandit | random | 0.352 ± 0.010 | 0.348 ± 0.008 | 10 | 1 |
| cartpole | dqn | 475.897 ± 54.474 | 433.293 ± 12.966 | 10 | 598 |
| cartpole | knn_episodic | 304.640 ± 23.002 | 314.381 ± 16.872 | 10 | 546 |
| cartpole | lookup | 167.227 ± 40.678 | 127.764 ± 12.982 | 10 | 59 |
| cartpole | ppo | 492.957 ± 15.918 | 430.565 ± 20.869 | 10 | 391 |
| cartpole | random | 22.563 ± 1.842 | 21.884 ± 0.938 | 10 | 6 |
| pong | dqn | 10.917 ± 0.414 | 9.945 ± 0.327 | 10 | 151 |
| pong | knn_episodic | 0.177 ± 0.258 | 0.208 ± 0.070 | 10 | 179 |
| pong | lookup | 0.293 ± 0.217 | -0.194 ± 0.160 | 10 | 16 |
| pong | ppo | 7.017 ± 2.288 | 2.653 ± 0.797 | 10 | 54 |
| pong | random | -0.853 ± 0.053 | -0.844 ± 0.040 | 10 | 5 |
| spirals | dqn | 0.986 ± 0.004 | 0.780 ± 0.014 | 10 | 12 |
| spirals | knn_episodic | 0.987 ± 0.002 | 0.947 ± 0.003 | 10 | 10 |
| spirals | lookup | 0.867 ± 0.010 | 0.775 ± 0.006 | 10 | 2 |
| spirals | ppo | 0.317 ± 0.019 | 0.310 ± 0.022 | 10 | 8 |
| spirals | random | -0.005 ± 0.028 | -0.010 ± 0.017 | 10 | 1 |
| survival | dqn | 156.477 ± 13.559 | 131.449 ± 8.603 | 10 | 176 |
| survival | dqn+drive | 185.507 ± 32.629 | 156.795 ± 5.513 | 10 | 108 |
| survival | knn_episodic | 53.297 ± 3.274 | 54.215 ± 2.133 | 10 | 2608 |
| survival | knn_episodic+drive | 53.260 ± 5.892 | 55.060 ± 4.348 | 10 | 23510 |
| survival | lookup | 53.927 ± 3.093 | 52.035 ± 1.885 | 10 | 76 |
| survival | lookup+drive | 53.970 ± 3.679 | 52.971 ± 1.120 | 10 | 51 |
| survival | ppo | 49.010 ± 1.087 | 48.905 ± 0.675 | 10 | 73 |
| survival | ppo+drive | 92.093 ± 9.033 | 74.147 ± 7.620 | 10 | 77 |
| survival | random | 51.803 ± 3.370 | 52.693 ± 1.787 | 10 | 36 |
| text | gru | 2.456 ± 0.048 | 2.551 ± 0.061 | 10 | 17864 |
| text | lookup | 2.782 ± 0.093 | 2.857 ± 0.120 | 10 | 3 |
| text | random | 6.022 ± 0.000 | 6.022 ± 0.000 | 10 | 3 |
| text | transformer | 2.555 ± 0.072 | 2.762 ± 0.062 | 10 | 2744 |

## Phase 0 gates

| Gate | Verdict | Value |
|---|---|---|
| no crashed runs | PASS | 0 errors |
| dqn solves CartPole (>=475) | PASS | 475.9 |
| ppo solves CartPole (>=475) | PASS | 493.0 |
| transformer beats n-gram lookup on held-out text (bits/char) | PASS | 2.555 vs 2.782 |
| transformer <= 3.0 bits/char on held-out text | PASS | 2.555 |
| best backprop rival beats lookup on held-out spirals | PASS | 0.986 vs 0.867 |
| best backprop rival beats lookup on held-out pong | PASS | 10.917 vs 0.293 |
| best backprop rival beats lookup on held-out bandit | PASS | 0.493 vs 0.356 |
| best backprop rival beats lookup on held-out cartpole | PASS | 492.957 vs 167.227 |
| best backprop rival beats lookup on held-out acrobot | PASS | -95.020 vs -497.927 |
| best backprop rival beats lookup+drive on held-out survival | PASS | 185.507 vs 53.970 |
