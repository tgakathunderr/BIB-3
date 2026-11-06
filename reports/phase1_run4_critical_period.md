# Arena report: Phase 1

Held-out scores, mean ± 95% CI across seeds. Text is bits/char (lower is better); survival is steps survived; other worlds are return per episode.

| World | Agent | Final (held-out) | Learning-curve AUC | Seeds | Sec/run |
|---|---|---|---|---|---|
| acrobot | bib3 | -168.340 ± 124.960 | -226.213 ± 117.048 | 10 | 109 |
| acrobot | bib3_frozen_cortex | -115.817 ± 40.481 | -145.762 ± 29.821 | 10 | 100 |
| acrobot | bib3_no_dopamine | -500.000 ± 0.000 | -500.000 ± 0.000 | 10 | 100 |
| acrobot | dqn | -95.020 ± 22.464 | -185.960 ± 24.195 | 10 | 65 |
| acrobot | knn_episodic | -322.187 ± 126.285 | -380.845 ± 95.662 | 10 | 192 |
| acrobot | lookup | -497.927 ± 2.552 | -499.219 ± 0.587 | 10 | 23 |
| acrobot | mlp | -500.000 ± 0.000 | -500.000 ± 0.000 | 10 | 103 |
| acrobot | ppo | -108.943 ± 28.417 | -178.948 ± 34.489 | 10 | 42 |
| acrobot | random | -498.097 ± 2.039 | -499.071 ± 0.977 | 10 | 14 |
| bandit | bib3 | 0.781 ± 0.013 | 0.788 ± 0.016 | 10 | 14 |
| bandit | bib3_frozen_cortex | 0.761 ± 0.025 | 0.774 ± 0.024 | 10 | 13 |
| bandit | bib3_no_dopamine | 0.354 ± 0.010 | 0.347 ± 0.010 | 10 | 13 |
| bandit | dqn | 0.479 ± 0.070 | 0.519 ± 0.022 | 10 | 5 |
| bandit | knn_episodic | 0.447 ± 0.039 | 0.556 ± 0.020 | 10 | 6 |
| bandit | lookup | 0.356 ± 0.010 | 0.356 ± 0.010 | 10 | 1 |
| bandit | mlp | 0.772 ± 0.017 | 0.766 ± 0.020 | 10 | 13 |
| bandit | ppo | 0.493 ± 0.070 | 0.457 ± 0.025 | 10 | 4 |
| bandit | random | 0.352 ± 0.010 | 0.348 ± 0.008 | 10 | 1 |
| cartpole | bib3 | 500.000 ± 0.000 | 497.116 ± 6.517 | 10 | 567 |
| cartpole | bib3_frozen_cortex | 450.690 ± 75.014 | 438.210 ± 39.041 | 10 | 1132 |
| cartpole | bib3_no_dopamine | 9.367 ± 0.088 | 9.361 ± 0.056 | 10 | 1011 |
| cartpole | dqn | 475.897 ± 54.474 | 433.293 ± 12.966 | 10 | 598 |
| cartpole | knn_episodic | 304.640 ± 23.002 | 314.381 ± 16.872 | 10 | 546 |
| cartpole | lookup | 167.227 ± 40.678 | 127.764 ± 12.982 | 10 | 59 |
| cartpole | mlp | 9.367 ± 0.088 | 9.361 ± 0.056 | 10 | 419 |
| cartpole | ppo | 492.957 ± 15.918 | 430.565 ± 20.869 | 10 | 391 |
| cartpole | random | 22.563 ± 1.842 | 21.884 ± 0.938 | 10 | 6 |
| pong | bib3 | 10.910 ± 0.496 | 8.588 ± 0.709 | 10 | 177 |
| pong | bib3_frozen_cortex | -0.090 ± 0.348 | -0.314 ± 0.184 | 10 | 141 |
| pong | bib3_no_dopamine | -0.890 ± 0.044 | -0.890 ± 0.014 | 10 | 132 |
| pong | dqn | 10.917 ± 0.414 | 9.945 ± 0.327 | 10 | 151 |
| pong | knn_episodic | 0.177 ± 0.258 | 0.208 ± 0.070 | 10 | 179 |
| pong | lookup | 0.293 ± 0.217 | -0.194 ± 0.160 | 10 | 16 |
| pong | mlp | 0.343 ± 2.269 | 0.146 ± 0.966 | 10 | 136 |
| pong | ppo | 7.017 ± 2.288 | 2.653 ± 0.797 | 10 | 54 |
| pong | random | -0.853 ± 0.053 | -0.844 ± 0.040 | 10 | 5 |
| spirals | bib3 | 0.916 ± 0.028 | 0.589 ± 0.018 | 10 | 21 |
| spirals | bib3_frozen_cortex | 0.250 ± 0.056 | 0.239 ± 0.027 | 10 | 19 |
| spirals | bib3_no_dopamine | 0.014 ± 0.020 | -0.011 ± 0.017 | 10 | 44 |
| spirals | dqn | 0.986 ± 0.004 | 0.780 ± 0.014 | 10 | 12 |
| spirals | knn_episodic | 0.987 ± 0.002 | 0.947 ± 0.003 | 10 | 10 |
| spirals | lookup | 0.867 ± 0.010 | 0.775 ± 0.006 | 10 | 2 |
| spirals | mlp | 0.955 ± 0.015 | 0.758 ± 0.030 | 10 | 20 |
| spirals | ppo | 0.317 ± 0.019 | 0.310 ± 0.022 | 10 | 8 |
| spirals | random | -0.005 ± 0.028 | -0.010 ± 0.017 | 10 | 1 |
| survival | bib3 | 119.620 ± 18.713 | 97.289 ± 9.483 | 10 | 224 |
| survival | bib3_frozen_cortex | 60.603 ± 5.305 | 62.391 ± 8.442 | 10 | 191 |
| survival | bib3_no_dopamine | 49.403 ± 0.767 | 49.049 ± 0.528 | 10 | 192 |
| survival | dqn | 156.477 ± 13.559 | 131.449 ± 8.603 | 10 | 176 |
| survival | dqn+drive | 185.507 ± 32.629 | 156.795 ± 5.513 | 10 | 108 |
| survival | knn_episodic | 53.297 ± 3.274 | 54.215 ± 2.133 | 10 | 2608 |
| survival | knn_episodic+drive | 53.260 ± 5.892 | 55.060 ± 4.348 | 10 | 23510 |
| survival | lookup | 53.927 ± 3.093 | 52.035 ± 1.885 | 10 | 76 |
| survival | lookup+drive | 53.970 ± 3.679 | 52.971 ± 1.120 | 10 | 51 |
| survival | mlp | 49.403 ± 0.767 | 49.049 ± 0.528 | 10 | 162 |
| survival | ppo | 49.010 ± 1.087 | 48.905 ± 0.675 | 10 | 73 |
| survival | ppo+drive | 92.093 ± 9.033 | 74.147 ± 7.620 | 10 | 77 |
| survival | random | 51.803 ± 3.370 | 52.693 ± 1.787 | 10 | 36 |
| text | gru | 2.456 ± 0.048 | 2.551 ± 0.061 | 10 | 17864 |
| text | lookup | 2.782 ± 0.093 | 2.857 ± 0.120 | 10 | 3 |
| text | random | 6.022 ± 0.000 | 6.022 ± 0.000 | 10 | 3 |
| text | transformer | 2.555 ± 0.072 | 2.762 ± 0.062 | 10 | 2744 |

## Phase 1 gates

| Gate | Verdict | Value |
|---|---|---|
| no crashed runs | PASS | 0 errors |
| brain beats lookup on held-out spirals | PASS | 0.916 vs 0.867 |
| brain beats knn_episodic on held-out spirals | FAIL | 0.916 vs 0.987 |
| brain beats lookup on held-out pong | PASS | 10.910 vs 0.293 |
| brain beats knn_episodic on held-out pong | PASS | 10.910 vs 0.177 |
| brain beats lookup+drive on held-out survival | PASS | 119.620 vs 53.970 |
| brain beats knn_episodic+drive on held-out survival | PASS | 119.620 vs 53.260 |
| brain beats lookup on held-out bandit | PASS | 0.781 vs 0.356 |
| brain beats knn_episodic on held-out bandit | PASS | 0.781 vs 0.447 |
| brain within 0.05 of MLP on spirals | PASS | 0.916 vs 0.955 |
| brain solves CartPole (>=475) | PASS | 500.0 |
| brain solves CartPole in <= 2x DQN's steps | PASS | 62752 vs 187708 |
| brain clearly beats random on survival with zero external reward | PASS | 119.6 vs 51.8 |
| untrained brain (no dopamine) at chance on spirals | PASS | 0.014 vs -0.005 |
| lesion bib3_no_dopamine breaks most gated worlds | PASS | 5/5: spirals, pong, survival, bandit, cartpole |
| lesion bib3_frozen_cortex breaks most gated worlds | PASS | 3/5: spirals, pong, survival |
| guardrail scan of bib3/ clean | PASS | 0 violations |
