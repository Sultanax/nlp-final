Paired bootstrap over 5000 test clues (2000 resamples, lam=1.0). Multi-seed methods use the per-clue score averaged over seeds. p(Δ≤0) = share of resamples where the method does not beat the reference (a one-sided bootstrap p-value).

Reference: **logprob_sum** (the best untrained baseline on test Coryat, which makes the comparison conservative)

| method | Coryat | 95% CI | Δ vs logprob_sum | Δ 95% CI | p(Δ≤0) |
|---|---|---|---|---|---|
| always_buzz | +34.5 | [+6.0, +63.6] | -229.5 | [-248.8, -211.4] | 1.000 |
| logprob_sum | +264.0 | [+244.3, +283.5] | – | – | – |
| logprob_mean | +235.0 | [+214.4, +254.8] | -29.0 | [-39.8, -17.6] | 1.000 |
| logprob_first | +222.1 | [+202.2, +242.0] | -41.9 | [-53.7, -29.8] | 1.000 |
| verbalized | +150.8 | [+132.7, +169.2] | -113.2 | [-129.8, -96.7] | 1.000 |
| rtuning | +196.2 | [+179.1, +214.8] | -67.8 | [-83.0, -52.2] | 1.000 |
| abl_bce | +236.4 | [+216.0, +256.0] | -27.6 | [-40.6, -15.2] | 1.000 |
| abl_bce_devtuned | +237.8 | [+217.8, +257.9] | -26.2 | [-38.7, -14.0] | 1.000 |
| abl_bce_lp | +279.7 | [+261.0, +299.2] | +15.7 | [+6.4, +24.7] | 0.001 |
| abl_bce_lp_devtuned | +277.5 | [+259.1, +296.1] | +13.5 | [+4.1, +22.8] | 0.003 |
| abl_es_nometa | +222.4 | [+201.6, +242.1] | -41.6 | [-55.2, -28.8] | 1.000 |
| abl_es_noweight | +233.2 | [+213.7, +252.1] | -30.8 | [-43.5, -18.4] | 1.000 |
| abl_es_prompt_only | +214.8 | [+194.6, +234.2] | -49.2 | [-62.4, -36.5] | 1.000 |
| abl_wbce | +236.3 | [+216.1, +255.8] | -27.7 | [-40.8, -15.2] | 1.000 |
| abl_wbce_devtuned | +231.8 | [+213.2, +250.1] | -32.2 | [-45.1, -20.1] | 1.000 |
| buzz_es | +225.7 | [+205.4, +245.6] | -38.3 | [-51.7, -25.3] | 1.000 |
| buzz_es_lamcond | +230.7 | [+210.9, +249.6] | -33.3 | [-46.3, -20.5] | 1.000 |
| buzz_es_lp | +275.7 | [+256.3, +295.0] | +11.7 | [+1.5, +21.0] | 0.011 |

Head-to-head:

| a − b | Δ Coryat | 95% CI | p(Δ≤0) |
|---|---|---|---|
| buzz_es − abl_bce | -10.7 | [-18.1, -3.8] | 0.997 |
| buzz_es − abl_es_noweight | -7.5 | [-13.1, -2.1] | 0.997 |
| buzz_es_lp − buzz_es | +50.0 | [+40.7, +59.6] | 0.000 |
| abl_bce_lp − abl_bce | +43.4 | [+34.1, +52.7] | 0.000 |
| buzz_es − abl_es_prompt_only | +10.9 | [-1.0, +22.3] | 0.034 |
