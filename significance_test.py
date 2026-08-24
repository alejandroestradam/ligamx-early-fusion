"""Is the fusion result in Table III (52.9% -> 57.1% accuracy) real signal
or noise from a 70-match test set?

Three independent checks, all on the same 350-match Club América subset
train_fusion.py uses:

1. McNemar's exact test on the single reported run: pairs each test
   match's E_tab-only correctness against its E_fusion correctness (same
   test matches, same seed) and asks whether fusion wins on discordant
   pairs more often than chance.
2. Bootstrap CI on the accuracy delta: resamples the 70 test matches
   with replacement to see how much the reported gap moves around due to
   which matches happened to land in the test split.
3. Multi-seed re-run: XGBoost's subsample/colsample_bytree make training
   itself stochastic (see modeling.py's random_state). Re-running both
   models under 20 seeds separates "fusion reliably helps" from "seed 42
   happened to favor fusion."
"""

import numpy as np
from scipy import stats

from modeling import train_and_evaluate
from train_fusion import load_fusion_dataset

N_BOOTSTRAP = 10000
N_SEEDS = 20
RNG_SEED = 0


def mcnemar_exact(correct_a, correct_b, name_a, name_b):
    # discordant pairs: a right/b wrong, and a wrong/b right
    b_wins = int(np.sum((~correct_a) & correct_b))   # b right, a wrong
    a_wins = int(np.sum(correct_a & (~correct_b)))    # a right, b wrong
    n_discordant = a_wins + b_wins
    if n_discordant == 0:
        print(f'  No discordant predictions between {name_a} and {name_b} -- test undefined.')
        return
    # exact two-sided binomial test on the discordant pairs, H0: p=0.5
    result = stats.binomtest(b_wins, n_discordant, p=0.5, alternative='two-sided')
    print(f'  Discordant pairs: {n_discordant} (of {len(correct_a)} test matches)')
    print(f'    {name_a} right / {name_b} wrong: {a_wins}')
    print(f'    {name_b} right / {name_a} wrong: {b_wins}')
    print(f'  McNemar exact test p-value: {result.pvalue:.4f}')
    verdict = 'SIGNIFICANT at alpha=0.05' if result.pvalue < 0.05 else 'NOT significant at alpha=0.05'
    print(f'  -> {verdict}')


def bootstrap_ci(correct_a, correct_b, name_a, name_b, rng):
    n = len(correct_a)
    deltas = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        deltas[i] = correct_b[idx].mean() - correct_a[idx].mean()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_b_better = float(np.mean(deltas > 0))
    observed = correct_b.mean() - correct_a.mean()
    print(f'  Observed accuracy delta ({name_b} - {name_a}): {observed:+.4f}')
    print(f'  Bootstrap 95% CI on that delta: [{lo:+.4f}, {hi:+.4f}]')
    print(f'  Fraction of bootstrap resamples where {name_b} > {name_a}: {p_b_better:.1%}')
    if lo <= 0 <= hi:
        print(f'  -> CI includes 0: NOT statistically distinguishable from no difference.')
    else:
        print(f'  -> CI excludes 0: statistically distinguishable from no difference.')


def multi_seed_comparison(df, e_tab_cols, e_text_cols):
    tab_acc, fus_acc = [], []
    tab_f1, fus_f1 = [], []
    tab_ll, fus_ll = [], []
    for seed in range(N_SEEDS):
        r_tab = train_and_evaluate(df, e_tab_cols, random_state=seed)
        r_fus = train_and_evaluate(df, e_tab_cols + e_text_cols, random_state=seed)
        tab_acc.append(r_tab['accuracy']); fus_acc.append(r_fus['accuracy'])
        tab_f1.append(r_tab['f1_macro']); fus_f1.append(r_fus['f1_macro'])
        tab_ll.append(r_tab['log_loss']); fus_ll.append(r_fus['log_loss'])

    tab_acc, fus_acc = np.array(tab_acc), np.array(fus_acc)
    tab_f1, fus_f1 = np.array(tab_f1), np.array(fus_f1)
    tab_ll, fus_ll = np.array(tab_ll), np.array(fus_ll)
    acc_delta = fus_acc - tab_acc
    f1_delta = fus_f1 - tab_f1
    ll_delta = fus_ll - tab_ll

    print(f'  Over {N_SEEDS} seeds (same chronological split, only XGBoost training stochasticity varies):')
    print(f'    E_tab only   accuracy: {tab_acc.mean():.4f} +/- {tab_acc.std():.4f}  (range {tab_acc.min():.4f}-{tab_acc.max():.4f})')
    print(f'    E_fusion     accuracy: {fus_acc.mean():.4f} +/- {fus_acc.std():.4f}  (range {fus_acc.min():.4f}-{fus_acc.max():.4f})')
    print(f'    accuracy delta:        {acc_delta.mean():+.4f} +/- {acc_delta.std():.4f}  '
          f'(fusion wins {np.sum(acc_delta > 0)}/{N_SEEDS} seeds, ties {np.sum(acc_delta == 0)})')
    print(f'    macro-F1 delta:        {f1_delta.mean():+.4f} +/- {f1_delta.std():.4f}  '
          f'(fusion wins {np.sum(f1_delta > 0)}/{N_SEEDS} seeds)')
    print(f'    log-loss delta:        {ll_delta.mean():+.4f} +/- {ll_delta.std():.4f}  '
          f'(fusion better i.e. lower on {np.sum(ll_delta < 0)}/{N_SEEDS} seeds)')

    t_stat, p_val = stats.ttest_1samp(acc_delta, 0.0)
    print(f'  Paired t-test on accuracy delta across seeds: t={t_stat:.3f}, p={p_val:.4f}')
    verdict = 'SIGNIFICANT at alpha=0.05' if p_val < 0.05 else 'NOT significant at alpha=0.05'
    print(f'  -> {verdict}')
    return acc_delta


def main():
    df, e_tab_cols, e_text_cols = load_fusion_dataset()
    rng = np.random.default_rng(RNG_SEED)

    print(f'{len(df)}-match Club América subset, chronological 80/20 split '
          f'({int(len(df) * 0.2)} test matches), seed 42 (paper.tex Table III)\n')

    tab_result = train_and_evaluate(df, e_tab_cols)
    fus_result = train_and_evaluate(df, e_tab_cols + e_text_cols)
    correct_tab = (tab_result['pred'] == tab_result['y_test'].values)
    correct_fus = (fus_result['pred'] == fus_result['y_test'].values)
    print(f'Reported run: E_tab accuracy={tab_result["accuracy"]:.4f}, '
          f'E_fusion accuracy={fus_result["accuracy"]:.4f}\n')

    print('=== 1. McNemar exact test (paired, single reported run) ===')
    mcnemar_exact(correct_tab, correct_fus, 'E_tab', 'E_fusion')

    print('\n=== 2. Bootstrap CI on accuracy delta (resample test matches) ===')
    bootstrap_ci(correct_tab, correct_fus, 'E_tab', 'E_fusion', rng)

    print(f'\n=== 3. Multi-seed re-run ({N_SEEDS} seeds, isolates training stochasticity) ===')
    multi_seed_comparison(df, e_tab_cols, e_text_cols)

    print(f'\n=== Context: standard error of a single accuracy estimate at n={len(tab_result["y_test"])} ===')
    n = len(tab_result['y_test'])
    for p, label in [(0.53, 'p~0.53 (E_tab)'), (0.57, 'p~0.57 (E_fusion)')]:
        se = (p * (1 - p) / n) ** 0.5
        print(f'  {label}: SE = {se:.4f} -> a ~95% margin of error of +/-{1.96*se:.4f} ({1.96*se*100:.1f}pp) on accuracy alone')


if __name__ == '__main__':
    main()
