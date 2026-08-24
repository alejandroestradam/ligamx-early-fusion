"""Train the tabular tower MLP N_RUNS times and save every run's E_tab
embeddings and held-out metrics to disk.

N_RUNS=100 per a power analysis (Colas, Sigaud & Oudeyer 2018, "How Many
Random Seeds?") applied to our own 10-run fusion pilot: observed paired
accuracy delta 0.0143, std 0.0429 -> ~71 runs needed for 80% power at
alpha=0.05, padded to 100 per that paper's own recommendation to run
above the computed minimum since the pilot's variance estimate is itself
noisy. Table I's separate 10-run average (the advisor's original,
narrower request) is unaffected -- those numbers are reproduced exactly
by seeds 0-9 here and stay valid as a subset of this larger run.

Why this exists: tabular_tower.py's main() only ever kept the last
trained model, so any downstream fusion experiment had to either reuse
one arbitrary run or retrain the MLP from scratch each time (slow, and
what train_fusion_significance.py did). Caching all 10 runs' embeddings
here decouples "how much does the tabular tower's own training noise
matter" from "how much does adding text change the outcome" -- fusion
experiments can now load a specific run's E_tab straight from disk
instead of retraining the MLP.

Outputs:
  data/processed/tabular_embeddings_runs.csv   -- one row per (run, match),
      columns: run_id, id, date, home_team, away_team, result, e_tab_0..63
  data/processed/tabular_tower_runs_metrics.csv -- one row per run,
      the held-out-split metrics already reported in Table I
"""

from pathlib import Path

import pandas as pd
# tabular_tower (torch) must import before modeling (xgboost) -- both
# bundle their own OpenMP runtime and the reverse order segfaults on
# macOS with no traceback (see tabular_tower_significance.py).
from tabular_tower import EMBED_DIM, make_tensors, train_and_evaluate_mlp
from modeling import load_features

N_RUNS = 100
EMBEDDINGS_OUTPUT_PATH = Path('data/processed/tabular_embeddings_runs.csv')
METRICS_OUTPUT_PATH = Path('data/processed/tabular_tower_runs_metrics.csv')


def main():
    df = load_features()
    num_teams = int(pd.concat([df['home_team_id'], df['away_team_id']]).max()) + 1
    print(f'{len(df)}-match full dataset, {N_RUNS} runs\n')

    embedding_cols = [f'e_tab_{i}' for i in range(EMBED_DIM)]
    all_embeddings, all_metrics = [], []

    for seed in range(N_RUNS):
        import torch
        model, mean, std, metrics = train_and_evaluate_mlp(df, num_teams, random_state=seed)

        all_home, all_away, all_cont, _ = make_tensors(df, mean, std)
        with torch.no_grad():
            e_tab = model.embed(all_home, all_away, all_cont).numpy()

        run_df = pd.concat([
            pd.DataFrame({'run_id': seed}, index=df.index),
            df[['id', 'date', 'home_team', 'away_team', 'result']].reset_index(drop=True),
            pd.DataFrame(e_tab, columns=embedding_cols),
        ], axis=1)
        all_embeddings.append(run_df)

        all_metrics.append({
            'run_id': seed,
            'accuracy': metrics['accuracy'],
            'precision_macro': metrics['precision_macro'],
            'recall_macro': metrics['recall_macro'],
            'f1_macro': metrics['f1_macro'],
            'log_loss': metrics['log_loss'],
            'recall_H': metrics['recall_per_class']['H'],
            'recall_D': metrics['recall_per_class']['D'],
            'recall_A': metrics['recall_per_class']['A'],
        })
        print(f'  run {seed}: accuracy={metrics["accuracy"]:.4f}  log_loss={metrics["log_loss"]:.4f}  '
              f'({len(df)} embeddings extracted)', flush=True)

    embeddings_df = pd.concat(all_embeddings, ignore_index=True)
    EMBEDDINGS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    embeddings_df.to_csv(EMBEDDINGS_OUTPUT_PATH, index=False)
    print(f'\nSaved {len(embeddings_df)} rows ({N_RUNS} runs x {len(df)} matches) to {EMBEDDINGS_OUTPUT_PATH}')

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f'Saved {len(metrics_df)} rows of per-run metrics to {METRICS_OUTPUT_PATH}')
    print('\nPer-run metrics:')
    print(metrics_df.set_index('run_id').round(4).to_string())


if __name__ == '__main__':
    main()
