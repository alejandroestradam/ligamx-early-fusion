"""PyTorch Tabular Tower (Tower 1 of the two-tower architecture).

Trains an MLP with a temporary classification head on the engineered
tabular features (feature_engineering.py), using the same leakage-free
chronological split as modeling.py's XGBoost baseline so results are
comparable. Once trained, the classification head is discarded and the
tower's penultimate layer is used to extract a dense embedding E_tab per
match — the artifact the eventual fusion step will combine with the text
tower's E_text.

Team IDs go through an nn.Embedding rather than being fed as raw
integers: unlike the tree-based baseline, an MLP would otherwise treat a
team_id's numeric value as a meaningful magnitude/ordering, which it
isn't — it's an arbitrary label.
"""

from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from modeling import RESULT_TO_LABEL, load_features

TEST_FRACTION = 0.2
VAL_FRACTION_OF_TRAIN = 0.15
RANDOM_STATE = 42
TEAM_EMBED_DIM = 8
HIDDEN_DIM = 128
EMBED_DIM = 64          # E_tab dimensionality
MAX_EPOCHS = 200
PATIENCE = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

CONTINUOUS_COLUMNS = [
    'home_elo_pre_match', 'away_elo_pre_match', 'elo_diff',
    'home_matches_played_prior', 'home_rest_days',
    'away_matches_played_prior', 'away_rest_days',
]
for side in ('home', 'away'):
    for window in (3, 5):
        for stat in ('goals_for', 'goals_against', 'points'):
            CONTINUOUS_COLUMNS.append(f'{side}_form_{stat}_last_{window}')
            CONTINUOUS_COLUMNS.append(f'{side}_venue_form_{stat}_last_{window}')


class TabularTower(nn.Module):
    """Team-ID embeddings + continuous features -> MLP -> E_tab.

    `classifier` is only used during training (cross-entropy against the
    match outcome). It's the classification head the README's transfer
    learning step removes once the tower is trained, so E_tab can be
    reused downstream as a dense embedding instead of a hard prediction.
    """

    def __init__(self, num_teams, n_continuous):
        super().__init__()
        self.team_embedding = nn.Embedding(num_teams, TEAM_EMBED_DIM)
        input_dim = 2 * TEAM_EMBED_DIM + n_continuous
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, EMBED_DIM),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(EMBED_DIM, 3)

    def embed(self, home_id, away_id, continuous):
        team_vec = torch.cat([self.team_embedding(home_id), self.team_embedding(away_id)], dim=1)
        return self.backbone(torch.cat([team_vec, continuous], dim=1))

    def forward(self, home_id, away_id, continuous):
        return self.classifier(self.embed(home_id, away_id, continuous))


def make_tensors(df, mean, std):
    home_id = torch.tensor(df['home_team_id'].values, dtype=torch.long)
    away_id = torch.tensor(df['away_team_id'].values, dtype=torch.long)
    continuous = torch.tensor(((df[CONTINUOUS_COLUMNS] - mean) / std).values, dtype=torch.float32)
    labels = torch.tensor(df['result'].map(RESULT_TO_LABEL).values, dtype=torch.long)
    return home_id, away_id, continuous, labels


def train_and_evaluate_mlp(df, num_teams, random_state=RANDOM_STATE):
    """Train the tower's own head on the chronological split and evaluate
    it, exactly as main() used to inline. random_state reseeds weight
    init, dropout, and the DataLoader's shuffle order, so callers can
    average metrics over several runs the same way modeling.py's XGBoost
    baseline does via its own random_state parameter (see
    tabular_tower_significance.py).

    Returns (model, mean, std, metrics) — mean/std are the fit-split
    standardization stats, needed by callers that go on to export E_tab.
    """
    torch.manual_seed(random_state)

    split_idx = int(len(df) * (1 - TEST_FRACTION))
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    val_split_idx = int(len(train_df) * (1 - VAL_FRACTION_OF_TRAIN))
    fit_df, val_df = train_df.iloc[:val_split_idx], train_df.iloc[val_split_idx:]

    # Standardize using *fit*-split statistics only — same anti-leakage
    # discipline as the chronological split itself. Trees don't care
    # about feature scale; an MLP's gradient updates do.
    mean = fit_df[CONTINUOUS_COLUMNS].mean()
    std = fit_df[CONTINUOUS_COLUMNS].std().replace(0, 1.0)

    fit_tensors = make_tensors(fit_df, mean, std)
    val_tensors = make_tensors(val_df, mean, std)
    test_tensors = make_tensors(test_df, mean, std)

    train_loader = DataLoader(TensorDataset(*fit_tensors), batch_size=BATCH_SIZE, shuffle=True)

    model = TabularTower(num_teams=num_teams, n_continuous=len(CONTINUOUS_COLUMNS))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        for home_id, away_id, continuous, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(home_id, away_id, continuous), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_home, val_away, val_cont, val_labels = val_tensors
            val_loss = criterion(model(val_home, val_away, val_cont), val_labels).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_state)

    # Evaluate the tower's own classifier head — a reference point for
    # "how does a plain deep net do on this data" before any boosting,
    # which is the exact comparison the README's design rationale rests on.
    model.eval()
    with torch.no_grad():
        test_home, test_away, test_cont, test_labels = test_tensors
        test_logits = model(test_home, test_away, test_cont)
        test_pred = test_logits.argmax(dim=1)
        accuracy = (test_pred == test_labels).float().mean().item()
        log_loss = criterion(test_logits, test_labels).item()

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        test_labels.numpy(), test_pred.numpy(), average='macro', zero_division=0
    )
    _, recall_per_class, _, _ = precision_recall_fscore_support(
        test_labels.numpy(), test_pred.numpy(), labels=[0, 1, 2], zero_division=0
    )

    metrics = {
        'accuracy': accuracy,
        'log_loss': log_loss,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'recall_per_class': dict(zip('HDA', recall_per_class)),
    }
    return model, mean, std, metrics


def main():
    df = load_features()
    num_teams = int(pd.concat([df['home_team_id'], df['away_team_id']]).max()) + 1

    model, mean, std, metrics = train_and_evaluate_mlp(df, num_teams)

    print(f'\nTabularTower (MLP head) test accuracy: {metrics["accuracy"]:.4f}, '
          f'log loss: {metrics["log_loss"]:.4f}')
    print(f'Precision (macro): {metrics["precision_macro"]:.4f}, '
          f'recall (macro): {metrics["recall_macro"]:.4f}, F1 (macro): {metrics["f1_macro"]:.4f}')
    print(f'Recall per class (H, D, A): {metrics["recall_per_class"]}')

    # Extract E_tab for every match in the dataset (train+test) — the
    # artifact the eventual fusion step consumes, so it covers the full
    # dataset rather than just the held-out test split.
    all_home, all_away, all_cont, _ = make_tensors(df, mean, std)
    with torch.no_grad():
        e_tab = model.embed(all_home, all_away, all_cont).numpy()

    embedding_cols = [f'e_tab_{i}' for i in range(EMBED_DIM)]
    embeddings_df = pd.concat([
        df[['id', 'date', 'home_team', 'away_team', 'result']].reset_index(drop=True),
        pd.DataFrame(e_tab, columns=embedding_cols),
    ], axis=1)

    output_path = Path('data/processed/tabular_embeddings.csv')
    embeddings_df.to_csv(output_path, index=False)
    print(f'Saved {len(embeddings_df)} E_tab embeddings ({EMBED_DIM}-dim) to {output_path}')

    torch.save(model.state_dict(), 'data/processed/tabular_tower_weights.pt')


if __name__ == '__main__':
    main()
