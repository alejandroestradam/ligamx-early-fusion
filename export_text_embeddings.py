"""Runner: export real per-match E_text embeddings from the extracted
Twitter documents, mirroring tabular_tower.py's E_tab export.

Twitter-only, deliberately: RoBERTuito is pre-trained specifically on
Spanish social-media register (informal orthography, slang -- see
text_tower.py's docstring and paper.tex Sec. II-C/II-G). news_documents
.jsonl (ESPN/Récord/Fox Sports) is formal journalistic prose, a register
mismatch for that encoder, and only ever covered 4.0% of matches (see
coverage_report.csv) -- mixing it in adds encoding noise for negligible
coverage gain. news_documents.jsonl is left on disk (still a valid, real
corpus) but no longer feeds the text tower.

Requires the text-extraction pipeline's output (data/raw_text/
twitter_documents.jsonl) -- see README's "Interface between pipeline
stages" section for the exact schema. Scoped to the 350 Club América
matches (the only ones text was ever collected for), matching the
paper's case-study framing; a match with no documents in its 48h window
gets a zero vector via TextTower.embed_match's cold-start handling, not
dropped.
"""

from pathlib import Path

import pandas as pd

from text_extraction.config import TWITTER_DOCUMENTS_PATH
from text_extraction.matches import load_target_matches
from text_tower import EMBED_DIM, TextTower


def load_documents_by_match() -> dict:
    if not TWITTER_DOCUMENTS_PATH.exists():
        return {}
    docs = pd.read_json(TWITTER_DOCUMENTS_PATH, lines=True)
    return docs.groupby('match_id')['text'].apply(list).to_dict()


def main():
    matches = load_target_matches()
    docs_by_match = load_documents_by_match()
    total_docs = sum(len(v) for v in docs_by_match.values())

    tower = TextTower()
    print(f'Embedding on device: {tower.device}')
    print(f'{len(matches)} matches, {total_docs} documents total')

    rows = []
    for i, match in enumerate(matches.itertuples()):
        documents = docs_by_match.get(match.match_id, [])
        e_text = tower.embed_match(documents).numpy()
        rows.append(e_text)
        if (i + 1) % 25 == 0 or (i + 1) == len(matches):
            print(f'  {i + 1}/{len(matches)} matches embedded', flush=True)

    embedding_cols = [f'e_text_{i}' for i in range(EMBED_DIM)]
    embeddings_df = pd.concat([
        matches[['match_id', 'match_date', 'home_team', 'away_team', 'result']]
        .rename(columns={'match_id': 'id', 'match_date': 'date'})
        .reset_index(drop=True),
        pd.DataFrame(rows, columns=embedding_cols),
    ], axis=1)

    output_path = Path('data/processed/text_embeddings.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings_df.to_csv(output_path, index=False)

    n_with_text = sum(1 for v in docs_by_match.values() if v)
    print(f'\nSaved {len(embeddings_df)} E_text embeddings ({EMBED_DIM}-dim) to {output_path}')
    print(f'{n_with_text}/{len(matches)} matches had real text ({n_with_text / len(matches):.1%}); '
          f'rest are zero-vector cold-start.')


if __name__ == '__main__':
    main()
