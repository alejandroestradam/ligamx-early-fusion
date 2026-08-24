"""PyTorch Text Tower (Tower 2 of the two-tower architecture).

Wraps RoBERTuito (pysentimiento/robertuito-sentiment-analysis) as a
frozen encoder: loads the pretrained weights via AutoModel rather than
AutoModelForSequenceClassification, so the sentiment classification head
is never loaded in the first place, and exposes the last hidden state of
the [CLS] token as a 768-dimensional embedding. When a match's pre-match
window contains multiple documents, their individual embeddings are
mean-pooled into a single vector (paper.tex, Section III-D).

Unlike the tabular tower, RoBERTuito is not trained here: it arrives
already trained (transfer learning per Pan & Yang), so this module has
no dependency on the Liga MX text corpus and can be exercised on any
Spanish text today. Wiring it to real per-match text is a separate,
later step once the extraction pipeline lands.
"""

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = 'pysentimiento/robertuito-sentiment-analysis'
EMBED_DIM = 768  # E_text dimensionality, fixed by RoBERTuito's hidden size
MAX_TOKENS = 128


class TextTower:
    """Frozen RoBERTuito encoder -> E_text."""

    def __init__(self, device=None):
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def embed_document(self, text):
        """Single document -> its [CLS] embedding, shape (768,)."""
        inputs = self.tokenizer(
            text, return_tensors='pt', truncation=True, max_length=MAX_TOKENS,
        ).to(self.device)
        outputs = self.model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.squeeze(0).cpu()

    def embed_match(self, documents, weights=None):
        """Pool a match's pre-match documents into one E_text vector.

        A match with no documents in its 48h window (cold start on the
        text side) gets a zero vector -- a placeholder pending the
        sparse-text strategy decision (see meeting brief, open question 3).

        weights, if given (one non-negative float per document, e.g. an
        engagement-derived score), turns this into a weighted average
        instead of a plain mean -- so a tweet many people actually saw
        counts more than one random low-engagement reply. Default (None)
        is unweighted mean-pooling, unchanged from before.
        """
        if not documents:
            return torch.zeros(EMBED_DIM)
        embeddings = torch.stack([self.embed_document(doc) for doc in documents])
        if weights is None:
            return embeddings.mean(dim=0)
        w = torch.tensor(weights, dtype=embeddings.dtype).unsqueeze(1)
        return (embeddings * w).sum(dim=0) / w.sum()


def main():
    """Smoke test: no Liga MX text data required, just confirms the
    tower loads, discards the sentiment head, and produces correctly
    shaped embeddings, including the zero-document cold-start case.
    """
    print(f'Loading {MODEL_NAME} as a frozen encoder (AutoModel, no classification head)...')
    tower = TextTower()
    print(f'Loaded on device: {tower.device}\n')

    sample_docs_multi = [
        'El América llega con bajas importantes de cara al partido de este fin de semana.',
        'Álvarez habló en conferencia sobre la confianza del equipo tras la última victoria.',
    ]
    sample_docs_single = ['Las Águilas buscan reafirmarse como líderes del torneo.']

    e_multi = tower.embed_match(sample_docs_multi)
    e_single = tower.embed_match(sample_docs_single)
    e_empty = tower.embed_match([])

    print(f'E_text (2 docs, mean-pooled):  shape={tuple(e_multi.shape)}')
    print(f'E_text (1 doc):                shape={tuple(e_single.shape)}')
    print(f'E_text (0 docs, cold start):   shape={tuple(e_empty.shape)}, all zero = {bool((e_empty == 0).all())}')
    print(f'\nSample values (first 5 dims of the 2-doc case): {e_multi[:5].tolist()}')

    # Mean-pooling sanity check: pooling one doc with itself twice should
    # equal that doc's own embedding, since the average of two identical
    # vectors is the vector itself.
    e_doubled = tower.embed_match(sample_docs_single * 2)
    matches = torch.allclose(e_single, e_doubled, atol=1e-6)
    print(f'\nMean-pool sanity check (1 doc vs. that doc repeated twice): {"OK" if matches else "MISMATCH"}')


if __name__ == '__main__':
    main()
