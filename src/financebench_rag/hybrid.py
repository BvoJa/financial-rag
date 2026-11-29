"""BM25 and equal-weight reciprocal-rank fusion over the same saved dense chunks."""

import re
import unicodedata
from collections import defaultdict

RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75


def lexical_tokens(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    return re.findall(r'\w+(?:\.\d+)?', text)


def reciprocal_rank_fusion(rankings, k=30, constant=RRF_K):
    if k < 1 or constant < 0:
        raise ValueError('Invalid RRF settings')
    scores, documents = defaultdict(float), {}
    for ranking in rankings:
        seen = set()
        for rank, document in enumerate(ranking, 1):
            identifier = document.metadata['chunk_id']
            if identifier in seen:
                continue
            seen.add(identifier)
            scores[identifier] += 1.0 / (constant + rank)
            if identifier in documents:
                prior = documents[identifier]
                if prior.page_content != document.page_content:
                    raise ValueError('Conflicting text for one chunk ID')
                document = document.model_copy(update={'metadata': {**prior.metadata, **document.metadata}})
            documents[identifier] = document
    order = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:k]
    return [documents[i].model_copy(update={'metadata': {**documents[i].metadata, 'rrf_score': scores[i]}}) for i in order]


class BM25Search:
    def __init__(self, documents):
        from rank_bm25 import BM25Okapi
        self.documents = sorted(documents, key=lambda d: d.metadata['chunk_id'])
        if not self.documents or len({d.metadata['chunk_id'] for d in self.documents}) != len(self.documents):
            raise ValueError('BM25 requires nonempty unique chunks')
        self.index = BM25Okapi([lexical_tokens(d.page_content) for d in self.documents], k1=BM25_K1, b=BM25_B)

    def __call__(self, query, k=30):
        import numpy as np
        scores = self.index.get_scores(lexical_tokens(query))
        order = np.argsort(-scores, kind='stable')[:k]
        return [self.documents[int(i)].model_copy(update={'metadata': {
            **self.documents[int(i)].metadata, 'bm25_score': float(scores[i]), 'bm25_rank': rank}})
            for rank, i in enumerate(order, 1) if scores[i] > 0]
