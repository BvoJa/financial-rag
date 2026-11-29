"""Paired 500-word corpus BGE study: dense versus dense+BM25+RRF; judge answers after export."""

import argparse
import random
import sys
import time
from pathlib import Path

from langchain_core.runnables import RunnableLambda

from .common import file_hash, read_json, write_json
from .data import verify_data
from .evaluate import code_fingerprint, preflight, serialize_docs
from .hybrid import BM25Search, BM25_B, BM25_K1, RRF_K, reciprocal_rank_fusion
from .index import open_index
from .metrics import retrieval_metrics
from .parsing import WordTextSplitter, parse
from .pipeline import Answer, build_answer_prompt, resolve_citations
from .resources import ResourceMonitor
from .runtime import NUM_CTX, NUM_PREDICT
from .sharding import partition_questions

VARIANTS = ['words500_corpus_bgeon_dense', 'words500_corpus_bgeon_hybrid']


def page_hit(evidence, documents, k):
    gold = {(e['doc_name'], e['evidence_page_num']) for e in evidence}
    return float(any((d['metadata']['doc_id'], d['metadata']['page_index']) in gold for d in documents[:k]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    questions, corpus = verify_data(args.data)
    questions = sorted(questions, key=lambda q: q['financebench_id'])
    random.Random(42).shuffle(questions)
    if args.limit is not None:
        if not 1 <= args.limit <= 150:
            raise ValueError('Invalid question limit')
        questions = questions[:args.limit]
    selected = partition_questions(questions, args.shard_index, args.shard_count)
    pages = parse(args.data)
    model, ranker, pid, warmed = preflight(args.artifacts)
    store, index = open_index(args.data, args.artifacts, 500, pages, warmed['identity'], require_existing=True)
    chunks = WordTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(pages)
    start = time.perf_counter()
    sparse = BM25Search(chunks)
    bm25_build_s = time.perf_counter() - start
    stage = args.artifacts / ('smoke' if args.limit else 'evaluation')
    manifest = {'code_sha256': code_fingerprint(), 'dataset_manifest_sha256': file_hash(args.data/'manifest.json'),
                'pages_sha256': file_hash(args.data/'pages.jsonl'), 'index': index,
                'model_identity': warmed['identity'], 'reranker': warmed['reranker'],
                'settings': {'variant_names': VARIANTS, 'sizes': [500], 'scopes': ['corpus'], 'rerank': [True],
                             'dense_k': 30, 'bm25_k': 30, 'candidate_k': 30, 'context_k': 6,
                             'rrf_k': RRF_K, 'rrf_weights': [1, 1], 'bm25_k1': BM25_K1, 'bm25_b': BM25_B,
                             'tokenizer': 'NFKC casefold unicode words, decimal preservation, thousands comma removal; no stemming/stopwords',
                             'seed': 42, 'num_ctx': NUM_CTX, 'num_predict': NUM_PREDICT, 'limit': args.limit},
                'question_count': len(selected), 'question_ids': [q['financebench_id'] for _, q in selected],
                'shard': {'index': args.shard_index, 'count': args.shard_count},
                'corpus_document_count': len(corpus['documents']), 'hardware': warmed['hardware'], 'python': sys.version,
                'environment_sha256': file_hash(Path('artifacts/environment.freeze.txt')),
                'grading': 'Export for direct Codex judgment after generation; no local Qwen numerical judge'}
    path = stage/'manifest.json'
    if path.exists() and read_json(path) != manifest:
        raise ValueError('Study provenance changed; use fresh artifacts')
    write_json(path, manifest)
    write_json(stage/'bm25-build.json', {'seconds': bm25_build_s, 'chunks': len(chunks)})
    for local_index, (global_index, question) in enumerate(selected, 1):
        order = VARIANTS.copy(); random.Random(42+global_index).shuffle(order)
        for variant in order:
            path = stage/'rows'/variant/(question['financebench_id']+'.json')
            row = read_json(path) if path.exists() else {'question_id': question['financebench_id'], 'variant': variant,
                   'question': question['question'], 'gold_answer': question['answer'], 'evidence': question['evidence']}
            if row.get('status') == 'complete':
                continue
            with ResourceMonitor(pid) as monitor:
                started = time.perf_counter()
                try:
                    dense_chain = store.as_retriever(search_type='similarity', search_kwargs={'k':30}) | RunnableLambda(
                        lambda docs: [d.model_copy(update={'metadata': {**d.metadata, 'dense_rank': i}}) for i,d in enumerate(docs,1)])
                    dense = dense_chain.invoke(question['question'])
                    dense_s = time.perf_counter()-started
                    lexical_start = time.perf_counter()
                    bm25 = RunnableLambda(sparse).invoke(question['question']) if variant.endswith('hybrid') else []
                    bm25_s = time.perf_counter()-lexical_start if variant.endswith('hybrid') else 0.0
                    fusion_start = time.perf_counter()
                    candidates = reciprocal_rank_fusion([dense,bm25]) if variant.endswith('hybrid') else dense
                    fusion_s = time.perf_counter()-fusion_start if variant.endswith('hybrid') else 0.0
                    rerank_start = time.perf_counter()
                    ranked = RunnableLambda(lambda docs:ranker(question['question'],docs)).invoke(candidates)
                    rerank_s = time.perf_counter()-rerank_start
                    row.update(dense=serialize_docs(dense), bm25=serialize_docs(bm25), candidates=serialize_docs(candidates), ranked=serialize_docs(ranked))
                    row['retrieval'] = {**retrieval_metrics(question['evidence'],row['ranked']),
                                        'candidate_hit@30':page_hit(question['evidence'],row['candidates'],30),
                                        'post_bge_hit@6':page_hit(question['evidence'],row['ranked'],6)}
                    row['dense_retrieval'] = retrieval_metrics(question['evidence'],row['dense'])
                    timings={'dense_retrieval_s':dense_s,'bm25_s':bm25_s,'rrf_s':fusion_s,'rerank_s':rerank_s,
                             'retrieval_s':dense_s+bm25_s+fusion_s+rerank_s}
                    row.update(status='retrieved',timings=timings)
                    write_json(path,row)
                    answer_started=time.perf_counter()
                    prompt,context=build_answer_prompt(model,question['question'],ranked)
                    row.update(context=serialize_docs(context),prompt=prompt.to_string())
                    generation_start=time.perf_counter()
                    answer,metadata=model.invoke(prompt,Answer)
                    row.update(answer=answer.model_dump(),citations=resolve_citations(answer.answer,context),response_metadata=metadata)
                    timings.update(generation_s=time.perf_counter()-generation_start,end_to_end_s=timings['retrieval_s']+time.perf_counter()-answer_started)
                    row.update(status='complete');row.pop('error',None)
                except Exception as exc:
                    row.update(status='error',error=f'{type(exc).__name__}: {exc}')
            row['resources']=monitor.result();write_json(path,row)
            print(f'{local_index}/{len(selected)} {variant}: {row["status"]}',flush=True)
    # Prediction failures remain explicit; they must not prevent merging preserved retrieval outputs.
    print('Shard attempts finished; merge reports include failures.',flush=True)


if __name__=='__main__':
    main()
