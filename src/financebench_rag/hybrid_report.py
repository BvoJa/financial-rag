"""Report retrieval and generation measurements; leave answer quality for Codex review."""

import csv
import statistics
from pathlib import Path

from .common import read_json,write_json
from .report import percentile


def report(directory):
    directory=Path(directory);manifest=read_json(directory/'manifest.json');n=manifest['question_count'];summaries={}
    for variant in manifest['settings']['variant_names']:
        rows=[read_json(p) for p in sorted((directory/'rows'/variant).glob('*.json'))]
        ids=[r['question_id'] for r in rows]
        if len(set(ids))!=len(ids) or set(ids)-set(manifest['question_ids']):raise ValueError('Invalid study IDs')
        predicted=[r for r in rows if r.get('status')=='complete']
        result={'expected':n,'complete':len(predicted),'errors':sum(r.get('status')=='error' for r in rows),'missing':n-len(rows)}
        for key in sorted(set().union(*(r.get('retrieval',{}).keys() for r in rows))):
            result[key]=sum(r.get('retrieval',{}).get(key,0) for r in rows)/n
        for key in ('dense_retrieval_s','bm25_s','rrf_s','rerank_s','retrieval_s','generation_s','end_to_end_s'):
            values=[r['timings'][key] for r in predicted]
            result[key+'/mean']=statistics.mean(values) if values else None
            result[key+'/p50']=percentile(values,.5);result[key+'/p95']=percentile(values,.95)
        resources=[r['resources'] for r in rows if 'resources' in r]
        result['peak_worker_rss_bytes']=max((r['peak_process_tree_rss_bytes'] for r in resources),default=None)
        result['peak_device_vram_bytes']={g:max((r['peak_device_vram_bytes'].get(g,0) for r in resources),default=0) for g in ('0','1')}
        result['resource_errors']=sum(bool(r['gpu_error'] or r['rss_error'] or not r['ollama_included']) for r in resources)
        summaries[variant]=result
    summary={'complete':all(s['complete']==n and not s['resource_errors'] for s in summaries.values()),
             'attempts_complete':all(s['missing']==0 and s['complete']+s['errors']==n and not s['resource_errors'] for s in summaries.values()),
             'question_count':n,'variants':summaries,'answer_quality':'Pending direct Codex assessment; no automatic correctness fabricated'}
    write_json(directory/'summary.json',summary)
    columns=sorted(set().union(*(s.keys() for s in summaries.values())))
    with (directory/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['variant',*columns]);writer.writeheader()
        for v,s in summaries.items():writer.writerow({'variant':v,**s})
    lines=['# Dense versus hybrid: 500 words, BGE, corpus','',f'Questions per method: {n}. Complete: {summary["complete"]}. Answer quality pending Codex review.','',
           '| Method | Generated | Candidate Hit@30 | Post-BGE Hit@6 | Hit@10 | Evidence R@10 | MRR@10 | Mean E2E s |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for v,s in summaries.items():
        vals=[s.get(k,0) for k in ('candidate_hit@30','post_bge_hit@6','hit@10','evidence_recall@10','mrr@10')]
        latency=s['end_to_end_s/mean'];lat='n/a' if latency is None else f'{latency:.3f}'
        lines.append(f'| {v} | {s["complete"]}/{n} | '+' | '.join(f'{x:.4f}' for x in vals)+f' | {lat} |')
    lines+=['','Missing/error retrieval rows score zero over the full denominator. Saved retrieval survives generation errors. Query timings exclude offline BM25 construction, setup and grading. Both methods use 30 BGE candidates and up to six generation chunks. Paired questions and randomized method order reduce systematic cache/order bias. Historical version-5 results remain separate.']
    (directory/'report.md').write_text('\n'.join(lines)+'\n')
    return summary
