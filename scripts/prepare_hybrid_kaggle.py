"""Stage a paired dense/hybrid study using only the saved 500-word dataset."""
import json
from pathlib import Path
from restart_kaggle import main as stage_source


def main():
    stage_source()
    root=Path(__file__).resolve().parents[1]
    notebook=json.loads((root/'deploy/restart/financebench.ipynb').read_text())
    notebook['cells'][0]['source']=['# Dense vs hybrid: 500 words, BGE, corpus\n\n150 paired questions; dense-only control versus dense + BM25 + equal-weight RRF. Two T4 workers. Both use the same 30-candidate BGE budget and up to six generation chunks. No gold-based search filtering. Answers exported for direct Codex review afterward.\n']
    source=''.join(notebook['cells'][1]['source']).replace('assert len(bundles) == 2','assert len(bundles) == 1').replace('assert seen == {250, 500}','assert seen == {500}')
    baseline=json.loads((root/'deploy/v5-results/financebench-local-rag/artifacts/two_gpu/evaluation/summary.json').read_text())['variants']['words500_corpus_bgeon']
    baseline['codex_correctness']=.40
    source+='\nPath("artifacts/historical-v5-baseline.json").write_text('+repr(json.dumps(baseline,indent=2))+')\n'
    notebook['cells'][1]['source']=source.splitlines(keepends=True)
    notebook['cells'][6]['source']=['## Smoke check\n\nTwo questions traverse both retrieval methods, one per T4. Dense and hybrid outputs are checkpointed separately.\n']
    notebook['cells'][7]['source']=['run_parallel("--hybrid-study", "--limit", "2", "--artifacts", "artifacts/hybrid_smoke")\n']
    notebook['cells'][8]['source']=['## Paired full evaluation\n\n150 questions × two methods = 300 generation attempts. Method order is randomized per question. Fresh dense control permits a fair latency comparison under the same concurrent GPU load. Historical version-5 metrics remain separately labeled. Original local judge is omitted; answers and gold/evidence are exported for direct Codex review. Retrieval checkpoints survive generation failures.\n']
    notebook['cells'][9]['source']=['run_parallel("--hybrid-study", "--artifacts", "artifacts/hybrid_study")\n']
    notebook['cells'][10]['source']=['from IPython.display import Markdown, display\ndisplay(Markdown(Path("artifacts/hybrid_study/evaluation/report.md").read_text()))\n']
    destination=root/'deploy/hybrid';destination.mkdir(exist_ok=True)
    for i,c in enumerate(notebook['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell {i}','exec')
    (destination/'financebench.ipynb').write_text(json.dumps(notebook,indent=2)+'\n')
    metadata=json.loads((root/'deploy/restart/kernel-metadata.json').read_text())
    metadata.update(id='lhgbao/financebench-hybrid-500-bge',title='FinanceBench Hybrid 500 BGE',
                    dataset_sources=['lhgbao/financebench-qwen3-index-500-words'])
    (destination/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Prepared paired 500-word corpus BGE study:',destination)


if __name__=='__main__':main()
