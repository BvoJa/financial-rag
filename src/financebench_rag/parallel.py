"""Run two isolated Ollama/evaluation workers, one on each Kaggle T4."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import prepare_worker_indices, read_json, write_json
from .sharding import merge_shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--indices', type=Path, default=Path('artifacts/indices'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/two_gpu'))
    parser.add_argument('--limit', type=int, help='Paired smoke/subset run, never labeled a full benchmark')
    parser.add_argument('--hybrid-study', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and not 2 <= args.limit <= 150:
        parser.error('--limit must be in [2, 150] for two nonempty shards')
    hardware = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                              check=True, capture_output=True, text=True).stdout.splitlines()
    if len(hardware) != 2 or not all('T4' in name for name in hardware):
        raise ValueError('Select Kaggle GPU T4 x2; exactly two T4s required')
    data, indices, artifacts = args.data.resolve(), args.indices.resolve(), args.artifacts.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    for words in ((500,) if args.hybrid_study else (250, 500)):
        if not any(read_json(p)['specification']['chunk_words'] == words for p in indices.glob('*/complete.json')):
            raise ValueError(f'Missing saved {words}-word index; refusing to re-embed')
    workers, logs = [], []
    stage = 'smoke' if args.limit else 'evaluation'
    started = time.perf_counter()
    try:
        for index in range(2):
            root = artifacts / f'worker{index}'
            root.mkdir(exist_ok=True)
            prepare_worker_indices(indices, indices.parent / 'worker-indices' / f'worker{index}',
                                   root / 'indices')
            print(f'Disk free after worker {index} index setup: {shutil.disk_usage(artifacts).free / 2**30:.2f} GiB', flush=True)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(index),
                   'OLLAMA_HOST': f'127.0.0.1:{11434 + index}',
                   'OLLAMA_URL': f'http://127.0.0.1:{11434 + index}',
                   'BGE_CACHE': str(indices.parent / 'bge-cache'),
                   'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                   'RAG_CPU_THREADS': '2'}
            subprocess.run(['bash', 'scripts/start_ollama.sh', str(root)], env=env, check=True)
            command = [sys.executable, '-u', '-m', 'financebench_rag.cli', '--data', str(data),
                       '--artifacts', str(root), 'run', '--require-existing-indices',
                       '--shard-index', str(index), '--shard-count', '2']
            if args.hybrid_study:
                command = [sys.executable, '-u', '-m', 'financebench_rag.hybrid_study', '--data', str(data),
                           '--artifacts', str(root), '--shard-index', str(index), '--shard-count', '2']
            if args.limit:
                command.extend(['--limit', str(args.limit)])
            log = (root / 'worker.log').open('a')
            logs.append(log)
            workers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            print(f'Worker {index}: GPU {index}, Ollama port {11434 + index}; log {root / "worker.log"}', flush=True)
        while any(worker.poll() is None for worker in workers):
            counts = [len(list((artifacts / f'worker{i}' / stage / 'rows').glob('*/*.json'))) for i in range(2)]
            print(f'Checkpoint counts: GPU0={counts[0]}, GPU1={counts[1]}', flush=True)
            time.sleep(20)
        if args.hybrid_study:
            from .hybrid_report import report
        else:
            from .report import report
        merge_shards([artifacts / f'worker{i}' / stage for i in range(2)], artifacts / stage)
        summary = report(artifacts / stage)
        wall_s = time.perf_counter() - started
        write_json(artifacts / stage / 'parallel-execution.json',
                   {'workers': 2, 'exit_codes': [w.returncode for w in workers],
                    'wall_s_including_server_start_and_model_warmup': wall_s,
                    'note': 'Per-query latency excludes grading; speedup requires a comparable one-worker baseline.'})
        print(json.dumps({'complete': summary['complete'], 'report': str(artifacts / stage / 'report.md')}), flush=True)
        finished = summary.get('attempts_complete', False) if args.hybrid_study else summary['complete']
        if any(w.returncode for w in workers) or not finished:
            raise RuntimeError('Partial results saved; inspect worker logs and merged report')
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        for log in logs:
            log.close()
        for index in range(2):
            pid_path = artifacts / f'worker{index}' / 'ollama.pid'
            if pid_path.exists():
                import psutil
                try:
                    server = psutil.Process(int(pid_path.read_text()))
                    if 'ollama' in Path(server.cmdline()[0]).name and 'serve' in server.cmdline():
                        processes = [*server.children(recursive=True), server]
                        for process in processes:
                            try:
                                process.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        _, alive = psutil.wait_procs(processes, timeout=5)
                        for process in alive:
                            process.kill()
                except psutil.NoSuchProcess:
                    pass


if __name__ == '__main__':
    main()
