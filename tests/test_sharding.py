"""CPU-only regression checks for partitions, provenance, merge, and worker isolation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from financebench_rag.common import read_json, write_json
from financebench_rag.sharding import merge_shards, partition_questions


class ShardingTests(unittest.TestCase):
    def test_ollama_parameter_order_is_not_model_provenance(self):
        from financebench_rag.common import canonical_model_show
        a = {"parameters": "temperature 1\ntop_p 0.95", "modelfile": "TEMPLATE {{ .Prompt }}\nPARAMETER temperature 1\nPARAMETER top_p 0.95\n"}
        b = {"parameters": "top_p 0.95\ntemperature 1", "modelfile": "TEMPLATE {{ .Prompt }}\nPARAMETER top_p 0.95\nPARAMETER temperature 1\n"}
        self.assertEqual(canonical_model_show(a), canonical_model_show(b))
        self.assertNotEqual(canonical_model_show(a), canonical_model_show({**b, "parameters": "top_p 0.90\ntemperature 1"}))
        self.assertNotEqual(canonical_model_show(a), canonical_model_show({**b, "modelfile": b["modelfile"].replace(".Prompt", ".System")}))

    def test_worker_indices_reused_without_sharing_writable_databases(self):
        from financebench_rag.common import prepare_worker_indices
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'source'
            write_json(source / 'fingerprint/complete.json', {'chunks': 1})
            (source / 'fingerprint/chroma.sqlite3').write_bytes(b'original')
            for worker in range(2):
                cache = root / 'cache' / str(worker)
                prepare_worker_indices(source, cache, root / 'smoke' / str(worker))
                prepare_worker_indices(source, cache, root / 'full' / str(worker))
                self.assertEqual((root / 'smoke' / str(worker)).resolve(), (root / 'full' / str(worker)).resolve())
            (root / 'cache/0/fingerprint/chroma.sqlite3').write_bytes(b'worker0')
            self.assertEqual((root / 'cache/1/fingerprint/chroma.sqlite3').read_bytes(), b'original')
            self.assertEqual((source / 'fingerprint/chroma.sqlite3').read_bytes(), b'original')
            write_json(root / 'cache/0/fingerprint/complete.json', {'chunks': 2})
            with self.assertRaisesRegex(ValueError, 'differs'):
                prepare_worker_indices(source, root / 'cache/0', root / 'other')

    def test_partition_covers_150_once_and_retains_global_order(self):
        questions = list(range(150))
        a, b = (partition_questions(questions, i, 2) for i in range(2))
        self.assertEqual((len(a), len(b)), (75, 75))
        self.assertEqual(sorted(a + b), list(enumerate(questions, 1)))
        self.assertFalse({q for _, q in a} & {q for _, q in b})
        for index, count in [(-1, 2), (2, 2), (0, 0), (1, 2)]:
            with self.assertRaises(ValueError):
                partition_questions([0], index, count)

    def fixtures(self, root):
        paths = [root / f'worker{i}' for i in range(2)]
        for i, path in enumerate(paths):
            ids = ['q0', 'q2'] if i == 0 else ['q1', 'q3']
            write_json(path / 'manifest.json', {
                'code_sha256': 'same-code', 'settings': {'sizes': [250], 'scopes': ['corpus'],
                'rerank': [False], 'reranker_model': 'BAAI/bge-reranker-v2-m3'},
                'shard': {'index': i, 'count': 2}, 'question_count': 2, 'question_ids': ids})
            for identifier in ids:
                write_json(path / 'rows/words250_corpus_bgeoff' / f'{identifier}.json',
                           {'variant': 'words250_corpus_bgeoff', 'question_id': identifier, 'status': 'error'})
        return paths

    def test_merge_preserves_errors_and_rejects_conflicting_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.fixtures(root)
            manifest = merge_shards(paths, root / 'merged')
            self.assertEqual(manifest['question_ids'], ['q0', 'q1', 'q2', 'q3'])
            self.assertEqual(manifest['question_count'], 4)
            self.assertEqual(len(list((root / 'merged/rows').glob('*/*.json'))), 4)
            merge_shards(paths, root / 'merged')
            target = root / 'merged/rows/words250_corpus_bgeoff/q0.json'
            value = read_json(target); value['status'] = 'complete'; write_json(target, value)
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                merge_shards(paths, root / 'merged')

    def test_merge_rejects_provenance_overlap_and_unassigned_rows(self):
        for corruption in ('code', 'overlap', 'unassigned', 'duplicate_shard'):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); paths = self.fixtures(root)
                manifest = read_json(paths[1] / 'manifest.json')
                if corruption == 'code': manifest['code_sha256'] = 'different'
                if corruption == 'overlap': manifest['question_ids'][0] = 'q0'
                if corruption == 'duplicate_shard': manifest['shard']['index'] = 0
                if corruption == 'unassigned':
                    write_json(paths[1] / 'rows/words250_corpus_bgeoff/rogue.json',
                               {'question_id': 'rogue', 'variant': 'words250_corpus_bgeoff'})
                write_json(paths[1] / 'manifest.json', manifest)
                with self.assertRaises(ValueError): merge_shards(paths, root / 'merged')
                self.assertFalse((root / 'merged/manifest.json').exists())

    def test_two_workers_have_distinct_gpu_ports_indices_and_shards(self):
        from financebench_rag.parallel import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for words in (250, 500):
                write_json(root / 'indices' / str(words) / 'complete.json',
                           {'specification': {'chunk_words': words}})
            worker = MagicMock(); worker.poll.return_value = 0; worker.returncode = 0
            with patch('sys.argv', ['parallel', '--data', str(root / 'data'), '--indices', str(root / 'indices'),
                                     '--artifacts', str(root / 'out')]), \
                 patch('financebench_rag.parallel.subprocess.run') as run, \
                 patch('financebench_rag.parallel.subprocess.Popen', return_value=worker) as spawn, \
                 patch('financebench_rag.parallel.merge_shards'), \
                 patch('financebench_rag.report.report', return_value={'complete': True}):
                run.return_value.stdout = 'Tesla T4\nTesla T4\n'
                main()
                self.assertEqual(spawn.call_count, 2)
                for index, call in enumerate(spawn.call_args_list):
                    command = call.args[0]; env = call.kwargs['env']
                    self.assertEqual(env['CUDA_VISIBLE_DEVICES'], str(index))
                    self.assertEqual(env['OLLAMA_URL'], f'http://127.0.0.1:{11434 + index}')
                    self.assertEqual(command[command.index('--shard-index') + 1], str(index))
                    self.assertIn('--require-existing-indices', command)
                    self.assertTrue((root / 'out' / f'worker{index}' / 'indices/250/complete.json').exists())


if __name__ == '__main__':
    unittest.main()
