"""Restore cached inputs from public source labels under their upstream terms."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent.parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch_parquet(dataset, revision, digest, directory):
    tree = f'https://huggingface.co/api/datasets/{dataset}/tree/{revision}/data'
    with urllib.request.urlopen(tree, timeout=30) as response:
        files = json.load(response)
    paths = [entry['path'] for entry in files if entry.get('type') == 'file' and entry['path'].endswith('.parquet')]
    if len(paths) != 1:
        raise ValueError('Expected one pinned Parquet; supply verified local files otherwise.')
    remote_path = urllib.parse.quote(paths[0], safe='/')
    url = f'https://huggingface.co/datasets/{dataset}/resolve/{revision}/{remote_path}'
    with urllib.request.urlopen(url, timeout=30) as response:
        raw = response.read(64 * 1024 * 1024 + 1)
    if len(raw) > 64 * 1024 * 1024 or sha(raw) != digest:
        raise ValueError('Upstream Parquet differs from the pinned file; no input was materialized.')
    output = directory / (digest + '.parquet')
    output.write_bytes(raw)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New staging directory outside this repository')
    parser.add_argument('--parquet-82', type=Path)
    parser.add_argument('--parquet-94', type=Path)
    parser.add_argument('--download', action='store_true', help='Fetch pinned public sources under their upstream terms')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(HERE):
        raise ValueError('Choose a new staging directory outside the repository.')
    if not args.download and (args.parquet_82 is None or args.parquet_94 is None):
        raise ValueError('Supply both pinned Parquet files, or explicitly request --download.')
    manifest = json.loads((HERE / 'reproduction/materialization-manifest.json').read_bytes())
    for spec in manifest['inputs']:
        path = PurePosixPath(spec['template'])
        assert not path.is_absolute() and '..' not in path.parts
        assert sha((HERE / 'reproduction' / path).read_bytes()) == spec['template_sha256']
    for name, digest in manifest['frozen_small_archives'].items():
        assert sha((HERE / 'reproduction/frozen-inference' / name).read_bytes()) == digest
    supplied = {}
    for path in [args.parquet_82, args.parquet_94]:
        if path is not None:
            supplied[sha(path.read_bytes())] = path
    import pyarrow.parquet as pq
    # Read source labels only after the immutable file identity has matched.
    required = {row['parquet_sha256']: row['revision'] for spec in manifest['inputs'] for row in spec['source_rows']}
    output.mkdir(parents=True, exist_ok=False)
    downloads = output / 'upstream-downloads'
    if args.download:
        downloads.mkdir()
    source_rows = {}
    for digest, revision in required.items():
        path = supplied.get(digest)
        if path is None:
            if not args.download:
                raise ValueError('A required pinned Parquet was not supplied; refusing a newer or different file.')
            path = fetch_parquet(manifest['dataset'], revision, digest, downloads)
        assert sha(path.read_bytes()) == digest
        source_rows[digest] = pq.read_table(path).to_pylist()
    shutil.copytree(HERE / 'reproduction', output, dirs_exist_ok=True)
    restored = []
    for spec in manifest['inputs']:
        template = (HERE / 'reproduction' / spec['template']).read_bytes()
        for index, link in enumerate(spec['source_rows']):
            row = source_rows[link['parquet_sha256']][link['zero_based_source_row']]
            assert row['model_id'] == link['model_id']
            assert sha(row['problem'].encode()) == link['problem_sha256']
            if type(row['is_robust']) is not bool:
                raise ValueError('A source row has no explicit organizer label.')
            token = (str(int(row['is_robust'])) if spec['label_representation'] == 'integer'
                     else ('true' if row['is_robust'] else 'false')).encode('ascii')
            marker = f'__UPSTREAM_LABEL_{index:04d}__'.encode('ascii')
            assert template.count(marker) == 1
            template = template.replace(marker, token)
        if re.search(rb'__UPSTREAM_LABEL_\d+__', template) or sha(template) != spec['expected_output_sha256']:
            raise ValueError('Hydrated input did not recover the original cached matrix.')
        destination = output / spec['output']
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(template)
        restored.append({'path': spec['output'], 'sha256': sha(template), 'records': spec['records']})
    receipt = {'status': 'PASS_PINNED_SOURCE_HYDRATION', 'restored_inputs': restored,
               'source_labels_downloaded_or_read_by_user': True, 'model_calls': 0,
               'upstream_terms_apply_to_materialized_inputs': True}
    (output / 'materialization-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': receipt['status'], 'inputs': len(restored), 'output': str(output)}))


if __name__ == '__main__':
    main()
