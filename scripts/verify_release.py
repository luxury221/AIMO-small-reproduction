"""Verify a prepared Small-only export without importing inference modules."""
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent


def main():
    manifest = json.loads((ROOT / 'release-manifest.json').read_bytes())
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
              and '.git' not in p.relative_to(ROOT).parts and '__pycache__' not in p.relative_to(ROOT).parts
              and p.name != 'release-manifest.json'}
    assert actual == {row['path'] for row in manifest['files']}, 'Unexpected or missing release file'
    for item in manifest['files']:
        path = ROOT / item['path']
        assert path.is_file() and path.stat().st_size == item['bytes'], item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['path']
        assert path.suffix not in {'.parquet', '.safetensors', '.bin', '.pt', '.pth', '.pem', '.key'}
        assert '.git' not in path.relative_to(ROOT).parts
        if path.name.endswith('.json.in'):
            assert not re.search(rb'"(?:is_robust|label)"\s*:\s*(?:true|false|0|1)\b', path.read_bytes())
    inputs = json.loads((ROOT / 'reproduction/materialization-manifest.json').read_bytes())
    for name, expected in inputs['frozen_small_archives'].items():
        path = ROOT / 'reproduction/frozen-inference' / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        with ZipFile(path) as archive:
            assert archive.testzip() is None
            assert 'main_extension.py' not in archive.namelist()
            assert not any(name.endswith(('.safetensors', '.bin', '.pt', '.pth')) for name in archive.namelist())
    print(json.dumps({'status': 'PASS_PREPARED_SMALL_EXPORT', 'files': len(manifest['files']),
                      'raw_source_labels_included': False, 'model_calls': 0,
                      'public_visibility_verified_by_this_script': False}))


if __name__ == '__main__':
    main()
