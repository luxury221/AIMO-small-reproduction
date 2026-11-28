"""Build the Small Models submission ZIP from its explicit source manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output', type=Path, default=root / 'artifacts' / 'aimo-small.zip',
        help='ZIP destination (relative paths use the current directory).',
    )
    args = parser.parse_args()
    manifest = json.loads((root / 'source-manifest.json').read_text(encoding='utf-8'))
    source = root / manifest['source_directory']
    files = manifest['files']
    if not {'solution.py', 'small.txt', 'model.json', 'fallback-model.json'} <= files.keys():
        raise SystemExit('The manifest is missing a required Small Models file.')

    payloads = {}
    for relative, expected in sorted(files.items()):
        path = (source / relative).resolve()
        if not path.is_relative_to(source.resolve()):
            raise SystemExit('Manifest path escapes the source directory: ' + relative)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit('Source hash mismatch: ' + relative)
        payloads[relative] = data

    output = args.output.resolve()
    if output.is_relative_to(source.resolve()):
        raise SystemExit('Write build artifacts outside the source directory.')
    if output in {
        (root / 'source-manifest.json').resolve(), Path(__file__).resolve(),
    }:
        raise SystemExit('The output would overwrite a build input.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, data in payloads.items():
            # Fixed metadata makes repeat builds reproducible in the same runtime.
            info = ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=9)
    print(f'Built {output} ({len(payloads)} files)')
    print('SHA256 ' + hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
