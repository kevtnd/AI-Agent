"""Restore verified downstream HistData results; never treat reuse as a new test."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

LABS = ('crow_lab', 'smc_lab', 'basket_lab', 'topdown_lab', 'daily_risk_lab',
        'emmanuel_mtf_lab', 'shared_stop_lab')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(root, manifest):
    # Archive bytes are independently verified, including warmup; runtime timestamps
    # are deliberately absent. All source/spec bytes invalidate dependency changes.
    archives = []
    for item in manifest['files']:
        month = item['month'].replace('-', '')
        path = root / 'cache/histdata' / ('XAUUSD-' + month + '.zip')
        actual = digest(path)
        if actual != item['sha256_zip']:
            raise RuntimeError('Snapshot archive hash mismatch')
        archives.append((item['month'], actual))
    paths = sorted(set(root.glob('src/**/*.py')) | set(root.glob('research_specs/**/*')))
    code = {str(p.relative_to(root)): digest(p) for p in paths if p.is_file()}
    code['requirements.txt'] = digest(root / 'requirements.txt')
    identity = dict(version=1, archives=sorted(archives), source=manifest.get('source'),
                    basis=manifest.get('basis'), window=manifest['history']['window'],
                    warmup=manifest.get('warmup'), code=code, labs=LABS,
                    environment={k:v for k,v in os.environ.items()
                                 if k.startswith(('HISTDATA_', 'RESEARCH_'))})
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

def restore(cache, output, key):
    try:
        record = json.loads((cache / 'complete.json').read_text())
        files = record['files']
        if record['fingerprint'] != key or not files:
            return False
        for name, sha in files.items():
            p = Path(name)
            if p.is_absolute() or '..' in p.parts or digest(cache / 'files' / p) != sha:
                return False
        # Validate everything before copying anything.
        for name in files:
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / 'files' / name, target)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def cached_training(run, state, progress):
    """Reuse the exact report/model pair only after snapshot and file validation."""
    root = Path.cwd()
    output = root / 'output'
    manifest = json.loads((output / 'history_manifest.json').read_text())
    key = fingerprint(root, manifest)
    cache = root / 'cache/research-results' / ('training-' + key)
    reused = restore(cache, output, key)
    if reused:
        try:
            pair = json.loads((output / 'training_pair.json').read_text())
            report, model = pair['report'], pair['model']
            if not isinstance(report, dict) or 'status' not in report:
                raise ValueError('Invalid training pair')
        except (OSError, ValueError, KeyError, TypeError):
            reused = False
    if not reused:
        report, model = run(state, progress)
        payload = json.dumps(dict(report=report, model=model), allow_nan=False)
        # Do not cache failed/non-candidate outcomes; preserve existing exit behavior.
        if model is not None:
            if cache.exists():
                shutil.rmtree(cache)
            target = cache / 'files/training_pair.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload)
            (cache / 'complete.json').write_text(json.dumps(dict(
                fingerprint=key, files={'training_pair.json': digest(target)})))
        (output / 'training_pair.json').write_text(payload)
    (output / 'training_reuse.json').write_text(json.dumps(dict(
        fingerprint=key, reused=reused, new_training=not reused,
        note='Reused evaluation; not a new holdout.')))
    return report, model

def main():
    root = Path.cwd()
    output = root / 'output'
    manifest = json.loads((output / 'history_manifest.json').read_text())
    key = fingerprint(root, manifest)
    cache = root / 'cache/research-results' / key
    reused = restore(cache, output, key)
    if not reused:
        before = {str(p.relative_to(output)): digest(p)
                  for p in output.rglob('*') if p.is_file()}
        for lab in LABS:
            subprocess.run([sys.executable, 'src/' + lab + '.py'], check=True)
        files = {str(p.relative_to(output)): digest(p)
                 for p in output.rglob('*') if p.is_file()
                 and before.get(str(p.relative_to(output))) != digest(p)}
        if not files:
            raise RuntimeError('No downstream outputs; refusing completion marker')
        # Publish only after all labs succeed. Incomplete caches never count as hits.
        if cache.exists():
            shutil.rmtree(cache)
        for name in files:
            target = cache / 'files' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output / name, target)
        (cache / 'complete.json').write_text(json.dumps(dict(fingerprint=key, files=files)))
    (output / 'research_reuse.json').write_text(json.dumps(dict(
        fingerprint=key, reused=reused, new_backtest=not reused,
        note='Restored results are reused tests, never a new holdout.')))
    print(json.dumps(dict(research_fingerprint=key, reused=reused)), flush=True)

if __name__ == '__main__':
    main()
