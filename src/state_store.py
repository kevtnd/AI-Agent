"""Private GitHub state snapshots, sharded so a year of M15 is not truncated."""
import base64
import json
import os
from pathlib import Path
import requests

BRANCH = 'gold-data'
PATH = 'data/gold_api_state.json'
CHUNK_SIZE = 400


class GitHubState:
    def __init__(self, branch=BRANCH, source='Gold-API'):
        self.branch = branch
        self.source = source
        self.url = 'https://api.github.com/repos/' + os.environ['GITHUB_REPOSITORY']
        self.headers = {'Authorization': 'Bearer ' + os.environ['GH_STATE_TOKEN'],
                        'Accept': 'application/vnd.github+json'}
        self.session = requests.Session()
        self.sha = None
        self.file_shas = {}
        self.cached_text = {}

    def request(self, method, path, **kwargs):
        try:
            return self.session.request(method, self.url + path, headers=self.headers, timeout=30, **kwargs)
        except requests.RequestException:
            raise RuntimeError('GitHub state network error') from None

    def load(self):
        response = self.request('GET', '/contents/' + PATH, params={'ref': self.branch})
        if response.status_code == 200:
            item = response.json()
            self.sha = item['sha']
            state = json.loads(base64.b64decode(item['content']))
            if state.get('version') != 1 or state.get('source') != self.source:
                raise RuntimeError('Unexpected state source/version')
            if state.get('storage_format') == 'sharded_v1':
                state['bars'] = {tf: {} for tf in ('M15','H1','H4','D1')}
                for entry in state.get('shards', []):
                    # Read immutable blob SHAs from the committed manifest;
                    # incomplete newer writes cannot change this snapshot.
                    blob = self.request('GET', '/git/blobs/' + entry['sha'])
                    if blob.status_code != 200:
                        raise RuntimeError(f'State shard read HTTP {blob.status_code}')
                    raw = base64.b64decode(blob.json()['content']).decode()
                    data = json.loads(raw)
                    if any(k in state['bars'][entry['timeframe']] for k in data):
                        raise RuntimeError('Duplicate state shard keys')
                    state['bars'][entry['timeframe']].update(data)
                    self.file_shas[entry['path']] = entry['sha']
                    self.cached_text[entry['path']] = raw
            return state
        if response.status_code != 404:
            raise RuntimeError(f'GitHub state read HTTP {response.status_code}')
        branch = self.request('GET', '/git/ref/heads/' + self.branch)
        if branch.status_code == 404:
            result = self.request('POST', '/git/refs', json={'ref': 'refs/heads/' + self.branch, 'sha': os.environ['GITHUB_SHA']})
            if result.status_code != 201:
                raise RuntimeError(f'State branch create HTTP {result.status_code}')
        elif branch.status_code != 200:
            raise RuntimeError(f'State branch read HTTP {branch.status_code}')
        if self.source != 'Gold-API':
            return {'version':1,'source':self.source,'bars':{tf:{} for tf in ('M15','H1','H4','D1')},'requests':[]}
        return json.loads(Path('data/gold_api_seed.json').read_text())

    def save_document(self, path, data, expected_sha=None):
        raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(',', ':'))
        if self.cached_text.get(path) == raw:
            return self.file_shas[path]
        sha = expected_sha or self.file_shas.get(path)
        if sha is None:
            existing = self.request('GET', '/contents/' + path, params={'ref': self.branch})
            if existing.status_code == 200:
                sha = existing.json()['sha']
            elif existing.status_code != 404:
                raise RuntimeError(f'State document read HTTP {existing.status_code}')
        payload = {'message': 'Persist real price data, quota or research model',
                   'content': base64.b64encode(raw.encode()).decode(), 'branch': self.branch}
        if sha:
            payload['sha'] = sha
        response = self.request('PUT', '/contents/' + path, json=payload)
        if response.status_code not in (200, 201):
            raise RuntimeError(f'GitHub state save HTTP {response.status_code}; collection stopped')
        self.file_shas[path] = response.json()['content']['sha']
        self.cached_text[path] = raw
        return self.file_shas[path]

    def save(self, state):
        manifest = []
        for tf, bars in state['bars'].items():
            months = {}
            for key, value in sorted(bars.items()):
                months.setdefault(key[:7], {})[key] = value
            for month, rows in sorted(months.items()):
                keys = list(rows)
                for i in range(0, len(keys), CHUNK_SIZE):
                    path = f'data/candles/{tf}/{month}-{i//CHUNK_SIZE:03d}.json'
                    chunk = {k: rows[k] for k in keys[i:i+CHUNK_SIZE]}
                    sha = self.save_document(path, chunk)
                    manifest.append({'path': path, 'sha': sha, 'timeframe': tf})
        metadata = {k: v for k, v in state.items() if k not in ('bars', 'shards')}
        metadata.update(storage_format='sharded_v1', shards=manifest)
        self.sha = self.save_document(PATH, metadata, expected_sha=self.sha)
