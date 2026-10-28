"""Memory-only GitHub stub tests immutable shard snapshots and migration."""
import base64
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from state_store import GitHubState, PATH, CHUNK_SIZE


class MemoryState(GitHubState):
    def __init__(self):
        self.branch='gold-data'
        self.source='Gold-API'
        self.sha=None
        self.file_shas={}
        self.cached_text={}
        self.files={}
        self.blobs={}
        self.writes=0
    def request(self,method,path,**kwargs):
        if method=='PUT':
            body=kwargs['json']
            raw=base64.b64decode(body['content'])
            sha=hashlib.sha256(raw).hexdigest()
            self.files[path]=dict(sha=sha,content=body['content'])
            self.blobs[sha]=dict(content=body['content'])
            self.writes+=1
            return Mock(status_code=201,json=lambda:dict(content=dict(sha=sha)))
        if path.startswith('/git/blobs/'):
            value=self.blobs.get(path.split('/')[-1])
        else:value=self.files.get(path)
        return Mock(status_code=200 if value else 404,json=lambda:value)


class StateTests(unittest.TestCase):
    def test_more_than_300_candles_survive_roundtrip(self):
        backend=MemoryState()
        state={'version':1,'source':'Gold-API','bars':{'M15':{f'2026-10-{i:05d}':{'close':2000+i} for i in range(1100)},'H1':{},'H4':{},'D1':{}},'requests':['2026-10-28T15:00Z']}
        backend.save(state)
        saved_count=backend.writes
        restored=backend.load()
        self.assertEqual(restored['bars'],state['bars'])
        self.assertEqual(restored['requests'],state['requests'])
        self.assertEqual(len(restored['shards']),3)
        backend.save(restored)
        self.assertEqual(backend.writes,saved_count)
        self.assertTrue(all(len(json.loads(base64.b64decode(backend.blobs[s['sha']]['content'])))<=CHUNK_SIZE for s in restored['shards']))
    def test_legacy_monolithic_state_migrates(self):
        backend=MemoryState()
        state={'version':1,'source':'Gold-API','bars':{'M15':{},'H1':{'2026-10-28T15:00Z':{'close':2000}},'H4':{},'D1':{}},'requests':[]}
        raw=base64.b64encode(json.dumps(state).encode()).decode()
        backend.files['/contents/'+PATH]={'sha':'legacy','content':raw}
        loaded=backend.load()
        backend.save(loaded)
        self.assertEqual(backend.load()['bars'],state['bars'])
        metadata=json.loads(base64.b64decode(backend.files['/contents/'+PATH]['content']))
        self.assertNotIn('bars',metadata)

if __name__=='__main__':unittest.main()
