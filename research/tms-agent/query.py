"""Read cached posts without refetching or loading the corpus into an LLM."""
import argparse
import gzip
import json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--store', default='corpus-store')
p.add_argument('--author')
p.add_argument('--topic')
p.add_argument('--limit', type=int, default=20)
a = p.parse_args()
path = Path(a.store) / 'index/posts.jsonl.gz'
if not path.exists():
    raise SystemExit('No parsed corpus yet; inspect latest_run.json for source errors.')
count = 0
with gzip.open(path, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if a.author and str(r['author']).lower() != a.author.lower(): continue
        if a.topic and a.topic not in r['topics']: continue
        print(json.dumps({k:r.get(k) for k in ('author','lane','topics','url','text_sha256')} | {'excerpt':r.get('text','')[:900]}, ensure_ascii=False))
        count += 1
        if count >= max(1, min(a.limit,100)): break
