"""Resumable public-source collector. No browser impersonation or access bypass.

Raw cache is private research material, not verified author rules. Keyword filters
are retrieval aids; charts/attachments remain unreviewed until inspected.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

HOST = 'https://www.forexfactory.com'
UA = 'TMSResearchCache/1.0 (+private educational research; bounded requests)'
TOPICS = {
    'entry': r'\bentr(?:y|ies|er)|cross|bounce',
    'exit': r'\bexit|hook|flatten|check.mark|take.profit|trailing',
    'trend': r'\btrend|higher.high|lower.low|time.?frame|\bH[14]\b|\bD1\b',
    'support_resistance': r'support|resistance|\bS/R\b|swing|rejection',
    'tdi': r'\bTDI\b|green.line|red.line|slope|angle',
    'stochastic': r'stoch|8[, /-]+3[, /-]+3',
    'macd': r'\bMACD\b',
    'management': r'hedg|martingale|position.siz|money.management|stop.loss|\bSL\b|\blots?\b',
    'data_quality': r'repaint|broker|shift|smoothed|\bAPB\b|Heiken|Heikin',
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding='utf-8')
    temp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_url(url):
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    return u.scheme == 'https' and u.hostname in (
        'www.forexfactory.com', 'forexfactory.com', 'assets.faireconomy.media',
        'resources.faireconomy.media') and not u.username and not u.password


def parse_page(raw, url, thread):
    soup = BeautifulSoup(raw, 'html.parser')
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    if any(x in title.lower() for x in ('just a moment', 'access denied', 'attention required')):
        raise ValueError('challenge_or_denied_page')
    posts = []
    seen = set()
    for node in soup.select('[id^="post"]'):
        match = re.fullmatch(r'post[_-]?(\d+)', str(node.get('id', '')))
        if not match or match[1] in seen:
            continue
        body = node.select_one('.post_body, .postbody, .post-content, .post_content, .post_message, [id^="post_message_"]')
        if body is None:
            continue
        # Refuse to substitute page-wide text for a post when selectors change.
        author = node.select_one('.usernamedisplay__username, a.username, .username a, a.bigusername, .post_username a, .post_author a, [data-username]')
        author_name = (author.get('data-username') or author.get_text(' ', strip=True)) if author else None
        date_node = node.select_one('time, .post_date, .postdate, .post_time, .threadpost-header__controllink--nolink')
        published = (date_node.get('datetime') or date_node.get_text(' ', strip=True)) if date_node else None
        quotes = []
        for quote in body.select('blockquote, .quote, .quote_container'):
            if quote.parent is None:
                continue
            quotes.append({'text': quote.get_text(' ', strip=True), 'attribution': 'unresolved'})
            quote.decompose()
        assets = []
        invalid_asset_links = []
        for element in body.select('img[src], a[href]'):
            raw_link = element.get('src') or element.get('href')
            try:
                link = urljoin(url, raw_link)
                urlsplit(link)  # malformed bracketed hosts must not discard post text
            except ValueError as exc:
                invalid_asset_links.append({'url_source': raw_link, 'error': str(exc), 'status': 'invalid_url_unreviewed'})
                continue
            if safe_url(link) and (element.name == 'img' or re.search(r'attachment|\.(mq4|mq5|ex4|ex5|tpl|pdf|png|jpg|gif)(?:\?|$)', link, re.I)):
                assets.append({'url': link, 'label': element.get('alt') or element.get_text(' ', strip=True),
                               'kind': 'image' if element.name == 'img' else 'attachment', 'review_status': 'not_inspected'})
        text = body.get_text(' ', strip=True)
        if not text and not assets:
            continue
        tags = [name for name, pattern in TOPICS.items() if re.search(pattern, text, re.I)]
        ordinal_node = node.select_one('[data-post-number], [data-postnum], .post_number, .postcount')
        ordinal_text = str(ordinal_node.get('data-post-number') or ordinal_node.get('data-postnum') or ordinal_node.get_text(' ', strip=True)) if ordinal_node else ''
        ordinal = re.search(r'#?([\d,]+)', ordinal_text)
        posts.append({'post_id': match[1], 'post_number': int(ordinal[1].replace(',', '')) if ordinal else None,
            'thread_id': thread['id'], 'thread_owner_configured': thread['owner'],
            'author': author_name, 'published_source_text': published,
            'url': HOST + '/thread/post/' + match[1], 'page_url': url,
            'text': text, 'quotes': quotes, 'topics': tags, 'assets': assets,
            'invalid_asset_links': invalid_asset_links,
            'lane': 'big_e_original' if str(author_name).lower() == 'eelfranz' else
                    'emmanuel_variant' if str(author_name).lower() == 'emmanuel7788' else 'other_member',
            'evidence_status': 'downloaded_unreviewed', 'text_sha256': digest(text.encode('utf-8', errors='surrogatepass'))})
        seen.add(match[1])
    if not posts:
        raise ValueError('no_post_bodies_extracted_selector_or_access_failure')
    return posts


class Source:
    def __init__(self, session, delay=3):
        self.session = session
        self.delay = max(3, delay)
        self.last = 0
        self.robots = {}

    def get(self, url, limit=10000000):
        if not safe_url(url):
            raise ValueError('unapproved_source_host')
        origin = 'https://' + urlsplit(url).hostname
        if origin not in self.robots:
            self._pace()
            response = self.session.get(origin + '/robots.txt', timeout=30, allow_redirects=False)
            if response.status_code in (401, 403, 429) or response.status_code >= 500:
                return response.status_code, b'', 'robots_unavailable', response.headers
            parser = RobotFileParser()
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif response.status_code == 404:
                parser.parse([])
            else:
                return response.status_code, b'', 'robots_unresolved', response.headers
            self.robots[origin] = parser
        if not self.robots[origin].can_fetch(UA, url):
            return 403, b'', 'robots_disallowed', {}
        self._pace()
        response = self.session.get(url, timeout=40, allow_redirects=False, stream=True)
        if response.status_code != 200:
            return response.status_code, b'', 'http_error', response.headers
        chunks = []
        size = 0
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > limit:
                response.close()
                raise ValueError('source_exceeds_size_limit')
            chunks.append(chunk)
        return 200, b''.join(chunks), None, response.headers

    def _pace(self):
        time.sleep(max(0, self.delay - (time.monotonic() - self.last)))
        self.last = time.monotonic()


def plan(config, state, now):
    fresh, retry = [], []
    for thread in config['threads']:
        pages = list(dict.fromkeys(thread.get('priority_pages', []) + list(range(1, thread['max_page'] + 1))))
        for page in pages:
            key = str(thread['id']) + ':' + str(page)
            old = state['pages'].get(key)
            item = (key, thread, page)
            if not old:
                fresh.append(item)
            elif old['status'] != 'parsed' and old.get('next_retry_epoch', 0) <= now:
                retry.append(item)
    retry_count = max(1, int(config['max_pages_per_run'] * config['retry_fraction']))
    return fresh[:config['max_pages_per_run'] - min(len(retry), retry_count)] + retry[:retry_count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='tms-agent/config.json')
    ap.add_argument('--store', default='corpus-store')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root = Path(args.store)
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / 'state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {'schema_version': 1, 'pages': {}, 'host_retry_epoch': 0}
    before = dict(state['pages'])
    if state.get('host_retry_epoch', 0) > time.time():
        save(root / 'latest_run.json', {'at': stamp(), 'status': 'host_cooldown', 'retry_epoch': state['host_retry_epoch']})
        return
    started = time.monotonic()
    session = requests.Session()
    session.headers['User-Agent'] = UA
    source = Source(session, cfg['delay_seconds'])
    fetched = 0
    failures = []
    for key, thread, page in plan(cfg, state, time.time()):
        if time.monotonic() - started > cfg['max_minutes'] * 60:
            break
        url = HOST + '/thread/' + str(thread['id']) + '-' + thread['slug'] + '?page=' + str(page)
        old = state['pages'].get(key, {})
        html_file = root / 'raw' / str(thread['id']) / (str(page) + '.html.gz')
        try:
            if html_file.exists():
                raw = gzip.decompress(html_file.read_bytes())
                code, error, headers = 200, None, {}
            else:
                code, raw, error, headers = source.get(url)
                fetched += 1
            if code != 200:
                raise ValueError(str(code) + ':' + str(error))
            posts = parse_page(raw, url, thread)
            html_file.parent.mkdir(parents=True, exist_ok=True)
            if not html_file.exists():
                html_file.write_bytes(gzip.compress(raw, mtime=0))
            record = {'url': url, 'retrieved_at': stamp(), 'sha256': digest(raw), 'posts': posts}
            target = root / 'pages' / str(thread['id']) / (str(page) + '.json.gz')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gzip.compress(json.dumps(record, ensure_ascii=True).encode(), mtime=0))
            state['pages'][key] = {'status': 'parsed', 'url': url, 'post_count': len(posts), 'sha256': digest(raw),
                'fetched_at': record['retrieved_at'], 'review_status': 'not_reviewed',
                'author_missing_count': sum(p['author'] is None for p in posts)}
        except (requests.RequestException, ValueError) as exc:
            count = old.get('attempts', 0) + 1
            error = str(exc)[:200]
            # Never serialize request headers or credentials.
            delay = (3600, 14400, 43200, 86400)[min(count - 1, 3)]
            if error.startswith('429:'):
                from email.utils import parsedate_to_datetime
                value = headers.get('Retry-After', '')
                try:
                    retry_delay = float(value)
                except ValueError:
                    try:
                        retry_delay = parsedate_to_datetime(value).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        retry_delay = 0
                delay = max(delay, retry_delay)
            state['pages'][key] = {'status': 'blocked', 'url': url, 'error': error,
                'attempts': count, 'last_attempt': stamp(), 'next_retry_epoch': time.time() + delay}
            failures.append({'page': key, 'error': error})
            # Access-control/rate-limit responses stop requests to this host.
            # Other page failures do not hold up the forward queue.
            if error.startswith(('401:', '403:', '429:')):
                state['host_retry_epoch'] = time.time() + delay
                save(state_file, state)
                break
        save(state_file, state)
    build_index(root, state, cfg)
    collect_assets(root, source, cfg, started)
    completed = sum(x['status'] == 'parsed' for x in state['pages'].values())
    report = {'at': stamp(), 'status': 'partial' if failures else 'batch_finished',
        'network_page_requests': fetched, 'new_parsed_pages': sum(k not in before and v['status'] == 'parsed' for k,v in state['pages'].items()),
        'parsed_pages_total': completed, 'target_pages': sum(t['max_page'] for t in cfg['threads']),
        'text_review_complete': False, 'failures': failures, 'host_retry_epoch': state.get('host_retry_epoch', 0)}
    save(root / 'latest_run.json', report)
    print(json.dumps(report))


def build_index(root, state, cfg):
    # Repair legacy records from cached bytes; never refetch for parsing.
    for thread in cfg['threads']:
        for raw_path in (root / 'raw' / str(thread['id'])).glob('*.html.gz'):
            page = raw_path.name.split('.')[0]
            parsed_path = root / 'pages' / str(thread['id']) / (page + '.json.gz')
            if not parsed_path.exists():
                continue
            record = json.loads(gzip.decompress(parsed_path.read_bytes()))
            if not any(p.get('author') is None or p.get('post_number') is None or p.get('published_source_text') is None for p in record['posts']):
                continue
            record['posts'] = parse_page(gzip.decompress(raw_path.read_bytes()), record['url'], thread)
            record['reparsed_at'] = stamp()
            parsed_path.write_bytes(gzip.compress(json.dumps(record, ensure_ascii=True).encode()))
    rows = []
    for path in sorted((root / 'pages').glob('*/*.json.gz')):
        record = json.loads(gzip.decompress(path.read_bytes()))
        rows.extend(record['posts'])
    by_id = {str(p['thread_id']) + ':' + p['post_id']: p for p in rows}
    rows = list(by_id.values())
    index = root / 'index'
    index.mkdir(exist_ok=True)
    with gzip.open(index / 'posts.jsonl.gz', 'wt', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + '\n')
    # Compact retrieval index leaves full text in the cache, outside model context.
    fields = ['thread_id', 'post_id', 'post_number', 'author', 'lane', 'topics', 'url', 'text_sha256']
    with (index / 'catalog.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '|'.join(row[k]) if isinstance(row[k], list) else row[k] for k in fields})
    focus = [p for p in rows if str(p['author']).lower() in cfg['focus_authors'] and p['topics']]
    with gzip.open(index / 'focus_posts.jsonl.gz', 'wt', encoding='utf-8') as f:
        for row in focus:
            f.write(json.dumps(row, ensure_ascii=True) + '\n')
    save(index / 'summary.json', {'generated_at': stamp(), 'unique_posts': len(rows), 'focus_posts': len(focus),
        'topics': {k: sum(k in p['topics'] for p in rows) for k in TOPICS},
        'authors': {a: sum(str(p['author']).lower() == a for p in rows) for a in cfg['focus_authors']},
        'assets_discovered': sum(len(p['assets']) for p in rows), 'asset_contents_reviewed': 0,
        'rules_verified': False, 'complete': False,
        'filter_note': 'Keyword tags only; negation, quotations and author intent require review.'})


def collect_assets(root, source, cfg, started):
    """Cache attachment bytes; discovering/downloading is not visual/code review."""
    ledger_file = root / 'assets.json'
    ledger = json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    candidates = {}
    for path in (root / 'pages').glob('*/*.json.gz'):
        for post in json.loads(gzip.decompress(path.read_bytes()))['posts']:
            for asset in post['assets']:
                candidates.setdefault(asset['url'], dict(asset, post_url=post['url']))
    attempts = 0
    for url, asset in candidates.items():
        old = ledger.get(url, {})
        if old.get('status') == 'downloaded' or old.get('retry_epoch', 0) > time.time():
            continue
        if attempts >= cfg['attachment_downloads_per_run'] or time.monotonic() - started > cfg['max_minutes'] * 60:
            break
        # If page host has entered cooldown, do not query it for attachments.
        state = json.loads((root / 'state.json').read_text())
        if state.get('host_retry_epoch', 0) > time.time() and urlsplit(url).hostname.endswith('forexfactory.com'):
            continue
        attempts += 1
        try:
            code, raw, error, headers = source.get(url, cfg['max_asset_bytes'])
            if code != 200:
                raise ValueError(str(code) + ':' + str(error))
            mime = headers.get('Content-Type', '').split(';')[0]
            if 'html' in mime:
                raise ValueError('attachment_returned_html_not_asset')
            sha = digest(raw)
            dest = root / 'assets' / (sha + '.bin')
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(raw)
            ledger[url] = dict(asset, status='downloaded', mime=mime, sha256=sha,
                               path=str(dest.relative_to(root)), bytes=len(raw), retrieved_at=stamp(), review_status='not_inspected')
        except (ValueError, requests.RequestException) as exc:
            ledger[url] = dict(asset, status='blocked', error=str(exc)[:200], retry_epoch=time.time()+86400)
            if str(exc).startswith(('401:', '403:', '429:')):
                save(ledger_file, ledger)
                break
        save(ledger_file, ledger)


if __name__ == '__main__':
    main()
