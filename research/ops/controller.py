"""Deterministic operations controller. No LLM, trading or provider API calls."""
import base64
import hashlib
import json
import os
import urllib.request
import urllib.error
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def epoch(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (ValueError, TypeError, AttributeError):
        return 0


def market_open(now):
    ny = datetime.fromtimestamp(now, ZoneInfo('America/New_York'))
    if ny.weekday() == 5 or (ny.weekday() == 6 and ny.hour < 18): return False
    if ny.weekday() == 4 and ny.hour >= 17: return False
    return ny.hour != 17  # conservative daily maintenance window


def decision(kind, snap, runs, previous, now):
    if any(r['status'] in ('queued', 'in_progress', 'waiting', 'requested', 'pending') for r in runs):
        return 'wait_active_run'
    if now - previous.get('last_dispatch_epoch', 0) < 10800:
        return 'wait_recovery_cooldown'
    if kind == 'tms':
        if snap.get('host_retry_epoch', snap.get('retry_epoch', 0)) > now: return 'respect_source_cooldown'
        if snap.get('parsed_pages_total', 0) >= snap.get('target_pages', 8217): return 'target_reached_audit_required'
        last = epoch(snap.get('at'))
    else:
        if not market_open(now): return 'market_closed_no_stale_recovery'
        last = epoch(snap.get('generated_at_utc'))
    if not last: return 'missing_snapshot_manual_review'
    if now - last >= 10800: return 'dispatch_existing_collector'
    return 'healthy_wait_schedule'


class GitHub:
    def __init__(self):
        self.repo = os.environ['GITHUB_REPOSITORY']
        self.token = os.environ['GH_TOKEN']
    def call(self, route, method='GET', data=None):
        req = urllib.request.Request('https://api.github.com/repos/' + self.repo + '/' + route,
            data=json.dumps(data).encode() if data is not None else None, method=method,
            headers={'Authorization':'Bearer ' + self.token, 'Accept':'application/vnd.github+json',
                     'X-GitHub-Api-Version':'2022-11-28', 'User-Agent':'AI-Agent-Ops-Checkpoint'})
        with urllib.request.urlopen(req, timeout=45) as response:
            raw = response.read()
        return json.loads(raw) if raw else {}
    def file(self, path, ref):
        r = self.call('contents/' + path + '?ref=' + ref)
        return json.loads(base64.b64decode(r['content'])), r['sha']


def main():
    gh = GitHub()
    now = datetime.now(timezone.utc).timestamp()
    try:
        previous, old_sha = gh.file('checkpoint.json', 'ops-state')
    except urllib.error.HTTPError as exc:
        if exc.code != 404: raise
        previous, old_sha = {}, None
    report = {'schema_version':1, 'at_utc':datetime.fromtimestamp(now, timezone.utc).isoformat(),
        'llm_calls':0, 'provider_history_calls':0, 'collectors':{}, 'alerts':[], 'milestones':[],
        'research_next':['Resolve HistData archive availability using existing verified snapshot; no synthetic data.',
            'Implement stable content/code/config fingerprint and restore prior results before reruns.',
            'Audit TMS original posts and attachments before changing frozen model specifications.'],
        'limits':'Controller dispatches existing collectors only. It cannot infer trading rules or repair arbitrary code.'}
    sources = [('gold', 'gold-data', 'data/gold_collection_latest.json', 'daily.yml'),
               ('tms', 'tms-corpus', 'latest_run.json', 'tms-corpus.yml')]
    for kind, ref, path, workflow in sources:
        old = previous.get('collectors', {}).get(kind, {})
        row = {'last_dispatch_epoch':old.get('last_dispatch_epoch', 0)}
        try:
            snap, _ = gh.file(path, ref)
            runs = gh.call('actions/workflows/' + workflow + '/runs?per_page=10')['workflow_runs']
            action = decision(kind, snap, runs, old, now)
            row.update(action=action, snapshot_at=snap.get('at', snap.get('generated_at_utc')),
                latest_run={k:runs[0].get(k) for k in ('id','status','conclusion','html_url')} if runs else {})
            if kind == 'gold':
                rotation = snap.get('credential_rotation', {})
                row.update(frames=snap.get('history', {}).get('frames', {}), errors=snap.get('errors', []),
                    independent_capacity_observed=rotation.get('independent_capacity_observed'),
                    successful_requests_last_hour_at_snapshot=rotation.get('successful_requests_last_hour'))
                for stage in snap.get('history', {}).get('stages', []):
                    if stage.get('frames') and all(f.get('complete') for f in stage['frames'].values()):
                        report['milestones'].append('gold:' + stage['name'])
                row['gold_backtest_eligible'] = False
                row['eligibility_note'] = 'Requires separate six-month gap/warmup/real-timeframe audit and frozen HistData parameters; endpoints alone are insufficient.'
            else:
                row.update(parsed_pages=snap.get('parsed_pages_total'), target_pages=snap.get('target_pages'),
                    errors=snap.get('failures', []), text_review_complete=False)
                if action == 'target_reached_audit_required': report['milestones'].append('tms:download_target_audit_pending')
            if action == 'dispatch_existing_collector':
                gh.call('actions/workflows/' + workflow + '/dispatches', 'POST', {'ref':'main'})
                row['last_dispatch_epoch'] = now
                row['action'] = 'dispatched_existing_collector'
            if row.get('errors'): report['alerts'].append(kind + ':snapshot_errors')
            if action == 'missing_snapshot_manual_review': report['alerts'].append(kind + ':' + action)
        except urllib.error.HTTPError as exc:
            row['action'] = 'api_error_manual_review'
            report['alerts'].append(kind + ':github_http_' + str(exc.code))
        report['collectors'][kind] = row
    try:
        hist = gh.call('actions/workflows/history-training.yml/runs?per_page=1')['workflow_runs']
        report['histdata'] = {k:hist[0].get(k) for k in ('id','status','conclusion','html_url','head_sha')} if hist else {}
        if hist and hist[0]['conclusion'] == 'failure': report['alerts'].append('histdata:failed_requires_code_or_source_review')
    except urllib.error.HTTPError as exc:
        report['alerts'].append('histdata:github_http_' + str(exc.code))
    stable = {k:report[k] for k in ('alerts','milestones','histdata')}
    report['attention_fingerprint'] = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
    report['attention_changed'] = report['attention_fingerprint'] != previous.get('attention_fingerprint')
    payload = {'message':'Checkpoint deterministic research operations [skip ci]', 'branch':'ops-state',
        'content':base64.b64encode(json.dumps(report, ensure_ascii=True, indent=2).encode()).decode()}
    if old_sha: payload['sha'] = old_sha
    gh.call('contents/checkpoint.json', 'PUT', payload)
    # Compact output only; never request headers, token or raw source corpus.
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__': main()
