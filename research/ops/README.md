# Low-token operations

GitHub operations.yml checks existing collectors every 30 minutes without an LLM. It records ops-state:checkpoint.json, running guards, source cooldowns, bounded recovery dispatches (at most once per collector per three hours), source counts, milestones, errors and next actions. It never calls Gold-API, creates quota ledgers, changes strategy rules or trades. daily.yml and tms-corpus.yml remain the only existing collectors. HistData failures are escalated, not blindly rerun. Gold eligibility remains pending a full six-month gap/warmup/timeframe audit.

ChatGPT review is twice daily at 08:00 and 18:00 Asia/Ho_Chi_Minh. Read checkpoint first, inspect only changed/error data, suppress unchanged routine reports. GitHub Actions runner/storage usage is separate from model tokens. Controller LLM calls: zero. The full historical mandate is preserved in RESEARCH_MANDATE.md; do not reload it for routine status checks. Hash reuse is not proof of completed research or new holdout performance.

Checkpoint preserves machine progress; arbitrary source/parser fixes and strategy synthesis still require code review or targeted model work. Existing HistData archive availability and stable result fingerprint/restore remain pending; reducing reports does not resolve those blockers.
