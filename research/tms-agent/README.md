# TMS corpus agent

Bounded GitHub Actions collector, every 15 minutes (GitHub schedules may be delayed).
Frozen initial scope: Trading Made Simple pages 1–7616 and Trading Made Simple(r)
pages 1–601: 8,217 page targets, with Emmanuel reference pages prioritized.
This is a target, never a claim that every page is accessible or complete.
Big E/eelfranz, Emmanuel7788 and other authors are separate lanes. TMS(r) owner
RobinHood is not Emmanuel. Quoted material is separated from author text.

The `tms-corpus` branch stores `state.json`, `latest_run.json`, compressed raw
HTML, normalized post records, SHA256 fingerprints, attachment cache and indexes.
Retry state survives runs. 401/403/429 stops the host with cooldown; robots rules
are respected. No proxies, authentication bypass, credential logging or Gold-API
requests. Other individual page failures do not block the forward queue.

`index/summary.json` reports counts and missing review; `index/catalog.csv` filters
by author, topic and post URL. `index/focus_posts.jsonl.gz` narrows Big E/Emmanuel.
Run `python tms-agent/query.py --store corpus-store --author emmanuel7788 --topic trend`.
Topics: entry, exit, trend, support_resistance, tdi, stochastic, macd, management,
data_quality. Keyword matches are retrieval tags, not verified rules. Downloaded
attachments remain uninspected. Unknown authors and parsing failures remain explicit.

Do not start a new performance claim from downloaded text. First audit corpus
coverage and relevant posts/images, reconcile original rules versus variants,
freeze causal closed-bar research specifications, then run the previously agreed
validation/test workflow. Existing reviewed summaries remain usable; an incomplete
crawl must never be described as a completed reading or a new temporal holdout.
