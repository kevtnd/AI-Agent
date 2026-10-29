"""Pinned third-party EA source intake; never executes external trading code."""
import hashlib,json,urllib.request
from pathlib import Path
SOURCES = [{"repo":"elrizwiraswara/nyao_scalper_mt5","commit":"cf70e9e7f77a77d25554c60d66c44b1b39dbb396","files":[{"path":"nyao_scalper.mq5","blob_sha":"abd911e5b16cd4bb48b90a13edf781982964045c"},{"path":"settings/xauusd-default.set","blob_sha":"38d0df0ad06f200b776796df10651e4275670657"},{"path":"LICENSE","blob_sha":"adc6e9ea2efc88220197c858c0f7571509f09364"}]},{"repo":"pandaluvly/clmca-ea","commit":"a7ae4bab56407cc6db78d24033ac8942bdce657e","files":[{"path":"MQL5/Experts/CLMCA/CLMCACore.mqh","blob_sha":"18580130a16011d88c451ed6849c38ccbb29524a"},{"path":"MQL5/Experts/CLMCA/CLMCA.mq5","blob_sha":"528a85e5eeab51c4219a662ba2dfc68937c9bc42"},{"path":"release/sets/CLMCA_D_V1_CAP3.set","blob_sha":"9bba06ce59f207350eac17f9863cd6e29dc894c1"},{"path":"LICENSE","blob_sha":"731db924aac0231530c1816eea08ae3913268806"}]},{"repo":"foeed/FvgGold-EA","commit":"4fa57db95d8af5bbcf52849b8e2128776febe562","files":[{"path":"FvgGold.mq5","blob_sha":"8ebbf464d43270f7564691b67ac1f002af2eb890"},{"path":"FvgGold.set","blob_sha":"ee89250c99eed2379ff93ec06f07d2e8b4a061e9"},{"path":"LICENSE","blob_sha":"8850afb7cac96fab9c84aebbcd8c52f646e3d702"}]}]
def main():
    root=Path("output/external_ea_sources")
    records=[]
    for source in SOURCES:
        for item in source["files"]:
            url=f'https://raw.githubusercontent.com/{source["repo"]}/{source["commit"]}/{item["path"]}'
            with urllib.request.urlopen(url,timeout=60) as response:
                data=response.read()
            blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if blob!=item["blob_sha"]:
                raise ValueError(f"Source integrity mismatch: {url}")
            dest=root/source["repo"]/item["path"]
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
            records.append(dict(repo=source["repo"],commit=source["commit"],path=item["path"],sha256=hashlib.sha256(data).hexdigest(),url=url))
    report=dict(status="source_intake_only_not_backtested",files=records,
      calibration=dict(initial_usd=200,base_lots=.05,spread_price=.260,roundtrip_usd=1.20,usd_per_price=1.20/.260,margin_simulated=False),
      blockers=[
        "Native MT5 execution and deal-by-deal parity not yet established; do not publish proxy performance as original EA results.",
        "Nyao default hedge chain is off; recovery/clear-root-SL branches must stay disabled in project comparisons.",
        "FvgGold reads forming H1 EMA (CopyBuffer shift 0); closed-bar adaptation must be separately named.",
        "CLMCA broker tick-value sizing differs from user calibration; native and normalized sizing must be reported separately.",
        "M1 OHLC cannot reproduce every-tick trailing, limit fills, news filters or historical bid/ask.",
        "Previously inspected test period is not a fresh temporal holdout."
      ])
    (root/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(dict(status=report["status"],verified_files=len(records),performance_available=False)))
if __name__=="__main__":
    main()
