"""用測試集評估 Agent：每篇貼文的預期結果 vs 實際結果。

作業 3 和期末要的「Test ID / 預期輸出 / 實際輸出 / 結果」表格就是這裡產生的。
"""

from __future__ import annotations

import json
from pathlib import Path

from . import guardrails
from .agent import BID_TAG
from .extractor import ExtractionError
from .models import AuctionInfo
from .tools.fetch_posts_tool import JsonFileFetcher


class LabelExtractor:
    """模擬 LLM：直接回傳測試集的標準答案。只用來展示流程，不能拿來算正確率。"""

    model = "模擬 LLM（標準答案）"

    def __init__(self, labels: dict):
        self.labels = labels
        self.records = []

    def extract(self, post):
        answer = self.labels.get(post.post_id, {}).get("llm")
        if answer is None:
            raise ExtractionError("測試集裡沒有這篇的標準答案")
        return AuctionInfo.model_validate(answer)


def _show(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


def run_eval(data_path: Path, labels_path: Path, extractor, out_md: Path | None = None) -> dict:
    fetcher = JsonFileFetcher(data_path)
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    now = fetcher.reference_now
    rows, latencies = [], []

    for i, post in enumerate(sorted(fetcher.posts, key=lambda p: p.created_at), start=1):
        label = labels[post.post_id]
        pred = {"notify": False, "end_time": None, "has_buy_now": None}
        note = ""
        if not BID_TAG.search(post.text):
            note = "沒有競標標籤，不送 LLM"
        else:
            done = len(extractor.records)
            try:
                info = extractor.extract(post)
            except ExtractionError as e:
                note = f"LLM 失敗：{e}"
            else:
                result = guardrails.check(post, info, now)
                pred = {
                    "notify": result.should_notify,
                    "end_time": result.end_dt.strftime("%Y-%m-%d %H:%M") if result.end_dt else None,
                    "has_buy_now": info.has_buy_now,
                }
                note = result.reason
            if extractor.records[done:]:  # 用快取時，算當初實際呼叫花的時間
                latencies.append(sum(r.seconds for r in extractor.records[done:]))

        checks = {"notify": pred["notify"] == label["notify"]}
        if label["notify"]:  # 要通知的競標，才檢查時間和直購
            checks["end_time"] = pred["end_time"] == label["end_time"]
            checks["has_buy_now"] = pred["has_buy_now"] == label["has_buy_now"]
        rows.append(
            {
                "id": f"T{i:02d}",
                "post_id": post.post_id,
                "case": label.get("case", ""),
                "expected": label,
                "actual": pred,
                "checks": checks,
                "passed": all(checks.values()),
                "note": note,
            }
        )

    def rate(key: str) -> tuple[int, int]:
        relevant = [r for r in rows if key in r["checks"]]
        return sum(r["checks"][key] for r in relevant), len(relevant)

    summary = {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "notify": rate("notify"),
        "end_time": rate("end_time"),
        "has_buy_now": rate("has_buy_now"),
        "llm_calls": sum(r.requests for r in extractor.records),
        "cache_hits": sum(1 for r in extractor.records if r.cached),
        "model": extractor.model,
        "avg_latency_s": round(sum(latencies) / len(latencies), 1) if latencies else 0,
    }
    md = _to_markdown(rows, summary)
    print(md)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    return {"rows": rows, "summary": summary}


def _to_markdown(rows: list[dict], s: dict) -> str:
    lines = [
        "| Test ID | 情境 | 預期（通知／結標／直購） | 實際（通知／結標／直購） | 結果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        e, a = r["expected"], r["actual"]
        lines.append(
            f"| {r['id']} | {r['case']} | {_show(e['notify'])}／{_show(e['end_time'])}／{_show(e['has_buy_now'])} "
            f"| {_show(a['notify'])}／{_show(a['end_time'])}／{_show(a['has_buy_now'])} "
            f"| {'Pass' if r['passed'] else 'Fail'} |"
        )

    def pct(pair):
        ok, total = pair
        return f"{ok}/{total}（{ok / total:.0%}）" if total else "—"

    lines += [
        "",
        f"- 模型：{s['model']}",
        f"- 全部通過：{s['passed']}/{s['cases']}",
        f"- 要不要通知判斷正確：{pct(s['notify'])}",
        f"- 結標時間正確（要通知的競標）：{pct(s['end_time'])}",
        f"- 直購判斷正確（要通知的競標）：{pct(s['has_buy_now'])}",
        f"- LLM 呼叫：{s['llm_calls']} 次（其中 {s['cache_hits']} 次直接用快取裡存好的回應）",
    ]
    if s["avg_latency_s"]:
        lines.append(f"- 每篇送給 LLM 的貼文平均 {s['avg_latency_s']} 秒（用快取時，算當初實際呼叫花的時間）")
    return "\n".join(lines) + "\n"
