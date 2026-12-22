import html
import json
import statistics
from pathlib import Path


def write_report(root, runs):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    baseline = {(r["prompt_index"], r["trial"]): r["output_ids"] for r in runs if r["strategy"] == "baseline"}
    baseline_runs = {(r["prompt_index"], r["trial"]): r for r in runs if r["strategy"] == "baseline"}
    batched_runs = {(r["prompt_index"], r["trial"]): r for r in runs if r["strategy"] == "batching"}
    for run in runs:
        run["tokens_match_baseline"] = run["output_ids"] == baseline[(run["prompt_index"], run["trial"])]
    summaries = []
    for name in dict.fromkeys(r["strategy"] for r in runs):
        group = [r for r in runs if r["strategy"] == name]
        paired = [r["decode_tokens_per_second"]/baseline_runs[(r["prompt_index"],r["trial"])]["decode_tokens_per_second"]
                  for r in group if r["tokens_match_baseline"]]
        paired_batched = [r["decode_tokens_per_second"]/batched_runs[(r["prompt_index"],r["trial"])]["decode_tokens_per_second"]
                          for r in group if r["tokens_match_baseline"]]
        summaries.append({"strategy": name, "runs": len(group),
                          "tokens_match_baseline": all(r["tokens_match_baseline"] for r in group),
                          "median_ttft_ms": statistics.median(r["ttft_ms"] for r in group),
                          "median_decode_tok_s": statistics.median(r["decode_tokens_per_second"] for r in group),
                          "median_read_mib": statistics.median(r["expert_read_bytes"]/2**20 for r in group),
                          "median_paired_decode_speedup_vs_baseline": statistics.median(paired) if paired else None,
                          "median_paired_decode_speedup_vs_batching": statistics.median(paired_batched) if paired_batched else None,
                          "max_managed_ram_mib": max(r["managed_ram_peak_bound_bytes"]/2**20 for r in group),
                          "max_managed_gpu_mib": max((r["gpu_cache_peak_bytes"]+r["gpu_scratch_bytes"])/2**20 for r in group)})
    payload = {"measurement": "live", "summaries": summaries, "runs": runs,
               "scope": "Local FP32 Mixtral reference backend; internal proxy baseline."}
    (root / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    table = "".join("<tr><td>%s</td><td>%s</td><td>%.1f</td><td>%.2f</td><td>%.1f</td><td>%.1f / %.1f</td></tr>" %
                    (html.escape(s["strategy"]), "PASS" if s["tokens_match_baseline"] else "MISMATCH",
                     s["median_ttft_ms"], s["median_decode_tok_s"], s["median_read_mib"],
                     s["max_managed_ram_mib"], s["max_managed_gpu_mib"]) for s in summaries)
    details = "".join("<details><summary>%s · prompt %d · trial %d</summary><pre>%s</pre></details>" %
                      (html.escape(r["strategy"]), r["prompt_index"], r["trial"], html.escape(r["text"])) for r in runs)
    from mana_engine.layout import PACKAGE_ROOT
    assets = PACKAGE_ROOT / "data"
    theme = (assets / "brand.css").read_text(encoding="utf-8")
    document = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="color-scheme" content="only light"><title>Mana Engine 本机实验</title>
<style>{theme}</style>""" + """
<style>body{font:16px system-ui;background:var(--side);color:var(--text);max-width:1100px;margin:40px auto;padding:20px}table{border-collapse:collapse;width:100%;background:var(--panel)}td,th{padding:12px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--accent)}pre{white-space:pre-wrap}details{padding:12px;background:var(--panel);margin-top:8px}</style>
<h1>Mana Engine 本机实验</h1>
<p>真实模型、真实磁盘读取、CPU/CUDA 专家计算。比较对象是项目内部基线。</p>
<p>所有模式使用相同提示、模型、输出长度和内存预算。单项或组合可能更慢；只有输出 token 一致的结果可以公平比较。</p>
<table><thead><tr><th>策略</th><th>Token 一致性</th><th>TTFT 中位数 ms</th><th>解码中位数 tok/s</th><th>专家读取 MiB</th><th>管理内存峰值 RAM / GPU MiB</th></tr></thead><tbody>""" + table + "</tbody></table>"
    document += "<p>内存数值含管理的密集权重、KV、工作区保留、专家和 staging；Python、库及驱动开销单独存在。无缓冲读取量是发往文件系统的请求量，未计量 SSD 控制器内部缓存。</p>" + details + "</html>"
    (root / "report.html").write_text(document, encoding="utf-8")
    return summaries
