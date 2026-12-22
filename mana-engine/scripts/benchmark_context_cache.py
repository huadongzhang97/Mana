"""Measure conversation switches and concurrent SSD writes with a local Qwen4 checkpoint."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
from mana_engine.serving.engines import ChatEngine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--mtp-draft", type=Path, help="Enable the trained Qwen4 MTP head and compare draft counts")
    p.add_argument("--mtp-task", choices=("labels","briefing"), default="labels")
    p.add_argument("--prefill-boundary-control", action="store_true",
                   help="Keep the live state at the snapshot's exact prefill boundary for comparison")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--ssd", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--lines", type=int, default=340)
    p.add_argument("--decode", type=int, default=128)
    p.add_argument("--context", type=int, default=16384)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--switch-only", action="store_true")
    modes.add_argument("--write-only", action="store_true")
    p.add_argument("--ram-gib", type=float, default=40)
    p.add_argument("--gpu-gib", type=float, default=12)
    p.add_argument("--cpu-experts", type=int, default=0, help="Hold decode placement constant across paired trials")
    args = p.parse_args()
    if args.prefill_boundary_control and (not args.mtp_draft or not args.switch_only):
        p.error("--prefill-boundary-control requires --mtp-draft and --switch-only")
    args.output.mkdir(parents=True, exist_ok=False)
    args.ssd.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=args.ssd, prefix="mana_engine-kv-benchmark-") as scratch:
        os.environ["MANA_ENGINE_CONTEXT_CACHE_DIR"] = scratch
        model = NativeGGUFModel(args.model, context=args.context, chunk=2048, ram_gib=args.ram_gib,gpu_gib=args.gpu_gib,
                                cpu_experts=args.cpu_experts,mtp_model=args.mtp_draft,
                                output_dir=args.output/"worker",reserve_context_cache=True)
        engine = ChatEngine(model, "gguf", {}, tool_family="qwen")
        cache = model.context_cache
        disk_budget = cache.disk_limit

        def call(messages, tokens):
            pieces = []
            started = time.perf_counter()
            result = engine.generate(messages,tokens,lambda _: pieces.append(time.perf_counter()))
            first = pieces[0]
            row = {k:result[k] for k in ("input_tokens","generated_ids","text","ttft_ms","decode_toks_per_s",
                "context_cache_source","reused_prefix_tokens")}
            timing = "decode_round_ms" if result.get("mtp_enabled") else "decode_step_ms"
            row[timing] = result[timing]
            row["context_cache"] = result.get("context_cache",{})
            row["decode_expert_read_bytes"] = result.get("decode_expert_read_bytes")
            if args.mtp_draft:
                assert result["mtp_enabled"] and result["speculative"]["type"] == "mtp"
                row["speculative"] = result["speculative"]
            row.update(client_first_text_ms=(first-started)*1000,first_text=first,last_text=pieces[-1])
            return row

        def save(row):
            rows.append(row)
            with (args.output/"trials.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(row["case"],row["round"],row["context_cache_source"],
                  round(row["client_first_text_ms"]),round(row["decode_toks_per_s"],2),flush=True)

        distract = [{"role":"user","content":"What is five plus seven? Reply with the number."}]
        lines = [f"Log entry {i}: shipment {i*37%991} arrived at station {i%19} with {i*7%89} crates in good condition."
                 for i in range(args.lines)]
        a = [{"role":"user","content":"The verification phrase is BLUE JASMINE. Keep it with these shipment records."},
             {"role":"assistant","content":"Understood."}]
        width = max(1,(len(lines)+7)//8)
        for offset in range(0,len(lines),width):
            a.append({"role":"user","content":"\n".join(lines[offset:offset+width])+"\nPlease reply with ACK."})
            if offset+width<len(lines):
                a.append({"role":"assistant","content":"ACK"})
        try:
            call(distract,8)
            for i in range(0 if args.write_only else args.rounds):
                model.clear()
                # With one output token the model samples from the prefill logits and
                # consumes no decode token, leaving both live sequences at the snapshot.
                first = call(a,1 if args.prefill_boundary_control else 12)
                if not args.prefill_boundary_control:
                    assert first["text"].strip()=="ACK", first["text"]
                question = "What was the verification phrase in my first message? Answer only with the phrase."
                if args.mtp_draft:
                    # Keep decoding after recall so acceptance is measured on many proposals.
                    if args.mtp_task == "briefing":
                        question = ("Begin with the verification phrase from my first message, exactly as written. "
                                    "Then write a 200-word handoff for a new logistics auditor. Explain three "
                                    "different checks they should make on these records and why each matters.")
                    else:
                        question = ("First give the verification phrase from my first message, then copy the following "
                                    "shipment labels in order. Output just the phrase and labels.\n" +
                                    " ".join(f"L{n:03d}" for n in range(100)))
                reply = "ACK" if args.prefill_boundary_control else first["text"]
                follow = a + [{"role":"assistant","content":reply},{"role":"user","content":question}]
                cache._reap(wait=True)
                assert cache.last_write.get("bytes",0)>0, cache.last_write
                # The live turn must be tested first. Counterbalance cold and SSD/RAM order.
                for tier in (("active","cold","ram","ssd") if i%2==0 else ("active","ssd","ram","cold")):
                    if tier!="active":
                        call(distract,8)
                    if tier=="ssd":
                        cache.reset()
                    engine.settings["prefix_cache"] = tier!="cold"
                    row=call(follow,args.decode if args.mtp_draft else 16)
                    engine.settings["prefix_cache"] = True
                    row.update(case="switch",round=i+1,condition=tier)
                    save(row)
                    assert row["context_cache_source"]==tier, row
                    if args.prefill_boundary_control and tier!="cold":
                        assert row["reused_prefix_tokens"]==first["input_tokens"]
                    assert "BLUE JASMINE" in row["text"], row["text"]
                    if args.mtp_draft:
                        assert row["speculative"]["proposed"] > 0
                comparison=[r["generated_ids"] for r in rows if r["case"]=="switch" and r["round"]==i+1]
                if not args.mtp_draft:
                    assert all(x==comparison[0] for x in comparison), "generated token IDs differ at switch"

            codes = " ".join(f"L{i:03d}" for i in range(100))
            write_prompt = a[:-1]+[{"role":"user","content":a[-1]["content"].removesuffix("Please reply with ACK.")+
                                   "Transcribe these codes verbatim, starting with L000. Return only the codes:\n"+codes}]
            for i in range(0 if args.switch_only else args.rounds):
                for write in ((False,True) if i%2==0 else (True,False)):
                    model.clear()
                    cache.disk_limit=disk_budget if write else 0
                    row=call(write_prompt,args.decode)
                    assert len(row["generated_ids"]) == args.decode, "output ended before the timing window"
                    cache._reap(wait=True)
                    if write:
                        record=cache.last_write
                        assert record.get("bytes",0)>0 and record["start"]>=row["first_text"]-0.5,record
                        overlap=max(0,min(record["io_end"],row["last_text"])-max(record["io_start"],row["first_text"]))
                        row.update(write=record,overlap_ms=overlap*1000)
                        assert overlap>0, "no write overlapped streaming"
                    row.update(case="decode",round=i+1,condition="write" if write else "ram_only")
                    save(row)
                assert rows[-2]["generated_ids"]==rows[-1]["generated_ids"], "paired decode differed"
            summary = {}
            for key in sorted({r["condition"] for r in rows}):
                group=[r for r in rows if r["condition"]==key]
                summary[key] = {field:statistics.median(r[field] for r in group) for field in
                                ("client_first_text_ms","ttft_ms","decode_toks_per_s","input_tokens","reused_prefix_tokens")}
                if args.mtp_draft:
                    accepted=sum(r["speculative"]["accepted"] for r in group)
                    proposed=sum(r["speculative"]["proposed"] for r in group)
                    summary[key].update(accepted=accepted,proposed=proposed,acceptance=accepted/proposed if proposed else None)
                    if key in ("ram","ssd","active","cold"):
                        cold={r["round"]:r for r in rows if r["condition"]=="cold"}
                        summary[key]["token_exact_pairs"]=sum(r["generated_ids"]==cold[r["round"]]["generated_ids"] for r in group)
                        summary[key]["draft_count_exact_pairs"]=sum(
                            all(r["speculative"][k]==cold[r["round"]]["speculative"][k] for k in ("accepted","proposed"))
                            for r in group)
            (args.output/"summary.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                config=vars(args),binary=model.build["engine_sha256"],plan=model.plan,medians=summary),
                default=str,indent=2),encoding="utf8")
        finally:
            model.close()


if __name__=="__main__":
    main()
