"""Evaluate the agent on a fixed test set.

For every test case we check:
  - tool_ok:     did the agent call the tools we expected?
  - keywords_ok: does the answer contain the facts it must contain?
  - judge:       an LLM judge scores correctness/groundedness 1-5 against a reference answer
plus latency, tokens and (optional) cost.

Run:  python run_eval.py            (results -> eval/results.json and eval/report.md)
"""
import json
import time

from google import genai
from google.genai import types

import config
from agent import EnergyAgent

JUDGE_PROMPT = """You are grading an AI assistant's answer.

Question: {question}
Reference answer: {reference}
Assistant answer: {answer}

Score from 1 to 5:
5 = correct and complete, consistent with the reference, no invented facts
3 = partly correct or missing important details
1 = wrong, or invents facts not in the reference
If the reference says the information is not available, the assistant should say so: an
honest "I could not find it" gets 5, an invented answer gets 1.

Return JSON: {{"score": <int 1-5>, "reason": "<one sentence>"}}"""


def judge(client, question, reference, answer) -> dict:
    resp = config.with_retry(
        client.models.generate_content,
        model=config.JUDGE_MODEL,
        contents=JUDGE_PROMPT.format(question=question, reference=reference, answer=answer),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    try:
        return json.loads(resp.text)
    except (json.JSONDecodeError, TypeError):
        return {"score": None, "reason": f"Could not parse judge output: {resp.text!r}"}


def main():
    with open("eval/eval_set.json", encoding="utf-8") as f:
        cases = json.load(f)

    client = genai.Client()
    agent = EnergyAgent(client)
    rows = []

    for case in cases:
        print(f"[{case['id']}] {case['question']}")
        r = agent.ask(case["question"])
        used = {t["name"] for t in r.tool_calls}
        expected = set(case.get("expected_tools", []))
        tool_ok = expected.issubset(used)
        norm = lambda s: s.lower().replace(",", ".")   # treat 0,12 and 0.12 the same
        kw = case.get("must_include", [])
        keywords_ok = all(norm(k) in norm(r.answer) for k in kw)
        j = judge(client, case["question"], case["reference"], r.answer)
        rows.append({
            "id": case["id"], "question": case["question"], "answer": r.answer,
            "tools_used": sorted(used), "expected_tools": sorted(expected),
            "tool_ok": tool_ok, "keywords_ok": keywords_ok,
            "judge_score": j.get("score"), "judge_reason": j.get("reason"),
            "latency_s": r.latency_s, "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens, "cost_usd": r.cost_usd,
        })
        print(f"   tools={sorted(used)} tool_ok={tool_ok} keywords_ok={keywords_ok} "
              f"judge={j.get('score')} ({r.latency_s}s)")
        time.sleep(1)  # be gentle with free-tier rate limits

    n = len(rows)
    scores = [x["judge_score"] for x in rows if isinstance(x["judge_score"], (int, float))]
    summary = {
        "model": config.CHAT_MODEL,
        "cases": n,
        "tool_accuracy": round(sum(x["tool_ok"] for x in rows) / n, 2),
        "keyword_accuracy": round(sum(x["keywords_ok"] for x in rows) / n, 2),
        "avg_judge_score": round(sum(scores) / len(scores), 2) if scores else None,
        "avg_latency_s": round(sum(x["latency_s"] for x in rows) / n, 2),
        "avg_input_tokens": round(sum(x["input_tokens"] for x in rows) / n),
        "avg_output_tokens": round(sum(x["output_tokens"] for x in rows) / n),
    }
    costs = [x["cost_usd"] for x in rows if x["cost_usd"] is not None]
    if costs:
        summary["avg_cost_usd_per_question"] = round(sum(costs) / len(costs), 6)

    with open("eval/results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)

    lines = ["# Evaluation report", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "| id | tools ok | keywords ok | judge | latency (s) | judge reason |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {x['id']} | {'✅' if x['tool_ok'] else '❌'} | {'✅' if x['keywords_ok'] else '❌'} | "
              f"{x['judge_score']} | {x['latency_s']} | {x['judge_reason']} |" for x in rows]
    with open("eval/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nSaved eval/results.json and eval/report.md")


if __name__ == "__main__":
    main()
