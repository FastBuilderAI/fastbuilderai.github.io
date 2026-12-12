"""T2-RAGBench answers: FastMemory finds three pages, an AI model answers from them.

    pip install fastmemory==0.4.13 datasets numpy httpx huggingface_hub
    python t2_ragbench.py --out results/                 # the search: the top three pages for every question
    python t2_ragbench_answers.py answer results/ a.jsonl # costs about $3.50; needs a Hugging Face login with credit
    python t2_ragbench_answers.py score a.jsonl.gz        # scores saved answers, free

Model: gpt-oss-120b (CoreWeave, through Hugging Face), medium reasoning, temperature 0, one call per question.
The model and prompt were chosen on 600 training questions, 300 each from FinQA and TAT-DQA.
Metric: Number Match, the benchmark's own (1% tolerance; ignores sign and powers of ten).
"""
import ast
import gzip
import json
import math
import operator
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from datasets import load_dataset
from huggingface_hub import get_token

MODEL = "openai/gpt-oss-120b:coreweave"
SUBSETS = ("FinQA", "ConvFinQA", "TAT-DQA")
SYS = """You answer questions about company financial reports from the pages given. Several pages may be shown; pick the one that fits the company, year and line item in the question, and ignore the rest.

Work out the calculation, then end with one line:
FINAL: <expression>

The expression is a number from the page or plain arithmetic with + - * / and parentheses, e.g. FINAL: (678.3 - 925.43) / 925.43
Rules:
- Copy numbers exactly as printed, without $, commas, % or units. Do not convert millions to units.
- "Change" or "difference" between years: later minus earlier. "Percentage change": (later - earlier) / earlier * 100. "Average": the sum divided by the count.
- Numbers in parentheses in a table are negative. A dash means 0.
- Yes/no questions: 1 for yes, 0 for no. "Which year" questions: the year. "How many" questions: the count.
- Always give your best answer. Never leave FINAL empty."""


def prompt(docs, top, question):
    pages = []
    for i, page in enumerate(top[:3], 1):
        d = docs[page]
        # A company or year missing from the dataset is left out of the heading.
        company = "" if d.get("company_name") is None else d["company_name"]
        year = "" if d.get("report_year") is None else str(d["report_year"]).split(".")[0]
        pages.append(f'=== Page {i}: {company}, report year {year} ===\n{d["context"][:9000]}')
    return "\n\n".join(pages) + f"\n\nQuestion: {question}"


def ask(client, token, user):
    body = {"model": MODEL, "max_tokens": 4000, "temperature": 0, "reasoning_effort": "medium",
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}
    for attempt in range(5):
        try:
            r = client.post("https://router.huggingface.co/v1/chat/completions",
                            headers={"Authorization": "Bearer " + token}, json=body)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"].get("content") or ""
            if r.status_code in (400, 401, 402, 403, 404):
                raise SystemExit(f"{r.status_code} {r.text[:200]}")
        except (OSError, KeyError, ValueError, httpx.HTTPError):
            pass
        time.sleep(2 ** attempt)
    return None


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow}


def calculate(n):
    if isinstance(n, ast.Expression):
        return calculate(n.body)
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return float(n.value)
    if isinstance(n, ast.BinOp):
        a, b = calculate(n.left), calculate(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 20:
            raise ValueError
        return OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp):
        return OPS[type(n.op)](calculate(n.operand))
    raise ValueError


def parse(t):
    m=re.findall(r"FINAL\W*?:\s*(.+)",t or "")
    if not m:return None
    s=m[-1].replace("**","@@").replace("@@","").replace("×","*").replace("−","-").replace("–","-").replace("$","").replace("`","").replace("%","").strip(" .\\()[]" if m[-1].count("(")!=m[-1].count(")") else " .\\")
    s=re.sub(r"(?<=\d),(?=\d{3})","",s).split("=")[0]
    if s.lower().startswith("yes"):return 1.
    if s.lower().startswith("no"):return 0.
    try:
        v=calculate(ast.parse(s.strip(),mode="eval"));return v if isinstance(v,float) and math.isfinite(v) else None
    except Exception:
        x=re.match(r"\s*(-?\d+(?:\.\d+)?)",s);return float(x.group(1)) if x else None


def answer(text, subset):
    """FinQA and ConvFinQA store calculated percentages as fractions, TAT-DQA as percentages."""
    v = parse(text)
    if v is None or subset == "TAT-DQA":
        return v
    last = re.findall(r"FINAL\W*?:\s*(.+)", text)[-1]
    percent = re.search(r"(\*|×)\s*100(\.0*)?\W*$", last) or re.match(r"\W*100\s*(\*|×)", last)
    return v / 100 if percent else v


def number_match(prediction, truth, epsilon=1e-2):
    """Same rule as NumberMatch in https://github.com/uhh-hcds/encourage."""
    try:
        truth, prediction = abs(float(truth)), abs(float(prediction))
    except (ValueError, TypeError):
        return False
    if not (math.isfinite(truth) and math.isfinite(prediction)):
        return False
    if truth < epsilon:
        return prediction < epsilon
    if prediction < epsilon:
        return False
    q = prediction / truth
    q *= 0.1 ** math.floor(math.log10(q))
    if q > 5:
        q *= 0.1
    return abs(q - 1) < epsilon


def rows(subset):
    return [r for split in load_dataset("G4KMU/t2-ragbench", subset).values() for r in split]


def read(path):
    if not os.path.exists(path):
        return {}
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        return {a["id"]: a for a in map(json.loads, f)}


def run(search, out, limit=None):
    done, jobs, lock, token = read(out), [], threading.Lock(), get_token()
    for subset in SUBSETS:
        data, docs = rows(subset), {}
        for r in data:
            docs.setdefault(r["context_id"], r)
        top = {i: a["context_id"] for i, a in read(os.path.join(search, f"{subset}.jsonl")).items()}
        jobs += [(subset, r["id"], prompt(docs, top[r["id"]], r["question"]), top[r["id"]]) for r in data if r["id"] not in done][:limit]
    with httpx.Client(timeout=180) as client, open(out, "a") as f, ThreadPoolExecutor(40) as pool:
        def go(job):
            subset, qid, text, pages = job
            raw = ask(client, token, text)
            if raw is not None:
                with lock:
                    f.write(json.dumps({"id": qid, "subset": subset, "context_id": pages, "raw": raw}) + "\n")
                    f.flush()
        list(pool.map(go, jobs))


def score(path):
    answers, hits, total, res = read(path), 0, 0, {}
    for subset in SUBSETS:
        data = rows(subset)
        missing = sum(r["id"] not in answers for r in data)
        if missing:
            raise SystemExit(f"{subset}: {missing} questions unanswered, no score")
        h = sum(number_match(answer(answers[r["id"]]["raw"], subset), r["program_answer"]) for r in data)
        p = h / len(data)
        res[subset] = {"questions": len(data), "correct": h, "number_match": round(100 * p, 2),
                       "margin_95": round(196 * math.sqrt(p * (1 - p) / len(data)), 2)}
        hits, total = hits + h, total + len(data)
    return {"subsets": res, "weighted_number_match": round(100 * hits / total, 2)}


if __name__ == "__main__":
    if sys.argv[1] == "answer":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        print(json.dumps(score(sys.argv[2]), indent=1))
