"""LongMemEval-S session search: is every session needed for the answer in the top five?

    pip install fastmemory==0.4.13 rank-bm25 numpy
    curl -LO https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
    python longmemeval_s.py longmemeval_s_cleaned.json results.json

Scores the 470 questions that have an answer (the 30 "never discussed" ones are left out).
Sessions are indexed under neutral ids, because the dataset's own ids give away the evidence.
FastMemory also gets each session's date as a label. BM25 is plain, without stemming.
"""
import hashlib
import json
import re
import string
import sys
from collections import Counter
from importlib.metadata import version
from math import comb, sqrt
from multiprocessing import Pool

import fastmemory
import numpy as np
from rank_bm25 import BM25Okapi

K = 5


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def neutral(i):
    return "q" + string.ascii_lowercase[i // 26] + string.ascii_lowercase[i % 26] + "q"


def run(item):
    ids, question = item["haystack_session_ids"], item["question"]
    texts = ["\n\n".join(f'{t["role"]}: {t["content"]}' for t in s) for s in item["haystack_sessions"]]
    scores = BM25Okapi([words(t) for t in texts]).get_scores(words(question))
    bm25 = [ids[i] for i in np.argsort(-scores, kind="stable")[:K]]

    names = {neutral(i): s for i, s in enumerate(ids)}
    memory = fastmemory.SearchMemory([
        (text, neutral(i), {"date": date[:10].replace("/", "-")})
        for i, (text, date) in enumerate(zip(texts, item["haystack_dates"]))
    ])
    found = []
    for hit in json.loads(memory.search(question, 40))["hits"]:
        session = names[hit["id"].rsplit("_", 1)[0]]
        if session not in found:
            found.append(session)
    gold = set(item["answer_session_ids"])
    return {"id": item["question_id"], "type": item["question_type"],
            "fastmemory": gold <= set(found[:K]), "bm25": gold <= set(bm25)}


def main():
    raw = open(sys.argv[1], "rb").read()
    items = [x for x in json.loads(raw) if not x["question_id"].endswith("_abs")]
    with Pool(4) as pool:
        rows = pool.map(run, items, chunksize=4)
    n, total = len(rows), {m: sum(r[m] for r in rows) for m in ("fastmemory", "bm25")}
    only_fm = sum(r["fastmemory"] and not r["bm25"] for r in rows)
    only_bm = sum(r["bm25"] and not r["fastmemory"] for r in rows)
    d = only_fm + only_bm
    p = min(1.0, 2 * sum(comb(d, i) for i in range(min(only_fm, only_bm) + 1)) / 2 ** d)
    rate = total["fastmemory"] / n
    summary = {
        "benchmark": "LongMemEval-S (cleaned), session level", "metric": "recall_all@5",
        "status": "self-reported", "fastmemory_version": version("fastmemory"),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(), "questions": n,
        "fastmemory": {"hits": total["fastmemory"], "percent": round(100 * rate, 1),
                       "margin_95": round(196 * sqrt(rate * (1 - rate) / n), 1)},
        "bm25": {"hits": total["bm25"], "percent": round(100 * total["bm25"] / n, 1)},
        "only_fastmemory": only_fm, "only_bm25": only_bm, "mcnemar_p": round(p, 3),
        "by_type": {t: {"questions": c, **{m: sum(r[m] for r in rows if r["type"] == t) for m in total}}
                    for t, c in sorted(Counter(r["type"] for r in rows).items())},
    }
    print(json.dumps(summary, indent=2))
    json.dump({**summary, "per_question": rows}, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
