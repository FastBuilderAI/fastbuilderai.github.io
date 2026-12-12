"""T2-RAGBench retrieval (https://t2ragbench.demo.hcds.uni-hamburg.de): find the page that answers a question.

Each subset is searched on its own, over all its pages, for all its questions. The company, ticker and year that the
dataset gives for each page are passed as labels. Metric: MRR@3, as in the benchmark.

The search's label weights were tuned on 1,200 training questions of FinQA and of TAT-DQA each (`tuning` below);
scores are also reported without them. ConvFinQA was not used for tuning.

    pip install fastmemory datasets numpy
    python benchmarks/t2_ragbench.py --out results/
"""
import argparse, json, os, random, string, time
from importlib.metadata import version

import fastmemory, numpy as np
from datasets import load_dataset

LABELS = {"company": "company_name", "ticker": "company_symbol", "year": "report_year"}


def name(i):
    """A source name without digits, so that it can't match a number in a question."""
    s = ""
    while True:
        s, i = string.ascii_lowercase[i % 26] + s, i // 26
        if not i:
            return f"q{s}q"


def score(ranks):
    r = np.array(ranks)
    m = np.where((r > 0) & (r <= 3), 1 / np.maximum(r, 1), 0)
    rng = np.random.default_rng(0)
    ci = np.percentile([m[rng.integers(0, len(m), len(m))].mean() for _ in range(2000)], [2.5, 97.5])
    return {"questions": len(r), "mrr@3": round(100 * m.mean(), 2), "ci95": [round(100 * x, 2) for x in ci],
            "recall@3": round(100 * float(((r > 0) & (r <= 3)).mean()), 2), "hit@1": round(100 * float((r == 1).mean()), 2)}


def run(subset, out):
    docs, questions = {}, []
    for split, rows in load_dataset("G4KMU/t2-ragbench", subset).items():
        for r in rows:
            docs.setdefault(r["context_id"], r)
            questions.append((r["id"], r["question"], r["context_id"], split))
    train = [q[0] for q in questions if q[3] == "train"]
    tuning = set(random.Random(5).sample(train, 1200)) if train else set()
    names = {name(i): c for i, c in enumerate(docs)}
    t = time.time()
    memory = fastmemory.SearchMemory([(d["context"], n, {k: str(d[f]) for k, f in LABELS.items() if d.get(f)}) for n, d in zip(names, docs.values())])
    build = time.time() - t
    ranks, held_out, ms = [], [], []
    with open(os.path.join(out, f"{subset}.jsonl"), "w") as f:
        for qid, q, gold, _ in questions:
            t = time.perf_counter()
            r = memory.search(q, 3)
            ms.append(1e3 * (time.perf_counter() - t))
            top = list(dict.fromkeys(names[h["id"].rsplit("_", 1)[0]] for h in json.loads(r)["hits"]))
            rank = top.index(gold) + 1 if gold in top else 0
            ranks.append(rank)
            if qid not in tuning:
                held_out.append(rank)
            f.write(json.dumps({"id": qid, "subset": subset, "context_id": top}) + "\n")
    res = {"pages": len(docs), "all": score(ranks), "held_out": score(held_out), "build_s": round(build, 1), "query_ms_p50": round(float(np.median(ms)), 2)}
    print(subset, res, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"fastmemory": version("fastmemory"), "subsets": {s: run(s, a.out) for s in ("FinQA", "ConvFinQA", "TAT-DQA")}}
    n = sum(r["all"]["questions"] for r in res["subsets"].values())
    res["weighted_mrr@3"] = round(sum(r["all"]["mrr@3"] * r["all"]["questions"] for r in res["subsets"].values()) / n, 2)
    print("weighted MRR@3", res["weighted_mrr@3"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
