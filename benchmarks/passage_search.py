"""Passage search benchmark: FastMemory against BM25, with and without stemming.

SQuAD v1.1 validation: the same seeded sample and query variants as MahaBodi's public
`research/bench_retrieval_fastmemory.py`. Metric: recall@5 of the question's paragraph.
BEIR test sets: nDCG@10 and recall@10 on the standard test queries.

    pip install fastmemory datasets rank_bm25 PyStemmer numpy
    python benchmarks/passage_search.py --out results.json
"""
import argparse, json, math, platform, random, re, time
from importlib.metadata import version

import fastmemory, numpy as np, Stemmer
from datasets import load_dataset
from rank_bm25 import BM25Okapi

STOP = set("the a an of in on to for is was what which who whom when where why how did does do are were by with from as at that this".split())
SOURCE = re.compile(r"p_(\d+)_")
stemmer = Stemmer.Stemmer("english")


def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def stemmed(s):
    return stemmer.stemWords([t for t in toks(s) if t not in STOP])


def drop(w, rng):
    i = rng.randrange(1, len(w) - 1)
    return w[:i] + w[i + 1:]


def typo(q, rng):
    words = [w for w in re.findall(r"[A-Za-z]+", q) if len(w) >= 5]
    if not words:
        return q
    w = rng.choice(words)
    return q.replace(w, drop(w, rng), 1)


def typo_all(q, rng):
    return re.sub(r"[A-Za-z]+", lambda m: drop(m.group(0), rng) if len(m.group(0)) >= 5 else m.group(0), q)


def keywords(q):
    return " ".join(sorted({w for w in toks(q) if w not in STOP}, key=lambda w: (-len(w), w))[:2])


def mcnemar(a, b):
    """Exact paired test: (only a hit, only b hit, two-sided p)."""
    x, y = sum(i and not j for i, j in zip(a, b)), sum(j and not i for i, j in zip(a, b))
    n = x + y
    return x, y, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0


def systems(docs):
    t = time.time()
    memory = fastmemory.SearchMemory([(d, f"p{i}") for i, d in enumerate(docs)])
    build = round(time.time() - t, 2)

    def fm(q, k):
        r, out = json.loads(memory.search(q, k)), []
        for h in r["hits"] if r["matched"] else []:
            i = int(SOURCE.match(h["id"]).group(1))
            if i not in out:
                out.append(i)
        return out

    def bm25(analyse):
        ix = BM25Okapi([analyse(d) for d in docs])

        def run(q, k):
            s = ix.get_scores(analyse(q))
            return [int(i) for i in np.argsort(-s, kind="stable")[:k]]
        return run
    return build, memory, {"fastmemory": fm, "bm25": bm25(toks), "bm25_stemmed": bm25(stemmed)}


def squad(paragraphs, questions):
    paras, index, qs = [], {}, []
    for r in load_dataset("rajpurkar/squad", split="validation").shuffle(seed=0):
        c = r["context"]
        if c not in index:
            if len(paras) >= paragraphs:
                continue
            index[c] = len(paras)
            paras.append(c)
        qs.append((r["question"], index[c]))
    qs = random.Random(0).sample(qs, min(questions, len(qs)))
    gold = [g for _, g in qs]
    kw = [keywords(q) for q, _ in qs]
    rng = random.Random
    variants = {
        "clean": [q for q, _ in qs],
        "typo_one_word": [typo(q, rng(i)) for i, (q, _) in enumerate(qs)],
        "typo_all_long_words": [typo_all(q, rng(i)) for i, (q, _) in enumerate(qs)],
        "keywords": kw,
        "keywords_typo": [typo_all(k, rng(i)) for i, k in enumerate(kw)],
    }
    build, memory, runs = systems(paras)
    out = {"paragraphs": len(paras), "questions": len(qs), "build_s": build, "variants": {}}
    for name, queries in variants.items():
        hits = {s: [g in run(q, 5)[:5] for q, g in zip(queries, gold)] for s, run in runs.items()}
        ms = []
        for q in queries:
            t = time.perf_counter()
            memory.search(q, 5)
            ms.append(1e3 * (time.perf_counter() - t))
        row = {s: round(sum(h) / len(h), 4) for s, h in hits.items()}
        row["query_ms_p50"], row["query_ms_p95"] = (round(float(np.percentile(ms, p)), 3) for p in (50, 95))
        for s in ("bm25", "bm25_stemmed"):
            row["vs_" + s] = mcnemar(hits["fastmemory"], hits[s])
        out["variants"][name] = row
        print(f"squad {len(paras)} {name}: {row}", flush=True)
    return out


def beir(name):
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    text = {r["_id"]: r["text"] for r in load_dataset(f"BeIR/{name}", "queries", split="queries")}
    rel = {}
    for r in load_dataset(f"BeIR/{name}-qrels", split="test"):
        if r["score"] > 0:
            rel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = r["score"]
    ids = [str(i) for i in corpus["_id"]]
    build, memory, runs = systems([f"{t}. {x}" if t else x for t, x in zip(corpus["title"], corpus["text"])])
    out = {"documents": len(ids), "queries": len(rel), "build_s": build}
    per = {}
    for s, run in runs.items():
        nd, rc, t = [], [], time.time()
        for q, want in rel.items():
            top = [ids[i] for i in run(text[q], 10)[:10]]
            dcg = sum(want.get(d, 0) / math.log2(i + 2) for i, d in enumerate(top))
            ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(want.values(), reverse=True)[:10]))
            nd.append(dcg / ideal)
            rc.append(sum(d in want for d in top) / len(want))
        per[s] = np.array(nd)
        out[s] = {"ndcg@10": round(float(np.mean(nd)), 4), "recall@10": round(float(np.mean(rc)), 4), "ms_per_query": round(1e3 * (time.time() - t) / len(rel), 2)}
    rng = np.random.default_rng(0)
    for s in ("bm25", "bm25_stemmed"):
        d = per["fastmemory"] - per[s]
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        out["ndcg_diff_vs_" + s] = [round(float(x), 4) for x in (d.mean(), *np.percentile(boot, [2.5, 97.5]))]
    print(f"beir {name}: {out}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--beir", nargs="*", default=["scifact", "nfcorpus", "fiqa"])
    a = ap.parse_args()
    res = {"fastmemory": version("fastmemory"), "rank_bm25": version("rank_bm25"), "machine": platform.platform(), "cpu": platform.processor(),
           "squad": [squad(300, 600), squad(2000, 2000)], "beir": {n: beir(n) for n in a.beir}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
