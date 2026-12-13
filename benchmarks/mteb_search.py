"""FastMemory on MTEB search tasks, scored by MTEB's own evaluator.

    pip install fastmemory==0.4.13 mteb
    python mteb_search.py LEMBQMSumRetrieval GerDaLIRSmall

FastMemory runs with default settings and no tuning. Each document is indexed as its title and text, and documents are
ranked by their best paragraph. Results are written to results/ in MTEB's format, rankings to predictions/.
"""
import json
import string
import sys
from importlib.metadata import version

import fastmemory
import mteb
from mteb.models.model_meta import ModelMeta


def neutral(i):
    """A source name without digits, so that it can't match a number in a query."""
    s = ""
    while True:
        s, i = string.ascii_lowercase[i % 26] + s, i // 26
        if not i:
            return f"q{s}q"


class FastMemorySearch:
    def index(self, corpus, *, task_metadata, hf_split, hf_subset, encode_kwargs, num_proc=None, **kwargs):
        ids = list(corpus["id"])
        titles = corpus["title"] if "title" in corpus.column_names else [""] * len(ids)
        self.names = {neutral(i): d for i, d in enumerate(ids)}
        self.memory = fastmemory.SearchMemory(
            [("\n".join(x for x in (t or "", x) if x), n) for n, t, x in zip(self.names, titles, corpus["text"])])

    def search(self, queries, *, task_metadata, hf_split, hf_subset, top_k, encode_kwargs, top_ranked=None,
               num_proc=None, **kwargs):
        from mteb._create_dataloaders import _combine_queries_with_instruction_text
        out = {}
        for qid, q in zip(queries["id"], _combine_queries_with_instruction_text(queries)["text"]):
            found = {}
            for hit in json.loads(self.memory.search(q, max(3 * top_k, 100)))["hits"]:
                doc = self.names[hit["id"].rsplit("_", 1)[0]]
                found.setdefault(doc, float(hit["score"]))
                if len(found) >= top_k:
                    break
            out[qid] = found
        return out


def model():
    m = FastMemorySearch()
    m.mteb_model_meta = ModelMeta(
        loader=lambda *a, **k: m, name="FastBuilderAI/fastmemory", model_type=["sparse"], languages=None,
        open_weights=True, revision=version("fastmemory"), release_date=None, n_parameters=0,
        n_embedding_parameters=0, memory_usage_mb=None, embed_dim=None, license="mit", max_tokens=None,
        reference="https://pypi.org/project/fastmemory/", similarity_fn_name=None, framework=[],
        use_instructions=False, public_training_code=None, public_training_data=None, training_datasets=None)
    return m


if __name__ == "__main__":
    for task in sys.argv[1:]:
        result = mteb.evaluate(model(), mteb.get_tasks(tasks=[task]), cache=mteb.ResultCache(cache_path="results"),
                               prediction_folder="predictions")
        for r in result.task_results:
            for split, scores in r.scores.items():
                print(task, split, round(scores[0]["main_score"], 4))
