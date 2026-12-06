"""rag.py -- chunking, Chroma vector store, retrieval, grounded answering and the evaluation of Part D task 4."""
import glob
import os
import re

import pandas as pd

import llm_client as lc
import mock_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED = ("POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks starting every size-overlap characters; a start is used only while start + overlap < len(text)."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_chunks(size=400, overlap=60):
    """Chunk the five policy files; return a list of dicts with id, source, chunk number and text."""
    out = []
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        name = os.path.basename(path)
        text = open(path).read().strip()
        for i, c in enumerate(chunk_text(text, size, overlap)):
            out.append({"id": f"{name}::{i}", "source": name, "chunk": i, "text": c})
    return out


def make_embedder():
    """SentenceTransformer MiniLM if available (EMBEDDER=st, default), else Chroma's ONNX MiniLM (EMBEDDER=onnx)."""
    from chromadb.utils import embedding_functions
    if os.environ.get("EMBEDDER", "st") == "onnx":
        return embedding_functions.ONNXMiniLM_L6_V2(), "ONNXMiniLM_L6_V2"
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"), "SentenceTransformer"


class Index:
    """An in-memory Chroma collection (cosine distance) over the policy chunks."""

    def __init__(self, size=400, overlap=60, name=None):
        """Chunk, embed and store the policy files."""
        import chromadb
        self.chunks = load_chunks(size, overlap)
        ef, self.embedder_name = make_embedder()
        client = chromadb.Client()
        name = name or f"policies_{size}_{overlap}"
        try:
            self.col = client.create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})
        except TypeError:                                   # older chromadb: configuration= not supported
            self.col = client.create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
        self.col.add(ids=[c["id"] for c in self.chunks], documents=[c["text"] for c in self.chunks],
                     metadatas=[{"source": c["source"], "chunk": c["chunk"]} for c in self.chunks])

    def retrieve(self, query, k=3):
        """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
        r = self.col.query(query_texts=[query], n_results=k)
        return [{"source": m["source"], "similarity": 1 - d, "text": t}
                for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def keyword_top1(question, files_text):
    """Keyword baseline: the policy file sharing most non-stop-words with the question (ties: alphabetical first)."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best, bs = None, -1
    for name in sorted(files_text):
        s = len(q & (set(re.findall(r"[a-z]+", files_text[name].lower())) - mock_llm.STOP))
        if s > bs:
            best, bs = name, s
    return best


def format_context(hits):
    """Each chunk preceded by [<file name>] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, retrieve, threshold, grounded=True):
    """Grounded answer: below the threshold return FALLBACK without calling the model; else ask with the retrieved context."""
    hits = retrieve(question, 3)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK, []
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    msgs = [{"role": "system", "content": GROUNDED if grounded else UNGROUNDED}, {"role": "user", "content": user}]
    return lc.call_llm(msgs), [h["source"] for h in hits]


def has_fact(text, fact):
    """Whitespace-insensitive containment check of the expected fact."""
    return " ".join(fact.split()).lower() in " ".join(text.split()).lower()


def evaluate(retrieve, label, threshold=None, write_csv=None):
    """Retrieval evaluation, calibration and grounded/ungrounded answering over the 16 questions."""
    ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    files_text = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(POLICY_DIR, "*.txt"))}
    ans = ev[ev.expected_file != ""]
    un = ev[ev.expected_file == ""]
    top = {q: retrieve(q, 3) for q in ev.question}
    hit3 = sum(any(h["source"] == f for h in top[q]) for q, f in zip(ans.question, ans.expected_file))
    hit1 = sum(top[q][0]["source"] == f for q, f in zip(ans.question, ans.expected_file))
    sa = [top[q][0]["similarity"] for q in ans.question]
    su = [top[q][0]["similarity"] for q in un.question]
    kb = sum(keyword_top1(q, files_text) == f for q, f in zip(ans.question, ans.expected_file))
    print(f"[{label}] top-3 file hits {hit3}/12 | top-1 file {hit1}/12 | answerable top-1 sim {min(sa):.3f}..{max(sa):.3f} "
          f"(mean {sum(sa) / len(sa):.3f}) | unanswerable {[round(s, 3) for s in su]} | keyword baseline {kb}/12")
    in_top3 = sum(any(has_fact(h["text"], fact) for h in top[q]) for q, fact in zip(ans.question, ans.expected_fact))
    thr = threshold if threshold is not None else (min(sa) + max(su)) / 2
    print(f"[{label}] threshold {thr:.3f} | window between ranges {min(sa) - max(su):.3f} | expected fact in top-3 chunks {in_top3}/12")
    mock_llm.reset()
    rows, g_ok, fb = [], 0, 0
    for _, r in ev.iterrows():
        g, _ = answer(r.question, retrieve, thr, True)
        u, _ = answer(r.question, retrieve, thr, False)
        if r.expected_file:
            g_ok += has_fact(g, r.expected_fact)
        else:
            fb += g == FALLBACK
        rows.append({"question": r.question, "expected_file": r.expected_file, "top1_source": top[r.question][0]["source"],
                     "top1_similarity": round(top[r.question][0]["similarity"], 4),
                     "hit_at_3": any(h["source"] == r.expected_file for h in top[r.question]) if r.expected_file else "",
                     "grounded_answer": " ".join(g.split()), "ungrounded_answer": u})
    print(f"[{label}] grounded answers containing the expected fact {g_ok}/12 | unanswerable given fallback {fb}/4 | "
          f"distinct ungrounded answers {len({x['ungrounded_answer'] for x in rows})}")
    if write_csv:
        pd.DataFrame(rows).to_csv(write_csv, index=False)
    return thr


def main():
    """Chunk counts, the 400/60 evaluation (writes rag_eval.csv) and the 200/30 comparison."""
    for size, ov in [(400, 60), (200, 30)]:
        ch = load_chunks(size, ov)
        per = pd.Series([c["source"] for c in ch]).value_counts().sort_index().to_dict()
        print(f"chunk size {size}/{ov}: {len(ch)} chunks {per}")
    idx = Index(400, 60)
    print("embedder:", idx.embedder_name)
    thr = evaluate(idx.retrieve, "400/60", write_csv="outputs/rag_eval.csv")
    idx2 = Index(200, 30)
    evaluate(idx2.retrieve, "200/30", threshold=thr)


if __name__ == "__main__":
    main()
