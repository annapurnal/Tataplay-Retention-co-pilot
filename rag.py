"""Chunk, embed, retrieve, ground, and evaluate policy answers."""

import os
import re

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm


POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks with fixed character starts."""
    chunks = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunk = text[start:start + size]
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def build_collection(size=400, overlap=60, name="policy_chunks"):
    """Build an in-memory cosine-similarity Chroma collection."""
    chroma = chromadb.Client()
    embedding = embedding_functions.ONNXMiniLM_L6_V2()
    collection = chroma.get_or_create_collection(
        name=name,
        embedding_function=embedding,
        metadata={"hnsw:space": "cosine"},
    )

    ids = []
    documents = []
    metadatas = []
    chunk_counts = {}
    for filename in sorted(os.listdir(POLICY_DIR)):
        if not filename.endswith(".txt"):
            continue
        with open(os.path.join(POLICY_DIR, filename), "r", encoding="utf-8") as source:
            text = source.read()
        chunks = chunk_text(text, size=size, overlap=overlap)
        chunk_counts[filename] = len(chunks)
        for index, chunk in enumerate(chunks):
            ids.append(f"{filename}::{index}")
            documents.append(chunk)
            metadatas.append({"source": filename, "chunk": index})
    if collection.count() == 0:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection, chunk_counts


def retrieve(collection, query, k=3):
    """Return source, 1-distance similarity, and text for top matches."""
    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        matches.append({
            "source": metadata["source"],
            "similarity": 1.0 - distance,
            "text": document,
        })
    return matches


def keyword_baseline(question, policy_files):
    """Return the policy file with the most keyword matches."""
    stop = mock_llm.STOP
    words = set(re.findall(r"[a-z]+", question.lower())) - stop
    counts = {}
    for filename in policy_files:
        path = os.path.join(POLICY_DIR, filename)
        text = open(path, "r", encoding="utf-8").read()
        policy_words = set(re.findall(r"[a-z]+", text.lower())) - stop
        counts[filename] = len(words & policy_words)
    return sorted(counts, key=lambda name: (-counts[name], name))[0]


def answer(collection, threshold, question):
    """Answer from retrieved context or return the exact fallback."""
    matches = retrieve(collection, question, k=3)
    if matches[0]["similarity"] < threshold:
        return FALLBACK, matches

    context = "\n\n".join(
        f"[{match['source']}]\n{match['text']}" for match in matches
    )
    user_message = f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    system_message = (
        "POLICY ASSISTANT. Answer using only the context below. "
        "If the context is insufficient, say it does not have enough information."
    )
    answer_text = call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ])
    return answer_text, matches


def main():
    """Evaluate retrieval and write grounded RAG results."""
    os.makedirs("outputs", exist_ok=True)
    collection, chunk_counts = build_collection()
    print("400/60 chunk counts:", chunk_counts)

    evaluation = pd.read_csv("data/raw/policy_eval.csv")
    policy_files = sorted(
        filename for filename in os.listdir(POLICY_DIR)
        if filename.endswith(".txt")
    )

    answerable = []
    unanswerable = []
    top3_hits = 0
    top1_hits = 0
    keyword_hits = 0
    rows = []

    mock_llm.reset()
    for _, row in evaluation.iterrows():
        question = str(row["question"])
        expected = "" if pd.isna(row["expected_file"]) else str(row["expected_file"])
        matches = retrieve(collection, question, k=3)
        top1 = matches[0]
        hit3 = expected in [match["source"] for match in matches]
        top3_hits += int(hit3)
        top1_hits += int(top1["source"] == expected)

        if expected.lower() not in ("", "none", "unanswerable", "n/a"):
            answerable.append(top1["similarity"])
            keyword_hits += int(keyword_baseline(question, policy_files) == expected)
        else:
            unanswerable.append(top1["similarity"])

        grounded, grounded_matches = answer(
            collection,
            threshold=0.32,
            question=question,
        )
        ungrounded = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ])
        rows.append({
            "question": question,
            "expected_file": expected,
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "hit_at_3": hit3,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded,
        })

    pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)

    small_collection, small_counts = build_collection(
        size=200,
        overlap=30,
        name="small_policy_chunks",
    )
    small_fact_hits = 0
    small_answer_hits = 0
    for _, row in evaluation.iterrows():
        expected = "" if pd.isna(row["expected_file"]) else str(row["expected_file"])
        if expected.lower() in ("", "none", "unanswerable", "n/a"):
            continue
        question = str(row["question"])
        matches = retrieve(small_collection, question, k=3)
        expected_fact = str(row.get("answer", row.get("expected_fact", ""))).strip()
        if expected_fact and any(expected_fact.lower() in m["text"].lower() for m in matches):
            small_fact_hits += 1
        grounded, _ = answer(small_collection, 0.32, question)
        if expected_fact and expected_fact.lower() in grounded.lower():
            small_answer_hits += 1

    print("Answerable top1 range:", min(answerable), max(answerable))
    print("Answerable top1 mean:", sum(answerable) / len(answerable))
    print("Unanswerable top1 values:", unanswerable)
    print("Top3 hits:", top3_hits)
    print("Top1 hits:", top1_hits)
    print("Keyword baseline hits:", keyword_hits)
    print("Small chunk count:", sum(small_counts.values()))
    print("Small top-3 fact hits:", small_fact_hits)
    print("Small grounded fact hits:", small_answer_hits)


if __name__ == "__main__":
    main()
