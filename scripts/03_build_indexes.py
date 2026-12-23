"""Embed every passage with bge-small (CPU, ~10-25 min). Saves artifacts/dense.npy. Safe to resume only by re-running."""
import json, sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sentence_transformers import SentenceTransformer
P = [json.loads(l) for l in open("artifacts/passages.jsonl", encoding="utf-8")]
m = SentenceTransformer("BAAI/bge-small-en-v1.5"); m.max_seq_length = 256
t = time.time()
E = m.encode([p["title"] + ". " + p["text"] for p in P], batch_size=32, normalize_embeddings=True, show_progress_bar=True)
np.save("artifacts/dense.npy", E)
print(f"dense index: {E.shape[0]} passages from {len({p['document_id'] for p in P})} records, {sum(len(p['text'].split()) for p in P)} words, {time.time()-t:.0f}s")
