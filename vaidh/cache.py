"""Task 5: a result cache whose key contains EVERYTHING that can change the answer:
client scope, the version hashes of the client's selected documents, method, query, filters and the index version.
So switching client, or selecting the corrected reply (new document hash), can never reuse another client's or an older copy's result."""
from __future__ import annotations
import hashlib, json

def make_key(client, doc_hashes, method, query, filters, index_version):
    blob = json.dumps({"client": client, "docs": sorted(doc_hashes or []), "method": method, "q": query, "f": filters, "idx": index_version}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

class SearchCache:
    def __init__(self): self.store = {}; self.hits = 0; self.misses = 0
    def get(self, key):
        if key in self.store: self.hits += 1; return self.store[key]
        self.misses += 1; return None
    def put(self, key, value): self.store[key] = value