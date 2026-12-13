# Retrieval

Documents are split into chunks at paragraph boundaries. Each chunk is at most about 500 characters, and a paragraph longer than that is kept whole so no sentence is cut in half.

Each chunk is turned into a vector by the embedder. The default embedder is a hashing bag-of-words model. It is deterministic and needs no downloads, so tests and CI run offline. For higher-quality semantic search, swap in a sentence-transformers model with the same interface.

Search is exact cosine similarity. The vectors are unit length, so the dot product gives the similarity score. This is fast enough for tens of thousands of chunks. Larger collections would need an approximate index such as HNSW.

Retrieval quality is measured as recall at k: the share of evaluation questions whose expected document appears in the top k hits.
