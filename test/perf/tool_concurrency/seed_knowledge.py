"""Fill a bench home's knowledge library with N chunks. Child of mixbench.py (throwaway, one measurement).

KIROCREW_HOME names the home. argv: chunk count, memory.db to read text from.
Vectors are random unit vectors of the embedder's width, stamped with the
embedder's own signature, so the gateway's vector leg scans them like real rows.
"""

from __future__ import annotations

import math
import random
import sqlite3
import sys
from pathlib import Path

from kiro_crew.config.loader import config_dir
from kiro_crew.knowledge.embedder import (
    create_embedder_from_config,
    embedder_signature,
    floats_to_bytes,
)
from kiro_crew.knowledge.store import KnowledgeStore


def main() -> None:
    chunks, memdb = int(sys.argv[1]), sys.argv[2]
    with sqlite3.connect(f"file:{memdb}?mode=ro", uri=True) as conn:
        texts = [
            r[0]
            for r in conn.execute(
                "SELECT text FROM memory_items WHERE kind='episode' AND text!='' LIMIT 5000"
            )
        ]
    path = Path(config_dir()) / "workspace" / "knowledge" / "knowledge.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    store = KnowledgeStore(str(path))
    emb = create_embedder_from_config({})
    sig, dim = embedder_signature(emb), emb.dim
    rng = random.Random(7)
    sources = [store.add_source(f"Bench docs {n}", "local_folder", f"/bench/{n}") for n in range(4)]
    for n in range(chunks):
        vec = [rng.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        text = texts[n % len(texts)] if texts else f"chunk {n}"
        item = store.add_item(
            f"doc {n}",
            text[:1500],
            "chunk",
            sources[n % 4],
            chunk_index=n,
            embedding=floats_to_bytes([v / norm for v in vec]),
        )
        store.db.execute("UPDATE items SET embedding_sig = ? WHERE id = ?", (sig, item))
    store.db.commit()
    count = store.db.execute("SELECT COUNT(*) FROM items WHERE embedding IS NOT NULL").fetchone()
    print(f"seeded knowledge: {count[0]} chunks, dim {dim}, sig {sig}", flush=True)


if __name__ == "__main__":
    main()
