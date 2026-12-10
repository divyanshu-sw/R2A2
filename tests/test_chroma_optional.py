"""Opt-in backend contract test; deterministic embeddings avoid downloads."""
import os
import hashlib
import re
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("R2A2_TEST_CHROMA") != "1",
                                reason="Set R2A2_TEST_CHROMA=1 for optional ChromaDB test")


class TestEmbedding:
    def __call__(self, input):
        vectors = []
        for text in input:
            vector = [0.0] * 32
            for token in re.findall(r"\w+", text.lower()):
                vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % 32] += 1.0
            vectors.append(vector)
        return vectors

    def name(self):
        return "test-lexical-embedding"

    def get_config(self):
        return {}

    def embed_query(self, input):
        return self(input)


def test_chroma_roundtrip_and_custom_embedding_survives_clear(tmp_path):
    pytest.importorskip("chromadb")
    from r2a2.belief_memory import MemoryStore, MemoryEntry
    store = MemoryStore(str(tmp_path / "chroma"), embedding_function=TestEmbedding())
    store.store(MemoryEntry(memory_id="first", content="workspace logs"))
    assert store.query("workspace logs")[0][0].memory_id == "first"
    store.clear()
    store.store(MemoryEntry(memory_id="second", content="archive file"))
    assert store.query("archive file")[0][0].memory_id == "second"
