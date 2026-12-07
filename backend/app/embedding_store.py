import hashlib
import math

from app import rag_store
from app.model_options import connection_for, model_entry
from app.research_store import content_hash


def input_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def profile_for(model):
    route = connection_for(model, "embedding")
    entry = model_entry(model, "embedding")
    config = {"provider": route["provider"], "model": route["api_model"],
              "endpoint_hash": content_hash(route["base_url"]), "revision": entry.get("embedding_revision", "1"),
              "preprocessing": "exact-text-v1", "dimensions": entry.get("dimensions")}
    return content_hash(config), config


async def cached_vectors(client, texts, stage):
    profile, config = profile_for(client.embedding_model)
    hashes = [input_hash(text) for text in texts]
    if not texts:
        return []
    known = await rag_store.cached_embeddings(profile, hashes)
    unique = dict(zip(hashes, texts, strict=True))
    pending = [digest for digest in unique if digest not in known]
    from app.job_execution import current_execution
    execution = current_execution.get()
    if execution is not None:
        async def plan():
            return pending
        # Keep the original paid batches on restart even after their vectors entered the cache.
        pending = await execution.step("embedding_plan:" + stage, [profile, hashes], plan)
    for start in range(0, len(pending), 20):
        batch = pending[start:start+20]
        vectors = await client._uncached_embed_texts([unique[digest] for digest in batch], stage=stage)
        if (len(vectors) != len(batch) or not vectors or not vectors[0]
            or any(len(v) != len(vectors[0]) or not all(math.isfinite(x) for x in v) or sum(x*x for x in v)==0 for v in vectors)):
            raise ValueError("Invalid embedding response dimensions or values")
        if config.get("dimensions") and len(vectors[0]) != config["dimensions"]:
            raise ValueError("Embedding response did not match configured dimensions")
        await rag_store.save_embeddings(profile, config, batch, vectors)
    # A concurrent writer's first canonical vector wins; never return an unpersisted variant.
    known = await rag_store.cached_embeddings(profile, hashes)
    return [known[digest] for digest in hashes]
