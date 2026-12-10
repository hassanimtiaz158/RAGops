"""Bake model/network artefacts into the image so containers start offline.

Invoked once at build time with SERVICE set by the Dockerfile.  Runtime model
downloads are a classic cause of slow, flaky scale-outs and image drift.
"""
from __future__ import annotations

import os
import sys

SERVICE = os.environ.get("SERVICE", "")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
OCR_BACKEND = os.environ.get("OCR_BACKEND", "tesseract")


def main() -> None:
    if SERVICE == "embedding":
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name=EMBEDDING_MODEL)
        list(model.embed(["warmup"]))
        print(f"baked embedding model {EMBEDDING_MODEL}", flush=True)

    if SERVICE == "retrieval":
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        list(reranker.rerank("warmup", ["warmup"]))
        print(f"baked reranker {RERANK_MODEL}", flush=True)

    if SERVICE == "ingestion":
        import tiktoken

        tiktoken.get_encoding("cl100k_base").encode("warmup")
        if OCR_BACKEND == "rapidocr":
            from rapidocr_onnxruntime import RapidOCR

            RapidOCR()
            print("baked rapidocr models", flush=True)
        print("baked tokenizer artefacts", flush=True)

    if SERVICE == "generation":
        import tiktoken

        tiktoken.get_encoding("cl100k_base").encode("warmup")

    sys.stdout.write(f"prefetch complete for {SERVICE}\n")


if __name__ == "__main__":
    main()
