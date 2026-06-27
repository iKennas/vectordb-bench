# vectordb-bench

Compare Pinecone, Chroma, Qdrant, and pgvector on the same toy dataset:
insert throughput, recall@k, and average query latency. Backends are
in-memory simulators with realistic-ish per-call delays so you can run
everything offline.

I wrote this before picking a vector store for a side project and wanted
numbers that weren't marketing slides.

## Install

```bash
pip install -e .
```

## Run

```bash
vdbench run --dataset data/samples.json
vdbench run --dataset data/samples.json --json
vdbench run --dataset data/samples.json --backends chroma qdrant
```

Sample output:

```
dataset: data/samples.json  k=2

backend      insert_ms   recall@k   avg_q_ms
----------------------------------------------
pinecone          0.42     1.0000      0.065
chroma            0.28     1.0000      0.085
...
```

## Dataset format

`data/samples.json` has `vectors`, `queries` (each with `expect` ids), and `k`.
Swap in your own embeddings JSON with the same shape.

## Tests

```bash
pytest -q
```

## License

MIT
