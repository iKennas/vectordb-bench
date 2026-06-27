from vdbench.metrics import recall_at_k
from vdbench.runner import load_dataset, run_benchmark


def test_recall_at_k_partial_hit():
    assert recall_at_k(["a", "b", "c"], ["a", "x"], k=2) == 0.5


def test_recall_at_k_perfect():
    assert recall_at_k(["a", "b"], ["a", "b"], k=2) == 1.0


def test_run_benchmark_all_backends():
    report = run_benchmark("data/samples.json")
    assert len(report.results) == 4
    for r in report.results:
        assert r.recall_at_k == 1.0
        assert r.insert_ms >= 0
        assert r.avg_query_ms >= 0


def test_dataset_has_queries():
    data = load_dataset("data/samples.json")
    assert len(data["vectors"]) == 6
    assert len(data["queries"]) == 3
