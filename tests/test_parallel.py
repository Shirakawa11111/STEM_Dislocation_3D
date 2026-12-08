import pytest

from stem3d import parallel


def square_and_print(value):
    print(f"task {value}")
    return value * value


def test_results_and_output_keep_input_order(monkeypatch, capsys):
    monkeypatch.setenv(parallel.WORKERS_ENV, "3")
    assert parallel.parallel_map(square_and_print, range(6)) == [0, 1, 4, 9, 16, 25]
    assert capsys.readouterr().out.split("\n")[:6] == [f"task {i}" for i in range(6)]
    parallel.shutdown()


def test_single_worker_runs_in_process(monkeypatch):
    monkeypatch.setenv(parallel.WORKERS_ENV, "1")
    seen = []
    assert parallel.parallel_map(seen.append, [1, 2]) == [None, None]
    assert seen == [1, 2]


def test_invalid_worker_count(monkeypatch):
    monkeypatch.setenv(parallel.WORKERS_ENV, "0")
    with pytest.raises(ValueError):
        parallel.configured_workers()
