from stem3d import BLAS_THREAD_VARIABLES
from stem3d.app.mo_workflow import worker_environment
from stem3d.parallel import WORKERS_ENV


def test_worker_is_single_threaded_by_default(monkeypatch, tmp_path):
    for name in BLAS_THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    environment = worker_environment(tmp_path)
    assert all(environment[name] == "1" for name in BLAS_THREAD_VARIABLES)


def test_worker_keeps_explicit_thread_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    environment = worker_environment(tmp_path, workers=3)
    assert environment["OPENBLAS_NUM_THREADS"] == "4"
    assert environment[WORKERS_ENV] == "3"
