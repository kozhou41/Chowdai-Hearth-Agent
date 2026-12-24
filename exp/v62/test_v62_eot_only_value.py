import pytest

from exp.v62.gpu_server import MixedWorker


@pytest.mark.parametrize("kinds,expected", [
    ("mm", "pp"), ("etz", "vvv"), ("emztm", "vpvvp"),
])
def test_route(kinds, expected):
    worker = object.__new__(MixedWorker)
    worker.encoders = {"p": None, "v": None}
    worker.value_models = {"p": "v"}
    worker._predict_v62 = lambda model, op, rows: [(model, r["id"]) for r in rows]
    rows = [dict(id=i, ev_src=[1] if k == "e" else [], played=[1] if k == "t" else [],
                 tok_zone=[6 if k == "z" else 3]) for i, k in enumerate(kinds)]
    for enabled, targets in [(True, expected), (False, "v" * len(rows))]:
        worker.v62_eot_only_value = enabled
        assert worker.predict("p", 0, None, 2, rows) == list(zip(targets, range(len(rows))))
