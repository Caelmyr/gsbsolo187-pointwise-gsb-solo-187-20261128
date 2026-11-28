"""Minimal pytest stand-in so the regression suite runs on a stdlib-only interpreter.

When real pytest is installed it takes precedence; otherwise this module provides the
tiny subset of the pytest API used by tests/test_balance_witness.py.
"""
import inspect
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path


class Approx:
    def __init__(self, expected, rel=1e-9, abs_=1e-9):
        self.expected = expected
        self.tol = max(abs_, rel * abs(expected))

    def __eq__(self, other):
        return abs(other - self.expected) <= self.tol

    def __repr__(self):
        return f"approx({self.expected!r})"


def approx(expected, rel=1e-9, abs=1e-9):
    return Approx(expected, rel, abs)


@contextmanager
def raises(expected, match=None):
    try:
        yield
    except expected as exc:
        if match is not None and match not in str(exc):
            raise AssertionError(f"message {str(exc)!r} does not contain {match!r}") from exc
        return
    raise AssertionError(f"{expected.__name__} was not raised")


class _FixtureMarker:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        return self.func(*args)


def fixture(func=None, **_kwargs):
    if func is None:
        return lambda f: _FixtureMarker(f)
    return _FixtureMarker(func)


def main():
    import importlib.util

    test_path = Path(__file__).resolve().parent / "test_balance_witness.py"
    spec = importlib.util.spec_from_file_location("test_balance_witness", test_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tests = [(name, obj) for name, obj in vars(module).items()
             if inspect.isfunction(obj) and name.startswith("test_")]
    fixtures = {name: obj for name, obj in vars(module).items() if isinstance(obj, _FixtureMarker)}
    passed = failed = 0
    for name, func in tests:
        # Function-scoped fixtures: each test gets its own temporary directory, like pytest.
        with tempfile.TemporaryDirectory() as shared_tmp:
            tmp = Path(shared_tmp)
            kwargs = {}
            for param in inspect.signature(func).parameters:
                if param in fixtures:
                    if "tmp_path" in inspect.signature(fixtures[param].func).parameters:
                        kwargs[param] = fixtures[param](tmp)
                    else:
                        kwargs[param] = fixtures[param]()
            try:
                func(**kwargs)
                passed += 1
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
