"""Phase 0 tests for diagnostic Span rendering and structured JSON output."""

import json

from core.errors import (
    AffineResourceError,
    CompactionSafetyError,
    MnemoRuntimeError,
    RegionIsolationError,
    Span,
    VersionMismatchError,
)


def test_span_merge_orders_bounds():
    a = Span("demo.mn", 2, 5, 2, 10)
    b = Span("demo.mn", 2, 12, 3, 4)
    merged = b.merge(a)
    assert merged == Span("demo.mn", 2, 5, 3, 4)


def test_diagnostic_render_with_caret_and_hint():
    src = "let x = split(b, 0.5);\nlet y = split(b, 0.5);\n"
    err = AffineResourceError(
        "budget variable 'b' was already consumed",
        span=Span("demo.mn", 2, 15, 2, 16),
        source=src,
        expected="live affine Budget",
        actual="consumed Budget (moved at line 1)",
        fix_hint="use carve(b, ...) for scoped borrowing or pass a fresh split handle",
    )
    rendered = err.render()
    assert "AffineResourceError[E2010]" in rendered
    assert "--> demo.mn:2:15" in rendered
    assert "2 | let y = split(b, 0.5);" in rendered
    assert "              ^" in rendered
    assert "hint:     use carve(b, ...)" in rendered


def test_diagnostic_json_is_machine_readable():
    err = VersionMismatchError(
        "witness version v1 does not match state version v2",
        span=Span("test.mn", 10, 5, 10, 20),
        expected="Witness<v2, r0>",
        actual="Witness<v1, r0>",
        fix_hint="re-run verification on the updated candidate snapshot",
    )
    data = json.loads(err.to_json())
    assert data["code"] == "E2011"
    assert data["category"] == "VersionMismatchError"
    assert data["exit_code"] == 1
    assert data["span"] == {
        "file": "test.mn",
        "line": 10,
        "col": 5,
        "end_line": 10,
        "end_col": 20,
    }
    assert data["expected"] == "Witness<v2, r0>"
    assert data["fix_hint"].startswith("re-run")


def test_error_exit_codes():
    assert RegionIsolationError("x").exit_code == 1
    assert CompactionSafetyError("x").exit_code == 1
    assert MnemoRuntimeError("x").exit_code == 2
