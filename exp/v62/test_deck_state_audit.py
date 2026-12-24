"""Integration tests for the Legend18 statefix engine and patched tokenizer."""

import json
import shutil
import subprocess
import sys

import pytest

from exp.v62 import audit_decks_pipeline as audit


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    engine = audit.ROOT / "exp/bin/fasterstone-statefix-1218/Experiment.dll"
    if not engine.is_file() or not audit.STATEFIX_TOKENIZER.is_file() or not shutil.which(str(audit.DOTNET)):
        pytest.skip("Requires the frozen statefix engine, patched tokenizer and .NET")
    out = tmp_path_factory.mktemp("legend18")
    command = [sys.executable, audit.__file__, "--out-dir", out, "--engine-dll", engine,
               "--tokenizer", audit.STATEFIX_TOKENIZER, "--strict"]
    subprocess.run(command, cwd=audit.ROOT, check=True)
    report = audit.read_json(out / "audit_report.json")
    assert (out / "AUDIT_REPORT.md").is_file()
    with (out / "samples.jsonl").open(encoding="utf-8-sig") as stream:
        ids = [json.loads(line)["CardId"] for line in stream]
    expected = {c["card_id"] for d in report["decks"] for c in d["cards"]}
    assert len(ids) == len(expected) and set(ids) == expected
    assert {p["card_id"] for p in report["probes"]} == expected
    return report


def test_all_decks_resolve_and_play(baseline):
    names = audit.read_json(audit.ROOT / "exp/standard-decks-legend18.json")
    assert len(baseline["decks"]) == len(names) == 18
    assert {d["name"] for d in baseline["decks"]} == set(names)
    for deck in baseline["decks"]:
        assert deck["valid"] and deck["size"] == sum(c["count"] for c in deck["cards"]) > 0
        assert all(c["implemented"] and c["card_id"] for c in deck["cards"])
        assert deck["games"] == 2 and deck["steps"] > 0 and deck["errors"] == 0


def test_live_tensor_coverage(baseline):
    stats = baseline["encoder"]
    assert stats["encoded"] == stats["samples"] == len(baseline["probes"]) > 0
    assert stats["oov_ids"] == []
    assert 0 < stats["max_seq_len"] <= 1024
    assert 0 < stats["max_refs"] <= 192
    assert 0 < stats["max_entities"] < 128
    assert not [f for f in baseline["findings"] if f["code"] == "TOKENIZER_OOV"]


def test_live_regressions(baseline):
    findings = baseline["findings"]
    assert not [f for f in findings if f["severity"] == "ERROR"]
    assert not [f for f in findings if f["code"] in {
        "TOKENIZER_GARBLED_PROMPT", "DROPPED_COMPLETED_RITUALS_COUNTER"}]
    skipped = {p["card_id"] for p in baseline["probes"] if p["status"] == "conditional_skip"}
    assert skipped <= {"BE_017", "CORE_RLK_567", "CATA_489"}
    assert skipped == {f["card_id"] for f in findings if f["code"] == "PROBE_CONDITIONAL_SKIP"}
    assert all(f["count"] > 0 and f["phases"] for f in findings)


def test_oracle_controls(baseline):
    detected = set(baseline["oracle_controls"])
    assert {"HAND_STATE_MISMATCH", "BOARD_STATE_MISMATCH", "ACTION_ENCODING_ERROR",
            "SECRET_LEAK", "DROPPED_SECONDARY_HEROPOWER", "DROPPED_OBJECTIVE_REMAINING",
            "DROPPED_DELAYED_SPELL_TRIGGER", "DROPPED_SECRETZONE_OBJECTIVE",
            "DROPPED_HEROPOWER_SCRIPTDATA", "DROPPED_TURNQUEUE_REMAINING",
            "EFFECT_CAP_OVERFLOW", "COMP_CAP_OVERFLOW", "PAYLOAD_VISIBILITY_GAP",
            "DROPPED_COMPLETED_RITUALS_COUNTER", "STATIC_COUNTDOWN_NOT_UPDATED"} <= detected


@pytest.mark.parametrize("prompt", [
    "GAMEPLAY_ASPROXY", "Deal $3 damage", "@spelldmg", "~", "Deal / Upgraded: damage",
    "In / Upgraded: turns", "Steal / Upgraded: Health", "Lasts / Upgraded: turns",
    "Summon a / Upgraded:", "Deal 1 damage / Upgraded:",
])
def test_malformed_prompt(prompt):
    assert audit.garbled_prompt(prompt)


def test_valid_upgrade():
    assert not audit.garbled_prompt("Deal 3 damage. / Upgraded: Deal 5 damage.")


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_tensor_and_fallback_id(tmp_path, value):
    row = dict(CardId="missing", Deck="fixture", Seat=1, EventsSeat1=[], EventCursor=0,
               Phase="BEFORE", Actions=[], State=dict(Dense128=[value] * 128, Tokens=[],
                                                     OwnDeck=[dict(Id="missing", Count=1)], OppPlayed=[]))
    samples = tmp_path / "samples.jsonl"
    samples.write_text(json.dumps(row), encoding="utf-8")
    tok = audit.V62Tokenizer()
    report = dict(findings=[], decks=[], encountered_card_ids=[])
    audit.verify_samples(report, tok, samples)
    assert report["encoder"]["encoded"] == 0
    assert report["encoder"]["oov_ids"] == ["missing"]
    assert "NaN/Inf in dense" in report["findings"][0]["sample_detail"]
    export = tmp_path / "cards.json"
    export.write_text("[]", encoding="utf-8")
    audit.check_tokenizer(report, tok, export)
    assert report["findings"][-1]["code"] == "TOKENIZER_OOV"
