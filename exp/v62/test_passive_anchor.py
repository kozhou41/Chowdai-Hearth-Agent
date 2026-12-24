"""CPU-only passive capture contract tests."""
import json
from types import SimpleNamespace

import pytest
import torch

from exp.v62 import passive_anchor as pa, train_selfsearch_offline as offline
from exp.v62.encoder import FLAGS
from exp.v62.encoder_v2 import V622Encoder
from exp.v62.eot_mask import mask_v62_eot_jsonl
from exp.v62.tokenizer import V62Tokenizer


def event(kind, own=True):
    return dict(EventType=kind, IsOwn=own, TargetSide=0, TurnStep=2, Turn=3, Delta6=[0]*6)


def sample(events):
    state = dict(Dense128=[1.] * 128, Tokens=[], OwnDeck=[dict(Id="unknown", Count=1)], OppPlayed=[])
    return dict(Seat=1, Turn=3, State=state, Events=events, EventCursor=900)


@pytest.mark.parametrize("events,n,own", [
    ([], 0, False), ([event(13)], 1, False), ([event(6)], 0, True),
    ([event(6, False), event(13)], 1, False), ([event(6), event(13), event(13)], 2, True),
    ([event(6), event(13), event(5)], 0, False)])
def test_detection_and_mask(events, n, own):
    assert pa.trailing_burn_count(events) == n
    assert pa.last_non_burn_event_own_end(events) is own
    s = sample(events)
    legacy = mask_v62_eot_jsonl({"EventsSeat1": events}, dict(s, EventCursor=len(events)))
    assert pa.masked_eot(s) == legacy
    game, step = pa.masked_eot(s, 1)
    assert step["State"]["Dense128"][76] == int(not own)
    if n:
        assert game["EventsSeat1"][-n:] == events[-n:]
    assert s["State"]["Dense128"][76] == 1


def test_buffers(tmp_path):
    tok = V62Tokenizer()
    enc = V622Encoder(tok)
    action = dict(ActionType=1, SourceTokenIdx=0, TargetTokenIdx=0, Position=0,
                  ChooseOne=0, **dict.fromkeys(FLAGS, 0))
    root = dict(sample([event(5)]), Actions=[action, action], ChosenIdx=0,
                SearchQ=[1., -1.], SearchVisits=[12, 4], RootValueLogit=.2, PlanReused=False)
    eot = dict(sample([event(6), event(13)]), TrailingBurnCount=1, LastNonBurnEventOwnEnd=True)
    game = dict(Seed=17, Seat=1, Swap=0, Winner=1, Turns=4, Error=None,
                Primary="a", Opponent="b", OppDeck="b", OppSampling="deck_pair",
                Turn0Samples=[dict(Seat=1, State=root["State"])], EotSamples=[eot],
                SearchRoots=[root, dict(root, PlanReused=True)])
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps(game), encoding="utf8")
    assert pa.encode_chunk([path], tmp_path, enc, 1) == (1, 1)
    assert not path.exists()
    args = SimpleNamespace(seed=1, val_only_holdout_frac=0., val_step_frac=1., eot_limit=0)
    for name, expected in (("search", 1), ("val", 3)):
        path = tmp_path / f"{name}_buf.pt"
        rows, held, _ = offline.read_buffer(path, name == "search", False, 1., tok, args)
        assert len(rows) == expected and not held
        buf = torch.load(path, map_location="cpu", weights_only=False)
        assert buf["games"][0]["OppSampling"] == "deck_pair"
        if name == "search":
            assert buf["meta"][0]["sum_visits"] == 16
            assert rows[0].adv_vis.tolist() == [True, True]
        else:
            assert buf["meta"]["eot"][0]["trailing_burn_count"] == 1
            assert len(buf["eot"][0][0].numeric["event"][1]) == 1


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pa.live, "server", lambda *args: pytest.fail("server started"))
    monkeypatch.setattr(pa.subprocess, "Popen", lambda *args, **kw: pytest.fail("process started"))
    pa.main(["capture", "--dry-run", "--ckpt", "missing.pt", "--out-dir", str(tmp_path),
             "--first", "20", "--seeds", "103", "--local-servers", "2",
             "--max-batch", "256", "--coalesce-ms", "3.0"])
    output = capsys.readouterr().out
    assert output.count("autostone-passive-anchor") == 3
    for flag in ("first=122", "seeds=51", "record=0", "plan_reuse=1", "rollout_temp=0.7",
                 "ev_prior_lambda=0", "exact_lethal=1", "mull_draws=16", "rollout_k=16"):
        assert flag in output
    assert not list(tmp_path.iterdir())
