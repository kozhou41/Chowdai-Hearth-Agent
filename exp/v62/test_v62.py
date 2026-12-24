import json
import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_autostone as legacy
from v62 import V62Tokenizer, V62Encoder, V62RawPolicyModel, collate_steps
from v62.tokenizer import catalog
from v62.gpu_server import load_v62

ROOT = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
ARCHIVE = ROOT / "v6.2/v6.2.0"
OUT = ROOT / "v6.2/v6.2.1"
DATA = ROOT / "policy-speed-1215/independent192/S1/games.jsonl"


def identical(a, b):
    for key, v in vars(a).items():
        w = getattr(b, key)
        if key == "numeric":
            assert v.keys() == w.keys()
            for name in v:
                for x, y in zip(v[name], w[name]):
                    assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), name
        elif isinstance(v, np.ndarray):
            assert v.shape == w.shape and v.dtype == w.dtype and v.tobytes() == w.tobytes(), key
        else:
            assert v == w


def parity(enc, game, step, expected, vocab, cards):
    key = f"EventsSeat{step['Seat']}"
    end = step["EventCursor"]
    events = game[key][:end]
    row = legacy.encode_state(step, vocab) | legacy.encode_events(events, vocab)
    for k, v in row.items():
        dtype = ("u1" if k in ("tok_zone", "tok_slot", "tok_comp_roles", "ev_meta")
                 else "<i2" if k == "act_info"
                 else "<i4" if k in ("deck", "played", "tok_ids", "tok_comp_ids", "ev_src",
                                      "ev_tgt", "act_ids") else "<f4")
        row[k] = np.asarray(v, dtype=dtype)
    identical(expected, enc.encode_wire_row(row, cards))
    public = {k: v for k, v in step.items() if k not in ("OppHandIds", "OppDeckCounts")}
    identical(expected, enc.encode_jsonl_step({key: events + [None] * 100}, public))


def scan(tok, report):
    enc = V62Encoder(tok)
    cards = ["", *tok.card_tokens, "UNKNOWN", "UNK", "HIDDEN", "?"]
    vocab = {c: i for i, c in enumerate(cards)}
    lengths, samples, buckets = [], [], {}
    checked = 0
    multi_component = False
    with DATA.open(encoding="utf-8-sig") as f:
        for games, line in enumerate(f, 1):
            game = json.loads(line)
            for step in game["Steps"]:
                x = enc.encode_jsonl_step(game, step)
                assert not np.any(x.token_ids == 2)
                n = len(x.token_ids)
                lengths.append(n)
                buckets.setdefault(n, x)
                if checked < 50:
                    parity(enc, game, step, x, vocab, cards)
                    multi_component |= any(sum(bool(c) for c in t.get("CompIds", ())) > 1
                                           for t in step["State"]["Tokens"])
                    if checked == 0:
                        key = f"EventsSeat{step['Seat']}"
                        visible = game[key][:step["EventCursor"]]
                        assert visible
                        capped = V62Encoder(tok, max_seq_len=n-1)
                        trimmed = capped.encode_jsonl_step(game, step)
                        identical(trimmed, enc.encode_jsonl_step(
                            {key: visible[1:]}, dict(step, EventCursor=len(visible)-1)))
                    checked += 1
                    if (len(x.numeric["component"][0]) and len(x.numeric["played"][0])
                            and np.any(x.action_tgt_pos >= 0) and np.any(x.action_src_pos >= 0)):
                        samples.append(x)
    assert (games, len(lengths), checked) == (192, 20060, 50)
    assert multi_component and samples and max(lengths) <= 4096
    p50, p95 = np.percentile(lengths, [50, 95])
    report.update(games=games, decisions=len(lengths), parity=checked, isolation=checked,
                  multi_component=multi_component, history_trim=True,
                  missing_ids=0, lengths=dict(p50=p50, p95=p95, max=max(lengths),
                                              mean=np.mean(lengths), old_word_level=1473))
    print(report["lengths"], flush=True)
    median = min(buckets, key=lambda n: abs(n-p50))
    shorter = min((n for n in buckets if n < median), key=lambda n: abs(n-median+16))
    return [samples[0], buckets[min(buckets)]], buckets[median], buckets[shorter]


AUDIT_RUNS = ("r11-m12-cthun-live", "r12-eotv3-cthun-live", "r13-p0-mull-cthun-live")


def audit(tok):
    enc = V62Encoder(tok, max_seq_len=sys.maxsize)
    games = decisions = refs = entities = length = 0
    shards = []
    for run in AUDIT_RUNS:
        for i in range(2):
            path = ROOT / run / f"rollout-{run[:3]}-s{i:04d}.jsonl"
            shards.append(path.name)
            with path.open(encoding="utf-8-sig") as f:
                for line in f:
                    games += 1
                    game = json.loads(line)
                    for step in game["Steps"]:
                        x = enc.encode_jsonl_step(game, step)
                        assert not np.any(x.token_ids == 2), (path, games, decisions)
                        decisions += 1
                        refs = max(refs, int(x.ref_id.max()))
                        entities = max(entities, len(step["State"]["Tokens"]))
                        length = max(length, len(x.token_ids))
    assert games == 300 and decisions > 0
    assert refs < 192 and entities < 128 and length <= 4096
    return dict(shards=shards, games=games, decisions=decisions, missing_ids=0,
                max_refs=refs, max_entities=entities, max_len=length)


def check_loading(model, report):
    archived, _ = load_v62(ARCHIVE / "bc-18k/best.pt", None)
    assert archived.config.version == "v6.2.0"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "raw.pt"
        for original in (archived, model):
            torch.save(original.state_dict(), path)
            restored, _ = load_v62(path, ARCHIVE / "tokenizer.json")
            assert restored.config.version == original.config.version
            for key, value in original.state_dict().items():
                assert torch.equal(value, restored.state_dict()[key]), key
    report.update(legacy_best_loaded=True, raw_weights_both_versions=True)


@torch.no_grad()
def check_balance(model, batch, report):
    assert not model.tok_emb.weight[0].any()
    for key, size in (("ref_codes", 192), ("ent_codes", 128)):
        codes = getattr(model, key)
        assert key in model.state_dict() and not codes.requires_grad
        assert codes.shape == (size, 64) and not codes[0].any()
        torch.testing.assert_close(codes[1:].norm(dim=1), torch.ones_like(codes[1:, 0]))
    signals = {"tok_emb": model.tok_emb.weight[1:],
               "ref_proj(ref_codes)": model.ref_proj(model.ref_codes)[1:],
               "numeric.entity": model.numeric.entity(batch["entity"].float())}
    rms = {key: x.square().mean().sqrt().item() for key, x in signals.items()}
    print("Initial RMS", rms, flush=True)
    for key, value in rms.items():
        target = 0.04 if key == "numeric.entity" else 0.02
        assert abs(value - target) < 0.05 * target, key
    report["initial_rms"] = rms


def check_model(model, samples, report):
    batch = collate_steps(samples, "cuda")
    check_balance(model, batch, report)
    model.eval()
    with torch.no_grad():
        logits, values = model(batch)
        assert "mask" in batch
        for i, sample in enumerate(samples):
            a, v = model(collate_steps([sample], "cuda"))
            torch.testing.assert_close(logits[i, :a.size(1)], a[0], atol=1e-4, rtol=0)
            torch.testing.assert_close(values[i], v[0], atol=1e-4, rtol=0)
        changed = batch["token_ids"].masked_fill(~batch["mask"], 300)
        torch.testing.assert_close(model(dict(batch, token_ids=changed)), (logits, values),
                                   atol=1e-4, rtol=0)
    model.train()
    for kind, size in (("ref", model.config.max_refs), ("ent", model.config.max_entities)):
        seq = torch.arange(size, device="cuda").expand(2, -1)
        data = {p + kind + "_id": seq for p in ("", "src_", "tgt_")}
        a, b, c = model.pointers(data, kind, size)
        assert torch.equal(a, b) and torch.equal(a, c) and torch.equal(a.sort().values, seq)
        assert (a[:, 0] == 0).all() and not torch.equal(a[0], a[1])
    logits, values = model(batch)
    valid = logits[batch["action_pos"] >= 0]
    assert valid.isfinite().all() and values.isfinite().all()
    (valid.mean() + values.mean()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, name
    model.zero_grad(set_to_none=True)
    report.update(fp32_padding=True, permutation=True, all_gradients_finite_nonzero=True)


def bench(model, median, shorter, train, padded, native=False):
    size = 8 if train else 32
    model.train(train)
    batch = collate_steps([median, shorter if padded else median] * (size//2), "cuda")
    assert ("mask" in batch) == padded

    def run():
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not native):
            logits, values = model(batch)
            loss = logits.masked_fill(batch["action_pos"] < 0, 0).float().mean() + values.float().mean()
        if train:
            loss.backward()
        return loss.detach()

    for _ in range(2):
        assert run().isfinite()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(5):
        loss = run()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert loss.isfinite()
    if train:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    return dict(mode="forward_backward" if train else "inference", padded=padded, batch=size,
                precision="native_bf16" if native else "autocast",
                length=median.value_pos+1, min_length=(shorter if padded else median).value_pos+1,
                steps_per_second=round(size*5/elapsed, 2),
                peak_allocated_GiB=round(torch.cuda.max_memory_allocated()/2**30, 3))


def main():
    exp = Path(__file__).resolve().parents[1]
    fixtures = [
        DATA, ARCHIVE / "bc-18k/best.pt", ARCHIVE / "tokenizer.json",
        exp / "runs/v82-assets/card_prompts.json",
        exp / "afterstate/raw_policy/p3722_prompts.json",
    ]
    fixtures.extend(ROOT / run / f"rollout-{run[:3]}-s{i:04d}.jsonl"
                    for run in AUDIT_RUNS for i in range(2))
    for fixture in fixtures:
        if not fixture.is_file():
            print(f"SKIP: missing optional fixture: {fixture}")
            return
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(62)
    prompts = catalog()
    events = {f"BE_EVENT_{s}": prompts[f"BE_EVENT_{s}"] for s in ("103", "103e", "107", "108", "108e")}
    assert all(t.strip() and "[x]" not in t and "<b>" not in t for t in events.values())
    assert all(t.strip() for t in prompts.values())
    print(events, flush=True)
    start = perf_counter()
    tok = V62Tokenizer.train(prompts)
    seconds = perf_counter() - start
    assert seconds < 5 and len(tok.vocab) <= 4096
    tok.save(OUT / "tokenizer.json")
    tok = V62Tokenizer.load(OUT / "tokenizer.json")
    for card, text in prompts.items():
        ids = tok.encode_text(text)
        assert tok.decode_text(ids) == text and tok.encode_card(card) == (tuple(ids), False)
    for text in ("BrandNewKeyword: Summon 99/99 测试随从 with 37.9.9!", "a  b\t\nc"):
        assert tok.decode_text(tok.encode_text(text)) == text
    assert tok.encode_text("0123456789") == list(range(64, 74))
    for digit in "0123456789":
        assert len(tok.encode_text(" " + digit)) == 1
        assert tok.encode_text("a" + digit + "b") == [113, 16 + ord(digit), 114]
    report = dict(version="v6.2.1", catalog_size=len(prompts), vocab_size=len(tok.vocab),
                  tokenizer_seconds=seconds, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  flash_available=torch.backends.cuda.is_flash_attention_available())
    print(report, flush=True)
    samples, median, shorter = scan(tok, report)
    report["multi_deck"] = audit(tok)
    print(report["multi_deck"], flush=True)
    model = V62RawPolicyModel()
    assert model.config.version == report["version"]
    report["parameters"] = sum(p.numel() for p in model.parameters())
    print(report["parameters"], "parameters", flush=True)
    assert report["parameters"] == 23_639_049
    check_loading(model, report)
    model.cuda()
    check_model(model, samples, report)
    report["bf16"] = []
    for train, native in ((False, False), (True, False), (False, True)):
        if native:
            model.zero_grad(set_to_none=True)
            model.to(torch.bfloat16)
        for padded in (False, True):
            result = bench(model, median, shorter, train, padded, native)
            report["bf16"].append(result)
            print(result, flush=True)
    (OUT / "verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("PASS", OUT)


if __name__ == "__main__":
    main()
