"""Run the v6.2.2 corpus audit, CUDA benchmarks and live wire smoke test."""
import json
import subprocess
import sys
from dataclasses import asdict
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from v62.test_v62 import ARCHIVE, DATA, ROOT, V62Tokenizer, parity
from v62.encoder_v2 import V622Encoder, collate_steps_v2
from v62.model_v2 import V622Config, V622Model

OUT = ROOT / "v6.2/v6.2.2"
TOKENIZER = ARCHIVE / "tokenizer.json"


def test_raw_component_role_width(tmp_path):
    from v62.gpu_server import load_v62

    tok = V62Tokenizer(cards={"BODY": [1], "DONOR": [2]})
    for categorical, vocab in ((False, 8), (True, 8), (True, 9)):
        cfg = V622Config(vocab_size=32, d_model=16, n_heads=2, ffn_dim=32,
                         n_reader_layers=1, n_game_layers=1, categorical=categorical, comp_role_vocab=vocab)
        path = tmp_path / "raw.pt"
        model = V622Model(cfg)
        torch.save(model.state_dict(), path)
        loaded, _ = load_v62(path, tok, heads=cfg.n_heads)
        assert loaded.config.comp_role_vocab == vocab
        assert loaded.numeric["component"].proj[0].in_features == (vocab + 1 if categorical else 2)


def scan(enc, paths, count):
    cards = ["", *enc.tokenizer.card_tokens, "UNKNOWN", "UNK", "HIDDEN", "?"]
    vocab = {c: i for i, c in enumerate(cards)}
    lengths, samples = [], []
    games = 0
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                games += 1
                game = json.loads(line)
                for step in game["Steps"]:
                    x = enc.encode_jsonl_step(game, step)
                    if len(lengths) < 50:
                        parity(enc, game, step, x, vocab, cards)
                    lengths.append(x.value_pos+1)
                    if len(samples) < 2048:
                        samples.append(x)
    assert games == count and len(lengths) >= 50 and max(lengths) <= 1024
    assert len(enc.catalog.rows) == enc.catalog.size+1
    p50, p95 = np.percentile(lengths, [50, 95])
    result = dict(games=games, decisions=len(lengths), p50=p50, p95=p95, max=max(lengths),
                  parity=50, isolation=50, shards=[p.name for p in paths])
    print(result, flush=True)
    return result, samples


def bench(model, batch, train):
    size = len(batch["value_pos"])

    def run():
        with torch.set_grad_enabled(train), torch.autocast("cuda", torch.bfloat16, enabled=train):
            if train:
                model.zero_grad(set_to_none=True)
            logits, v = model(batch)
            if train:
                loss = logits[:, 0].float().mean() + v.float().mean()
        if train:
            loss.backward()

    for _ in range(4):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(20):
        run()
    torch.cuda.synchronize()
    return dict(dec_s=size*20/(perf_counter()-start), peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                width=batch["token_ids"].size(1), unique_cards=len(batch.get("unique_gids", [])) if train else None)


def smoke(model):
    with TemporaryDirectory() as folder:
        ckpt = Path(folder) / "a1.pt"
        games = Path(folder) / "games.jsonl"
        torch.save(dict(version=model.config.version, config=asdict(model.config),
                        model=model.state_dict(), tokenizer_path=str(TOKENIZER)), ckpt)
        server = subprocess.Popen([sys.executable, "-B", EXP / "v62/gpu_server.py",
                                   "--v62-ckpt0", ckpt, "--legacy-ckpt1",
                                   ROOT / "checkpoints/r5-3722.pt"], stdout=subprocess.PIPE, text=True)
        try:
            ready = next(line for line in server.stdout if line.startswith("READY "))
            endpoint = "gpu:127.0.0.1:" + ready.split()[1]
            cmd = [shutil.which("dotnet") or "dotnet", EXP / "bin/fasterstone-p13-policy-eval/Experiment.dll",
                   "autostone-rollout", f"model={endpoint}/0", f"opp_model={endpoint}/1",
                   "opp_budget=medium", f"decks={EXP / 'standard-decks-v3722.json'}",
                   "primary_deck=\u514b\u82cf\u6069\u5fb7", "first=1215", "seeds=1",
                   "workers=1", "rollout_k=2", "lethal_ms=5", f"out={games}"]
            result = subprocess.run(cmd, timeout=300, capture_output=True)
            print(result.stdout[-700:], result.stderr[-700:], flush=True)
            result.check_returncode()
            with games.open(encoding="utf-8-sig") as f:
                rows = [json.loads(line) for line in f]
            assert len(rows) == 2 and all(g["Steps"] and not g.get("Error") for g in rows)
            return dict(games=len(rows), errors=0, decisions=sum(len(g["Steps"]) for g in rows))
        finally:
            server.terminate()
            server.wait()


def verify(tok, k):
    enc = V622Encoder(tok, k)
    model = V622Model(V622Config(n_card_tokens=k)).cuda()
    n = sum(p.numel() for p in model.parameters())
    assert n == {1: 25631626, 4: 25708042}[k]
    report = dict(parameters=n, within_requested_range=23_000_000 <= n <= 24_500_000)
    report["independent"], samples = scan(enc, [DATA], 192)
    assert report["independent"]["decisions"] == 20060
    runs = ("r11-m12-cthun-live", "r12-eotv3-cthun-live", "r13-p0-mull-cthun-live")
    paths = [ROOT / r / f"rollout-{r[:3]}-s{i:04d}.jsonl" for r in runs for i in range(2)]
    report["multi"], _ = scan(enc, paths, 300)
    near = sorted(samples, key=lambda x: abs(x.value_pos+1-report["independent"]["p50"]))[:64]
    group = samples[:50]
    live = collate_steps_v2(group, tok, "cuda")
    cached = collate_steps_v2(group, tok, "cuda", True)
    assert "card_bpe_ids" not in cached
    logits, value = model(live)
    (logits[live["action_pos"] >= 0].mean() + value.mean()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, name
    report["gradient_tensors"] = len(list(model.parameters()))
    del logits, value
    for size in (32, 64):
        report[f"train_{size}"] = bench(model, collate_steps_v2(near[:size], tok, "cuda"), True)
    model.zero_grad(set_to_none=True)
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        model.eval().to(dtype)
        with torch.no_grad():
            expected = model(live)
            torch.cuda.synchronize()
            start = perf_counter()
            model.build_card_cache(tok)
            torch.cuda.synchronize()
            report[str(dtype)+"_cache_seconds"] = perf_counter()-start
            actual = model(cached)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=tol, rtol=0)
            report[str(dtype)+"_max_error"] = max(float((a[a.isfinite()]-b[a.isfinite()]).abs().max())
                                                  for a, b in zip(actual, expected))
            if dtype == torch.bfloat16:
                for size in (32, 64):
                    batch = collate_steps_v2(near[:size], tok, "cuda", True)
                    report[f"infer_{size}"] = bench(model, batch, False)
        model.train()
        assert model._card_cache is None
    print(report, flush=True)
    if k == 1:
        report["live"] = smoke(model)
    return report


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1215)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(version="v6.2.2", gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    for label, k in (("A1", 1), ("A2", 4)):
        tok = V62Tokenizer.load(TOKENIZER)
        assert len(tok.card_tokens) == 11125 and len(tok.vocab) == 4096
        report[label] = verify(tok, k)
        (OUT / "verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Functional checks PASS. Parameter target exceeded.", flush=True)


if __name__ == "__main__":
    main()
