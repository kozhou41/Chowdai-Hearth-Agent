"""Fine-tune the policy on visited search actions only."""
import argparse
from dataclasses import asdict
from glob import glob
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62.encoder_v2 import collate_steps_v2
from exp.v62.gpu_server import load_v62
from exp.v62.train_rl import _merge_oov


def paths(patterns):
    files = set()
    for pattern in patterns:
        matches = [pattern] if pattern.exists() else list(map(Path, glob(str(pattern), recursive=True)))
        if not matches:
            raise FileNotFoundError(pattern)
        for path in matches:
            files.update(p.resolve() for p in (path.rglob("search_buf.pt") if path.is_dir() else [path]))
    return files


def read_rows(files, tok):
    result = []
    for path in sorted(files):
        buf = torch.load(path, map_location="cpu", weights_only=False)
        rows = buf["rows"]
        _merge_oov((SimpleNamespace(step=r[0]) for r in rows), buf.get("oov", {}), tok)
        for r in rows:
            q, vis = np.asarray(r[6], np.float32), np.asarray(r[7], bool)
            if q.shape != vis.shape or vis.shape != (len(r[0].action_pos),):
                raise ValueError(f"Action count mismatch in {path}")
            if vis.sum() >= 2 and np.isfinite(q[vis]).all():
                result.append((r[0], q, vis))
    if not result:
        raise ValueError("No usable search rows")
    return result


def visited_kl(logits, q, vis, tau):
    target = F.softmax((q / tau).masked_fill(~vis, -torch.inf), -1)
    log_p = F.log_softmax(logits.masked_fill(~vis, -torch.inf), -1).masked_fill(~vis, 0)
    return -(target * (log_p - target.clamp_min(1e-12).log())).sum(-1)


def main(argv=None):
    p = argparse.ArgumentParser()
    for name in ("init-ckpt", "tokenizer", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("train-buf", "val-buf"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--tau", type=float, default=0.0333333)
    p.add_argument("--logit-scale", type=float, default=30.)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--max-kl-to-init", type=float, default=.05)
    p.add_argument("--unfreeze-reader", action="store_true")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction)
    a = p.parse_args(argv)
    if min(a.tau, a.batch_size, a.eval_every) <= 0:
        p.error("tau, batch-size and eval-every must be positive")
    bf16 = a.device == "cuda" if a.bf16 is None else a.bf16
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    held = paths(a.val_buf)
    train, val = read_rows(paths(a.train_buf) - held, tok), read_rows(held, tok)
    model.to(a.device)
    model.reader.requires_grad_(a.unfreeze_reader)
    model.value_head.requires_grad_(False)
    print("Shared game_blocks can change EOT values. Use --value-ckpt with R1 at eval time.")
    opt = torch.optim.Adam((w for w in model.parameters() if w.requires_grad), lr=a.lr)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    history, initial = [], {}
    step = 0

    def save(name):
        torch.save(dict(model=model.state_dict(), config=asdict(model.config), step=step,
                        tokenizer_path=str(a.tokenizer.resolve())), a.out_dir / name)

    def forward(rows):
        steps, qs, masks = zip(*rows)
        batch = collate_steps_v2(steps, tok, a.device)
        # Collation right-pads action_pos with -1, preserving the buffer order.
        shape = batch["action_pos"].shape
        q, vis = np.zeros(shape, np.float32), np.zeros(shape, bool)
        for i, mask in enumerate(masks):
            q[i, :len(mask)], vis[i, :len(mask)] = qs[i], mask
        vis = torch.as_tensor(vis, device=a.device) & (batch["action_pos"] >= 0)
        q = torch.as_tensor(q, device=a.device).masked_fill(~vis, -torch.inf)
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=bf16):
            raw = model(batch)[0]
        logits = raw.float() * a.logit_scale
        return visited_kl(logits, q, vis, a.tau), logits, q, vis

    @torch.no_grad()
    def evaluate():
        model.eval()
        metrics = []
        for start in range(0, len(val), a.batch_size):
            kl, logits, q, vis = forward(val[start:start+a.batch_size])
            # Model already masks illegal positions with -inf.
            lp = F.log_softmax(logits, -1)
            if step == 0:
                initial[start] = lp.cpu()
            ref = initial[start].to(a.device)
            drift = (ref.exp() * (ref - lp).masked_fill(ref.isneginf(), 0)).sum(-1)
            scores = logits.masked_fill(~vis, -torch.inf)
            pick, best = scores.argmax(-1), q.max(-1).values
            regret = 100 * (best - q.gather(1, pick[:, None]).flatten())
            mass = (scores.softmax(-1) * (q >= best[:, None] - .02)).sum(-1)
            metrics.append(torch.stack((kl, drift, pick == q.argmax(-1), regret, mass), 1))
        keys = ("val_kl", "val_kl_init", "top1_acc", "q_regret_pp", "good_mass")
        record = dict(step=step, **dict(zip(keys, torch.cat(metrics).mean(0).tolist())))
        print(record, flush=True)
        if not history or record["val_kl"] < min(m["val_kl"] for m in history):
            save("best.pt")
        history.append(record)
        return record["val_kl_init"] > a.max_kl_to_init

    stop = evaluate()
    for _ in range(a.epochs):
        if stop:
            break
        random.shuffle(train)
        model.train()
        for start in range(0, len(train), a.batch_size):
            opt.zero_grad(set_to_none=True)
            forward(train[start:start+a.batch_size])[0].mean().backward()
            opt.step()
            step += 1
            if step % a.eval_every == 0 or start + a.batch_size >= len(train):
                stop = evaluate()
                if stop:
                    break
                model.train()
    save("final.pt")
    (a.out_dir / "summary.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
