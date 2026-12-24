"""Create a self-contained random v6.2.3 policy on CPU."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_bc import BASE

DEFAULT_TOKENIZER = BASE / "tokenizer.json"


def init_policy(out, tokenizer=DEFAULT_TOKENIZER, seed=0, **model_options):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    tok = V62Tokenizer.load(tokenizer)
    cfg = V622Config(version="v6.2.3", categorical=True, **model_options)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = V622Model(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                        tokenizer=dict(merges=list(tok.ranks), cards=tok.card_tokens),
                        init=dict(method="random", seed=seed)), stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--seed", type=int, default=0)
    init_policy(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
