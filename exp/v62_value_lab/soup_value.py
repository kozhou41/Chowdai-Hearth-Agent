"""Average value checkpoints while preserving the frozen reader and policy/Q heads."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from exp.v62.gpu_server import load_v62
from .common import FROZEN, load_pt


def _config(checkpoint):
    config = checkpoint["config"]
    if not isinstance(config, dict):
        raise ValueError("Expected checkpoint config dictionary")
    return {k: v for k, v in config.items() if k not in ("meta", "metadata", "vlab_meta")}


def _identical(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                            b.contiguous().reshape(-1).view(torch.uint8)))


def _check_frozen(reference, state, path):
    frozen = {k for k in reference if k.startswith(FROZEN)}
    if frozen != {k for k in state if k.startswith(FROZEN)}:
        raise ValueError(f"{path}: frozen parameter keys mismatch")
    for key in frozen:
        if not _identical(reference[key], state[key]):
            raise ValueError(f"{path}: frozen parameter mismatch: {key}")


def _tokenizer(checkpoint, path):
    source = checkpoint.get("tokenizer_path", checkpoint.get("tokenizer"))
    if isinstance(source, (str, Path)) and not str(source).lstrip().startswith("{"):
        source = Path(source)
        if not source.is_absolute() and not source.is_file():
            source = Path(path).parent / source
        source = str(source.resolve())
    if source is None:
        raise ValueError(f"{path}: missing tokenizer")
    return source


def average(ckpts, weights=None, init_ckpt=None):
    if len(ckpts) < 2:
        raise ValueError("At least two checkpoints are required")
    weights = [1.] * len(ckpts) if weights is None else weights
    total = sum(weights)
    if (len(weights) != len(ckpts) or not math.isfinite(total) or total <= 0
            or any(not math.isfinite(w) or w < 0 for w in weights)):
        raise ValueError("Provide one finite nonnegative weight per checkpoint with positive sum")
    weights = [w / total for w in weights]

    first = load_pt(ckpts[0])
    reference = first["model"]
    config = _config(first)
    if init_ckpt is not None:
        _check_frozen(reference, load_pt(init_ckpt)["model"], init_ckpt)
    accum = {k: torch.zeros_like(v, dtype=torch.float64)
             for k, v in reference.items() if not k.startswith(FROZEN) and v.is_floating_point()}
    for i, (path, weight) in enumerate(zip(ckpts, weights)):
        checkpoint = first if i == 0 else load_pt(path)
        state = checkpoint["model"]
        if _config(checkpoint) != config or state.keys() != reference.keys():
            raise ValueError(f"{path}: config or parameter keys mismatch")
        for key, value in state.items():
            if value.shape != reference[key].shape or value.is_floating_point() != reference[key].is_floating_point():
                raise ValueError(f"{path}: parameter shape or type mismatch: {key}")
            if key not in accum and value.dtype != reference[key].dtype:
                raise ValueError(f"{path}: parameter dtype mismatch: {key}")
        _check_frozen(reference, state, path)
        if weight:
            for key, dest in accum.items():
                dest.add_(state[key].double(), alpha=weight)
        del checkpoint, state

    model = {k: accum[k].to(v.dtype) if k in accum else v for k, v in reference.items()}
    return dict(version=first.get("version", config["version"]), config=config, model=model,
                tokenizer_path=_tokenizer(first, ckpts[0]),
                vlab_meta=dict(sources=list(map(str, ckpts)), weights=weights,
                               init_ckpt=str(init_ckpt) if init_ckpt is not None else None))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpts", type=Path, nargs="+", required=True)
    p.add_argument("--weights", type=float, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path)
    a = p.parse_args(argv)
    inputs = a.ckpts + ([a.init_ckpt] if a.init_ckpt is not None else [])
    if any(a.out.resolve() == path.resolve() or (a.out.exists() and a.out.samefile(path)) for path in inputs):
        p.error("Output must not overwrite an input or init checkpoint")
    try:
        result = average(a.ckpts, a.weights, a.init_ckpt)
    except ValueError as exc:
        p.error(str(exc))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent) as directory:
        stage = Path(directory) / a.out.name
        torch.save(result, stage)
        load_v62(stage, None)
        stage.replace(a.out)
    return result


if __name__ == "__main__":
    main()
