"""Average compatible v62 checkpoints on CPU."""
import argparse
import math

import torch


def average(ckpts, weights=None, expected_max_events=0):
    if len(ckpts) < 2:
        raise ValueError("at least two checkpoints are required")
    if weights is None:
        weights = [1.] * len(ckpts)
    total = sum(weights)
    if (len(weights) != len(ckpts) or not math.isfinite(total)
            or total <= 0 or any(w < 0 for w in weights)):
        raise ValueError("provide one finite nonnegative weight per checkpoint with positive sum")
    weights = [w / total for w in weights]
    model = {}
    dtypes = {}
    for i, (path, weight) in enumerate(zip(ckpts, weights)):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = ckpt["config"]
        state = ckpt["model"]
        if not isinstance(config, dict) or (i and config != result["config"]):
            raise ValueError(f"{path}: config mismatch")
        if expected_max_events and config.get("max_events") != expected_max_events:
            raise ValueError(f"{path}: expected max_events={expected_max_events}")
        if not i:
            result = {k: ckpt[k] for k in ("config", "tokenizer_path", "version") if k in ckpt}
            result["rl_iter"] = ckpt.get("rl_iter", 0)
        elif state.keys() != model.keys():
            raise ValueError(f"{path}: model keys mismatch")
        result["rl_iter"] = max(result["rl_iter"], ckpt.get("rl_iter", 0))
        for key, tensor in state.items():
            value = tensor.detach().cpu()
            if not i:
                dtypes[key] = value.dtype
                model[key] = (torch.zeros_like(value, dtype=torch.float64)
                              if value.is_floating_point() else value)
            elif value.shape != model[key].shape or value.dtype != dtypes[key]:
                raise ValueError(f"{path}: shape or dtype mismatch for {key}")
            if value.is_floating_point() and weight:
                model[key].add_(value.double(), alpha=weight)
    result["model"] = {k: v.to(dtypes[k]) for k, v in model.items()}
    result["soup_meta"] = dict(sources=list(map(str, ckpts)), weights=weights)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-max-events", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        result = average(args.ckpts, args.weights, args.expected_max_events)
    except ValueError as exc:
        parser.error(str(exc))
    torch.save(result, args.out)


if __name__ == "__main__":
    main()
