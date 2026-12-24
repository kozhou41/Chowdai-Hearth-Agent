"""Export normalized AutoStone checkpoints for the native runner and server."""
import argparse
from dataclasses import asdict
from hashlib import blake2b, sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_autostone import eot_mask_tag_ids, load_checkpoint


def wire_config(vocab, cfg):
    """Keep the fingerprint input identical to AutoServer.wire_config."""
    global_ids, eot_ids = eot_mask_tag_ids(vocab, cfg)
    fields = dict(
        vocab=vocab, arch_version=cfg.arch_version, dense_dim=cfg.dense_dim,
        tok_attr_dim=cfg.tok_attr_dim, max_comp=cfg.max_comp,
        has_delta_head=cfg.use_delta_head, has_clock_head=cfg.use_clock_head,
        history_mode=cfg.history_mode, eot_mask_version=cfg.eot_mask_version,
        mask_eot_dead_features=cfg.mask_eot_dead_features, tag406_id=vocab.get("TAG_406", 0),
        global_strip_ids=sorted(global_ids), eot_strip_ids=sorted(eot_ids),
    )
    digest = blake2b(json.dumps(fields, sort_keys=True).encode(), digest_size=8).digest()
    fields["slim_config_id"] = int.from_bytes(digest, "little")
    return fields


def export_checkpoint(checkpoint: Path, out_dir: Path, *, mask_eot_dead_features=None, eot_mask_version=None):
    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    with checkpoint.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        model, vocab = load_checkpoint(stream, "cpu", mask_eot_dead_features=mask_eot_dead_features,
                                       eot_mask_version=eot_mask_version)
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        format_version=1, original_checkpoint_sha256=digest.hexdigest(),
        config=asdict(model.config), unknown_card_id_start=model.unknown_card_id_start,
        tensors=[], **wire_config(vocab, model.config),
    )
    weights_hash = sha256()
    # Publish the manifest last. Its weight digest rejects torn or mixed pairs.
    weights = out_dir / "weights.bin"
    with weights.with_suffix(".bin.tmp").open("wb") as stream:
        for name, tensor in model.state_dict().items():
            padding = bytes(-stream.tell() % 64)
            stream.write(padding)
            weights_hash.update(padding)
            array = tensor.detach().float().contiguous().numpy().astype("<f4", copy=False)
            manifest["tensors"].append(dict(
                name=name, shape=list(array.shape), dtype="float32",
                offset=stream.tell(), nbytes=array.nbytes,
            ))
            data = array.ravel().view("u1")
            stream.write(data)
            weights_hash.update(data)
    manifest["weights_sha256"] = weights_hash.hexdigest()
    path = out_dir / "manifest.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    weights.with_suffix(".bin.tmp").replace(weights)
    temp.replace(path)
    return manifest


def serve_exports():
    # The parent serializes cache misses. Keep torch imports and CUDA contexts
    # out of the request path, including during weight-only reloads.
    import torch
    torch.set_num_threads(1)
    for line in sys.stdin.buffer:
        try:
            options = json.loads(line)
            manifest = export_checkpoint(**options)
            response = {"sha256": manifest["original_checkpoint_sha256"]}
        except Exception as error:
            response = {"error": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    serve_exports()
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    result = export_checkpoint(args.checkpoint, args.out_dir)
    print(json.dumps({key: result[key] for key in (
        "slim_config_id", "original_checkpoint_sha256", "weights_sha256",
    )}))
