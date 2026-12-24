"""Static AutoStone TCP server for mixed v6.2 and legacy checkpoints."""

import argparse
from collections import OrderedDict, defaultdict
import struct
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autostone_gpu_server as wire
from train_autostone import AutoConfig, load_checkpoint, normalize_comp_roles_row
from v62.eot_mask import EOT_MASK_MODES, mask_v62_eot_jsonl, mask_v62_eot_wire_row
from v62.encoder import V62Encoder, collate_steps
from v62.model import V62Config, V62RawPolicyModel
from v62.encoder_v2 import (V622Encoder, build_wire_lookup, collate_steps_v2,
                            encode_wire_batch_v2, estimate_wire_seq_len)
from v62.model_v2 import V622Config, V622Model
from v62.tokenizer import V62Tokenizer


def load_v62(path, tokenizer, heads=None, fallback_tokenizer=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = next((checkpoint[k] for k in ("model", "state_dict", "model_state_dict")
                  if k in checkpoint), checkpoint)
    config = checkpoint.get("config", checkpoint.get("cfg", checkpoint.get("model_config")))
    if config is None and "reader.card_queries" in state:
        vocab, width = state["reader.tok_emb.weight"].shape
        action_weight = state.get("numeric.action.proj.weight")
        if action_weight is None:
            action_weight = state["numeric.action.proj.0.weight"]
        categorical = action_weight.shape[1] == 26
        component_weight = state.get("numeric.component.proj.weight",
                                     state.get("numeric.component.proj.0.weight"))
        config = V622Config(vocab_size=vocab, d_model=width, n_heads=heads or max(1, width // 64),
                            categorical=categorical, version="v6.2.3" if categorical else "v6.2.2",
                            comp_role_vocab=component_weight.shape[1] - 1 if categorical else 8,
                            q_head="q_head.0.weight" in state,
                            card_id_vocab=(state["card_id_delta.weight"].shape[0]
                                           if "card_id_delta.weight" in state else 0),
                            macro_skip_hidden=(state["macro_value_head.1.weight"].shape[0]
                                               if "macro_value_head.1.weight" in state else 0),
                            n_card_tokens=len(state["reader.card_queries"]),
                            ptr_dim=state["ent_codes"].shape[1], max_entities=len(state["ent_codes"]),
                            max_refs=len(state["ref_codes"]) if "ref_codes" in state else 192,
                            ffn_dim=state["game_blocks.0.down.weight"].shape[1],
                            n_reader_layers=sum(k.startswith("reader.") and k.endswith(".qkv.weight") for k in state),
                            n_game_layers=sum(k.startswith("game_blocks.") and k.endswith(".qkv.weight") for k in state))
    if config is None:
        # Head count is absent from raw weights. Standard v6.2 uses 64-wide heads.
        vocab, width = state["tok_emb.weight"].shape
        modern = "ref_codes" in state
        suffix = "_codes" if modern else "_emb.weight"
        config = V62Config(version="v6.2.1" if modern else "v6.2.0",
                           ptr_dim=state["ref_codes"].shape[1] if modern else V62Config.ptr_dim,
                           vocab_size=vocab, d_model=width, n_heads=heads or max(1, width // 64),
                           n_layers=sum(k.endswith(".qkv.weight") for k in state),
                           ffn_dim=state["blocks.0.down.weight"].shape[1],
                           max_refs=len(state["ref" + suffix]), max_entities=len(state["ent" + suffix]))
    elif isinstance(config, dict):
        config = (V622Config if config.get("version") in ("v6.2.2", "v6.2.3") else V62Config)(**config)
    if config.version not in ("v6.2.0", "v6.2.1", "v6.2.2", "v6.2.3"):
        raise ValueError(f"Unsupported model version: {config.version}")
    tok = tokenizer if tokenizer is not None else checkpoint.get("tokenizer", checkpoint.get("tokenizer_path"))
    if isinstance(tok, str) and tok.lstrip().startswith("{"):
        tok = json.loads(tok)
    if tokenizer is None and isinstance(tok, (str, Path)):
        source = Path(tok)
        if not source.is_file():
            directory = Path(path).parent
            candidates = (directory / source, directory / "tokenizer.json", directory.parent / "tokenizer.json")
            default = fallback_tokenizer if fallback_tokenizer is not None else source
            tok = next((p for p in candidates if p.is_file()), default)
    if isinstance(tok, dict):
        tok = V62Tokenizer(**tok)
    elif isinstance(tok, (str, Path)):
        tok = V62Tokenizer.load(Path(tok))
    if not isinstance(tok, V62Tokenizer):
        raise ValueError("Provide --tokenizer for weights without a tokenizer")
    model = V622Model(config) if config.version in ("v6.2.2", "v6.2.3") else V62RawPolicyModel(config)
    model.load_state_dict(state)
    return model.eval(), tok


def _v62_row_key(model_id, opcode_is_val, row, max_events):
    # Wire fields have fixed dtypes and widths for a given model.
    n_ev = min(len(row["ev_src"]), max_events)
    start = len(row["ev_src"]) - n_ev
    header = struct.pack("<6I", len(row["tok_ids"]), len(row["deck"]), len(row["played"]),
                         n_ev, 0 if opcode_is_val else len(row["act_ids"]),
                         np.size(row.get("tok_comp_ids", ())))
    parts = [header]
    for name in ("dense", "tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids",
                 "tok_comp_roles", "deck", "deck_counts", "played", "played_counts"):
        if name in row:
            parts.append(np.asarray(row[name]).tobytes())
    for name in ("ev_src", "ev_tgt", "ev_meta", "ev_delta"):
        parts.append(np.asarray(row[name][start:]).tobytes())
    if not opcode_is_val:
        for name in ("act_ids", "act_info", "act_flags"):
            parts.append(np.asarray(row[name]).tobytes())
    return model_id, opcode_is_val, b"".join(parts)


class V62Cache:
    """Single inference thread owns mutations; bound retained key and output bytes."""
    def __init__(self, max_rows=16384, max_bytes=128 * 1024 * 1024):
        self.max_rows, self.max_bytes = max_rows, max_bytes
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.dedupe_hits = 0

    def get(self, key):
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        return entry[0]

    def put(self, key, result):
        size = len(key[2]) + 4 + (result[1].nbytes if isinstance(result, tuple) else 0)
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[1]
        if size > self.max_bytes or self.max_rows <= 0:
            return
        self.entries[key] = result, size
        self.bytes += size
        while len(self.entries) > self.max_rows or self.bytes > self.max_bytes:
            self.bytes -= self.entries.popitem(last=False)[1][1]

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, dedupe_hits=self.dedupe_hits,
                    rows=len(self.entries), bytes=self.bytes)


def _in_range(row, size):
    for name in ("tok_ids", "tok_comp_ids", "deck", "played", "ev_src", "ev_tgt", "act_ids"):
        ids = np.asarray(row.get(name, ()))
        if ids.size and (ids.min() < 0 or ids.max() >= size):
            return False
    return True


class MWEncoder:
    """Opt-in wire encoder and cumulative diagnostics for the inference thread."""
    def __init__(self, verify):
        from v62 import encoder_mw_fast
        self.module = encoder_mw_fast
        if threshold := os.environ.get("STONE_EVAL2X_MW_MIN_BATCH"):
            self.module.MIN_FAST_BATCH = max(1, int(threshold))
        self.native = None
        if path := os.environ.get("STONE_EVAL2X_NATIVE_ENCODER"):
            import importlib.util
            spec = importlib.util.spec_from_file_location("_autostone_native_server", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.native = module.encode_v62
        self.verify = verify
        self.last_report = 0.0
        self.stats = dict(fast_calls=0, fast_rows=0, fast_max_batch=0, fast_seconds=0.0,
                          fallback_calls=0, fallback_rows=0, fallback_seconds=0.0,
                          verified_calls=0, verified_fast_calls=0, verified_fast_rows=0,
                          verify_seconds=0.0, errors=0)
        self.stats.update(native_calls=0, native_rows=0, native_seconds=0.0, verified_native_rows=0)

    def report(self):
        print("MW_ENCODER " + json.dumps(dict(verify=self.verify, **self.stats)),
              file=sys.stderr, flush=True)
        self.last_report = perf_counter()

    @staticmethod
    def compare(batch, reference):
        if batch.keys() != reference.keys():
            raise ValueError(f"tensor keys differ: fast-only={sorted(batch.keys() - reference.keys())}, "
                             f"reference-only={sorted(reference.keys() - batch.keys())}")
        for key, actual in batch.items():
            expected = reference[key]
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(f"{key}: fast={actual.shape}/{actual.dtype}, "
                                 f"reference={expected.shape}/{expected.dtype}")
            if not torch.equal(actual, expected) or actual.numpy().tobytes() != expected.numpy().tobytes():
                raise ValueError(f"{key}: tensor values differ, shape={actual.shape}, dtype={actual.dtype}")

    def __call__(self, rows, encoder, *lookup):
        try:
            start = perf_counter()
            used_native = False
            if (self.native is not None and encoder.categorical and encoder.n_card_tokens == 1
                    and encoder.comp_role_vocab == 8
                    and int(lookup[0].max(initial=0)) <= encoder.catalog.size):
                try:
                    native_rows = [normalize_comp_roles_row(row) for row in rows]
                    arrays = self.native(native_rows, *lookup, encoder.max_events, encoder.max_seq_len,
                                         encoder.max_entities, encoder.max_refs, encoder.canonical_hand_slot)
                    batch = {k: torch.from_numpy(v) for k,v in arrays.items()}
                    used_native = True
                except ValueError:
                    pass  # Nonstandard wire layouts retain the original encoder path.
            if not used_native:
                batch, used_fast = self.module.encode_with_path(rows, encoder, *lookup)
            else:
                used_fast = False
            elapsed = perf_counter() - start
            stats = self.stats
            path = "native" if used_native else "fast" if used_fast else "fallback"
            stats[path + "_calls"] += 1
            stats[path + "_rows"] += len(rows)
            stats[path + "_seconds"] += elapsed
            if used_fast:
                stats["fast_max_batch"] = max(stats["fast_max_batch"], len(rows))
            if self.verify:
                start = perf_counter()
                expected = encode_wire_batch_v2(rows, encoder, *lookup)
                self.compare(batch, expected)
                stats["verify_seconds"] += perf_counter() - start
                stats["verified_calls"] += 1
                if used_fast:
                    stats["verified_fast_calls"] += 1
                    stats["verified_fast_rows"] += len(rows)
                if used_native:
                    stats["verified_native_rows"] += len(rows)
            if (perf_counter() - self.last_report >= 5.0
                    or (used_fast and stats["fast_calls"] == 1)):
                self.report()
            return batch
        except Exception as exc:
            self.stats["errors"] += 1
            print(f"MW_ENCODER_ERROR rows={len(rows)}: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            self.report()
            raise


def csv_items(spec):
    if spec is None:
        return []
    items = [item.strip() for item in spec.split(",")]
    if not all(items):
        raise ValueError("Empty item in comma-separated list")
    return items


def ensemble_weights(paths, spec=None):
    if spec is None:
        return [1.0 / len(paths)] * len(paths) if paths else []
    weights = [float(w) for w in csv_items(spec)]
    if len(weights) != len(paths) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Ensemble weights must be finite, positive and match checkpoint count")
    # Scale first so even large finite weights normalize without overflow.
    weights = [w / max(weights) for w in weights]
    total = sum(weights)
    return [w / total for w in weights]


def ensemble_mask_modes(paths, spec, default):
    modes = csv_items(spec) if spec is not None else [default] * len(paths)
    if len(modes) != len(paths) or any(mode not in EOT_MASK_MODES for mode in modes):
        raise ValueError("Value mask modes must match checkpoint count and be valid EOT mask modes")
    return modes


def autonet_alpha(alpha, *, allow_zero=False):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or (alpha == 0 and not allow_zero):
        raise ValueError(f"AutoNet alpha must be in {'[0, 1]' if allow_zero else '(0, 1]'}")
    return alpha


AUTONET_VALUE_BUCKETS = ("sot", "turn0")


def add_autonet_value_args(parser, suffix=""):
    for bucket in AUTONET_VALUE_BUCKETS:
        parser.add_argument(f"--v62-aux-autonet-{bucket}-ckpt{suffix}")
        parser.add_argument(f"--v62-aux-autonet-{bucket}-alpha{suffix}", type=float)


def resolve_autonet_value_routes(args, legacy_paths, legacy_alpha, suffix="", *, has_v62_policy=True):
    routes = {}
    for bucket in AUTONET_VALUE_BUCKETS:
        key = f"v62_aux_autonet_{bucket}"
        checkpoint = getattr(args, f"{key}_ckpt{suffix}", None)
        alpha = getattr(args, f"{key}_alpha{suffix}", None)
        if checkpoint is None and alpha is None:
            continue
        ckpt_flag = f"--v62-aux-autonet-{bucket}-ckpt{suffix}"
        alpha_flag = f"--v62-aux-autonet-{bucket}-alpha{suffix}"
        if not has_v62_policy:
            raise ValueError(f"{ckpt_flag} and {alpha_flag} require a v6.2 policy in slot {suffix}")
        try:
            paths = legacy_paths if checkpoint is None else csv_items(checkpoint)
        except ValueError as exc:
            raise ValueError(f"{ckpt_flag}: {exc}") from exc
        if alpha is None:
            alpha = 1.0 if bucket == "sot" else legacy_alpha
        try:
            autonet_alpha(alpha, allow_zero=True)
        except ValueError as exc:
            raise ValueError(f"{alpha_flag}: {exc}") from exc
        if alpha > 0.0 and not paths:
            raise ValueError(f"Positive {alpha_flag} requires {ckpt_flag} or --v62-aux-autonet-ckpt{suffix}")
        routes[bucket] = (paths, alpha)
    return routes


def effective_policy_scale(model, use_q, scale):
    if scale <= 0:
        return 30.0 if getattr(model.config, "dueling_advantage", False) and not use_q else 1.0
    return float(scale)


def policy_log_softmax(logits, n_actions):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (n_actions,):
        raise ValueError("Policy prediction action count mismatch")
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite policy logit")
    if not n_actions:
        return logits
    shifted = logits - logits.max()
    return shifted - np.log(np.exp(shifted).sum())


def is_turn0(row):
    return (len(row["ev_src"]) == 0 and len(row["played"]) == 0
            and not np.any(np.asarray(row["tok_zone"]) == 6))


def is_eot(row):
    meta = row["ev_meta"]
    return len(meta) > 0 and int(meta[-1][0]) == 6 and int(meta[-1][1]) == 1


def remap_autonet_row(row, lut, comp_role_vocab=8):
    remapped = row.copy()
    # act_ids contains both source and target card IDs; act_info contains entity pointers.
    for key in ("tok_ids", "tok_comp_ids", "deck", "played", "ev_src", "ev_tgt", "act_ids"):
        if key in row:
            ids = np.asarray(row[key], dtype=np.int64)
            valid = (ids >= 0) & (ids < len(lut))
            remapped[key] = lut[np.where(valid, ids, 0)]
    return normalize_comp_roles_row(remapped, comp_role_vocab)


class MixedWorker(wire.InferenceWorker):
    def __init__(self, args):
        self.encoders = {}
        self.value_models = {}
        self.policy_ensembles = {}
        self.value_ensembles = {}
        self.mulligan_ensembles = {}
        self.aux_autonet = {}
        self.aux_autonet_value_routes = {}
        self.aux_autonet_policy = {}
        self.eot_mask_modes = {}
        self.v62_eot_only_value = getattr(args, "v62_eot_only_value", False)
        self.v62_cache = (V62Cache(getattr(args, "v62_cache_rows", 16384))
                          if getattr(args, "v62_cache", True) else None)
        self.v62_limit = args.max_batch or 32
        device_type = torch.device(args.device).type
        self.eval2x_profile = os.environ.get("STONE_EVAL2X_PROFILE") == "1"
        self.eval2x_stats = defaultdict(lambda: dict(calls=0, rows=0, seconds=0.0, batches=0))
        self.eval2x_last = 0.0
        self.v62_eot_mask = getattr(args, "v62_eot_mask", True)
        self.mw_encoder = (MWEncoder(os.environ.get("MW_VERIFY_ENCODER") == "1")
                           if os.environ.get("MW_FAST_ENCODER") == "1" else None)
        self.dtype = (torch.bfloat16 if args.bf16 and device_type in ("cuda", "mps")
                      else torch.float32)
        super().__init__(args.device, False, False)

    def cache_stats(self):
        return self.v62_cache.stats() if self.v62_cache is not None else {"enabled": False}

    def submit(self, loaded_slot, opcode, rows, *, policy_keys=None):
        batch_op = 3 if opcode == 1 and loaded_slot[0] in self.encoders else opcode
        return super().submit(loaded_slot, batch_op, rows, policy_keys=policy_keys)

    @staticmethod
    def _mask_v62_eot_row(row, eot_global_ids, eot_strip_ids, mode="legacy"):
        return mask_v62_eot_wire_row(row, eot_global_ids, eot_strip_ids, mode=mode)

    def add_v62(self, slot, path, args):
        policy_paths = csv_items(getattr(args, f"v62_policy_ensemble{slot}", None))
        value_paths = csv_items(getattr(args, f"v62_value_ensemble{slot}", None))
        mulligan_paths = csv_items(getattr(args, f"v62_mulligan_ckpt{slot}", None))
        autonet_paths = csv_items(getattr(args, f"v62_aux_autonet_ckpt{slot}", None))
        alpha = autonet_alpha(getattr(args, f"v62_aux_autonet_alpha{slot}", 0.5))
        autonet_routes = resolve_autonet_value_routes(args, autonet_paths, alpha, str(slot),
                                                      has_v62_policy=bool(path or policy_paths))
        autonet_policy_paths = csv_items(getattr(args, f"v62_aux_autonet_policy_ckpt{slot}", None))
        pol_alpha = autonet_alpha(getattr(args, f"v62_aux_autonet_policy_alpha{slot}", 0.0), allow_zero=True)
        policy_weights = ensemble_weights(policy_paths, getattr(args, f"v62_policy_weights{slot}", None))
        value_weights = ensemble_weights(value_paths, getattr(args, f"v62_value_weights{slot}", None))
        value_path = getattr(args, f"v62_value_ckpt{slot}", None)
        if value_path and value_paths:
            raise ValueError("Single value checkpoint and value ensemble are mutually exclusive")
        mode = getattr(args, f"v62_eot_mask_mode{slot}", None)
        if mode is None:
            mode = "legacy" if self.v62_eot_mask else "none"
        value_modes = ensemble_mask_modes(value_paths, getattr(args, f"v62_value_mask_modes{slot}", None), mode)
        if path is None:
            if not policy_paths:
                raise ValueError(f"Specify a V62 checkpoint or policy ensemble in slot {slot}")
            path = Path(policy_paths[0])
        use_q = getattr(args, f"use_q_head{slot}", False)
        scale = getattr(args, f"policy_logit_scale{slot}", 1.0)
        loaded = {}
        tok = None  # The anchor must resolve its own tokenizer before members can reuse it.

        def load_member(checkpoint, member_mode, q=False, logit_scale=1.0):
            variants = loaded.setdefault(Path(checkpoint).resolve(), {})
            if not variants:
                member = load_v62(Path(checkpoint), args.tokenizer, args.raw_heads, fallback_tokenizer=tok)
                key = member_mode, q, effective_policy_scale(member[0], q, logit_scale)
                variants[key] = member
            else:
                # The first variant already has the config needed to resolve automatic scaling.
                target = next(iter(variants.values()))[0]
                key = member_mode, q, effective_policy_scale(target, q, logit_scale)
                if key not in variants:
                    variants[key] = load_v62(Path(checkpoint), args.tokenizer, args.raw_heads, fallback_tokenizer=tok)
            return variants[key]

        model, tok = load_member(path, mode, use_q, scale)
        policy_members = [load_member(p, mode, use_q, scale) for p in policy_paths]
        value_members = [load_member(p, member_mode) for p, member_mode in zip(value_paths, value_modes)]
        mulligan_members = [load_member(p, mode) for p in mulligan_paths]
        single_value = load_member(value_path, mode) if value_path else None
        members = [*policy_members, *value_members, *mulligan_members]
        # Every member sees the same wire card IDs, including cards unknown to the anchor.
        card_tokens = set(tok.card_tokens)
        for _, member_tok in members:
            card_tokens.update(member_tok.card_tokens)
        if members and single_value:
            card_tokens.update(single_value[1].card_tokens)
        cards = list(dict.fromkeys(["", *sorted(card_tokens), "UNKNOWN", "UNK", "HIDDEN", "?"]))
        vocab = {card: i for i, card in enumerate(cards)}
        eot_cfg = AutoConfig(mask_eot_dead_features=True, eot_mask_version=3)
        masks = wire.eot_mask_tag_ids(vocab, eot_cfg)

        def register(member, member_mode, policy=False):
            target, target_tok = member
            q = use_q if policy else False
            if q and (not isinstance(target, V622Model) or target.q_head is None):
                raise ValueError(f"--use-q-head{slot} requires a V622Model with a Q head")
            if target not in self.encoders:
                self._register_v62(target, target_tok, cards, masks, q, scale if policy else 1.0)
                self.eot_mask_modes[target] = member_mode
            return target

        register((model, tok), mode, policy=True)
        if single_value:
            self.value_models[model] = register(single_value, mode)
        if policy_members:
            self.policy_ensembles[model] = [(register(m, mode, policy=True), w)
                                            for m, w in zip(policy_members, policy_weights)]
        if value_members:
            self.value_ensembles[model] = [(register(m, member_mode), w) for m, member_mode, w
                                          in zip(value_members, value_modes, value_weights)]
        if mulligan_members:
            self.mulligan_ensembles[model] = [(register(m, mode), 1.0 / len(mulligan_members))
                                             for m in mulligan_members]
        loaded_autonet = {}

        def load_autonet_members(paths):
            auxiliary = []
            for checkpoint in paths:
                resolved = Path(checkpoint).resolve()
                if resolved not in loaded_autonet:
                    aux, aux_vocab = load_checkpoint(checkpoint, self.device)
                    aux.eval()
                    cfg = aux.config
                    if cfg.arch_version != 3:
                        raise ValueError("Auxiliary AutoNet must use architecture 3 to match the v6.2 wire widths")
                    lut = np.asarray([aux_vocab.get(card, 0) for card in cards], dtype=np.int32)
                    loaded_autonet[resolved] = (aux, len(aux_vocab), cfg, lut, aux_vocab.get("TAG_406", 0),
                                                *wire.eot_mask_tag_ids(aux_vocab, cfg))
                auxiliary.append(loaded_autonet[resolved])
            return auxiliary

        if autonet_paths:
            auxiliary = load_autonet_members(autonet_paths)
            self.aux_autonet[model] = (auxiliary, alpha, getattr(args, f"v62_aux_autonet_turn0{slot}", False))
        if autonet_routes:
            self.aux_autonet_value_routes[model] = {
                bucket: (load_autonet_members(paths) if bucket_alpha > 0.0 else (), bucket_alpha)
                for bucket, (paths, bucket_alpha) in autonet_routes.items()
            }
        if autonet_policy_paths and pol_alpha > 0.0:
            self.aux_autonet_policy[model] = (load_autonet_members(autonet_policy_paths), pol_alpha)
        # AutoConfig describes the C# wire widths, independent of the transformer.
        self.slots[slot] = (model, vocab, AutoConfig(), 0)

    def _register_v62(self, model, tok, cards, masks, use_q, scale):
        model.to(device=self.device, dtype=self.dtype)
        cfg = model.config
        limits = dict(max_refs=cfg.max_refs, max_entities=cfg.max_entities, max_seq_len=cfg.max_seq_len,
                      max_events=getattr(cfg, "max_events", 64))
        if isinstance(model, V622Model):
            model.build_card_cache(tok)
            encoder = V622Encoder(tok, cfg.n_card_tokens, categorical=cfg.categorical,
                                  canonical_hand_slot=cfg.canonical_hand_slot, comp_role_vocab=cfg.comp_role_vocab,
                                  **limits)
        else:
            encoder = V62Encoder(tok, **limits)
        eot_global_ids, eot_strip_ids = masks
        scale = effective_policy_scale(model, use_q, scale)
        lookup = (build_wire_lookup(encoder, cards)
                  if isinstance(encoder, V622Encoder) and cfg.n_card_tokens == 1 else None)
        self.encoders[model] = encoder, cards, use_q, eot_global_ids, eot_strip_ids, float(scale), lookup

    @torch.inference_mode()
    def predict(self, model, vocab_size, cfg, opcode, rows, **kwargs):
        if not getattr(self, "eval2x_profile", False):
            return self._predict_mixed(model, vocab_size, cfg, opcode, rows, **kwargs)
        start = perf_counter()
        try:
            return self._predict_mixed(model, vocab_size, cfg, opcode, rows, **kwargs)
        finally:
            key = ("v62" if model in self.encoders else "legacy") + "_" + str(opcode)
            with self.lock:
                s = self.eval2x_stats[key]
                s["calls"] += 1
                s["rows"] += len(rows)
                s["seconds"] += perf_counter() - start
                if perf_counter() - self.eval2x_last >= 10:
                    self.eval2x_last = perf_counter()
                    print("EVAL2X_PROFILE " + json.dumps(self.eval2x_stats), flush=True)

    def _predict_mixed(self, model, vocab_size, cfg, opcode, rows, **kwargs):
        if model not in self.encoders:
            return super().predict(model, vocab_size, cfg, opcode, rows, **kwargs)
        if opcode not in (1, 2, 3):
            raise ValueError("Unsupported v6.2 opcode")
        policy = getattr(self, "policy_ensembles", {}).get(model)
        if opcode != 2:
            base_preds = (self._predict_ensemble(policy, opcode, rows) if policy
                          else self._predict_v62(model, opcode, rows))
            auxiliary_policy = getattr(self, "aux_autonet_policy", {}).get(model)
            if auxiliary_policy is not None and auxiliary_policy[1] > 0.0:
                return self._blend_autonet_policy(base_preds, *auxiliary_policy, opcode, rows)
            return base_preds
        auxiliary = getattr(self, "aux_autonet", {}).get(model)
        overrides = getattr(self, "aux_autonet_value_routes", {}).get(model)
        if overrides:
            return self._predict_routed_autonet(model, rows, auxiliary, overrides)
        if auxiliary is None:
            return self._predict_base_value(model, rows)
        members, alpha, turn0 = auxiliary
        selected, base_only = [], []
        for i, row in enumerate(rows):
            (selected if turn0 or not is_turn0(row) else base_only).append(i)
        results = [None] * len(rows)
        if base_only:
            for i, pred in zip(base_only, self._predict_base_value(model, [rows[i] for i in base_only]), strict=True):
                results[i] = pred
        if selected:
            selected_rows = [rows[i] for i in selected]
            values = self._predict_autonet(members, selected_rows)
            if alpha != 1.0:
                base = np.asarray(self._predict_base_value(model, selected_rows), dtype=np.float32)
                values = (1.0 - alpha) * base + alpha * values
            for i, pred in zip(selected, values, strict=True):
                results[i] = pred
        wire.validate_results(results, False)
        return results

    def _predict_routed_autonet(self, model, rows, auxiliary, overrides):
        base_route = (), 0.0
        legacy_route = auxiliary[:2] if auxiliary else base_route
        routes = {
            "turn0": overrides.get("turn0", legacy_route if auxiliary and auxiliary[2] else base_route),
            "eot": legacy_route,
            "sot": overrides.get("sot", legacy_route),
        }
        base_only, blended, aux_groups = [], [], {}
        for i, row in enumerate(rows):
            bucket = "turn0" if is_turn0(row) else "eot" if is_eot(row) else "sot"
            members, alpha = routes[bucket]
            if alpha == 0.0:
                base_only.append(i)
                continue
            # Share auxiliary batches even at different alphas, preserving member order and repeats.
            key = tuple(id(member) for member in members)
            aux_groups.setdefault(key, (members, []))[1].append(i)
            if alpha != 1.0:
                blended.append((i, alpha))

        results = [None] * len(rows)
        if base_only:
            base = self._predict_base_value(model, [rows[i] for i in base_only])
            for i, pred in zip(base_only, base, strict=True):
                results[i] = pred
        for members, indices in aux_groups.values():
            values = self._predict_autonet(members, [rows[i] for i in indices])
            for i, pred in zip(indices, values, strict=True):
                results[i] = pred
        if blended:
            indices, alphas = zip(*blended)
            base = np.asarray(self._predict_base_value(model, [rows[i] for i in indices]), dtype=np.float32)
            values = np.asarray([results[i] for i in indices], dtype=np.float32)
            base_weights = np.asarray([1.0 - alpha for alpha in alphas], dtype=np.float32)
            values = base_weights * base + np.asarray(alphas, dtype=np.float32) * values
            for i, pred in zip(indices, values, strict=True):
                results[i] = pred
        wire.validate_results(results, False)
        return results

    def _predict_autonet(self, members, rows):
        values = np.zeros(len(rows), dtype=np.float32)
        for model, size, cfg, lut, tag406, global_ids, eot_ids in members:
            remapped = [remap_autonet_row(row, lut, getattr(cfg, "comp_role_vocab", 8)) for row in rows]
            preds = super().predict(model, size, cfg, 2, remapped, tag406_id=tag406,
                                    global_strip_ids=global_ids, eot_strip_ids=eot_ids)
            if len(preds) != len(rows):
                raise ValueError("AutoNet prediction row count mismatch")
            values += np.asarray(preds, dtype=np.float32) / len(members)
        return values

    def _blend_autonet_policy(self, base_preds, members, alpha, opcode, rows):
        results = []
        for (value, logits), row in zip(base_preds, rows, strict=True):
            results.append((value, (1.0 - alpha) * policy_log_softmax(logits, len(row["act_ids"]))))
        for model, size, cfg, lut, tag406, global_ids, eot_ids in members:
            remapped = [remap_autonet_row(row, lut, getattr(cfg, "comp_role_vocab", 8)) for row in rows]
            preds = super().predict(model, size, cfg, opcode, remapped, tag406_id=tag406,
                                    global_strip_ids=global_ids, eot_strip_ids=eot_ids)
            if len(preds) != len(rows):
                raise ValueError("AutoNet prediction row count mismatch")
            for (_, blended), (_, logits) in zip(results, preds):
                blended += (alpha / len(members)) * policy_log_softmax(logits, len(blended))
        results = [(value, logits.astype(np.float32)) for value, logits in results]
        wire.validate_results(results, True)
        return results

    def _predict_base_value(self, model, rows):
        opcode = 2
        policy = getattr(self, "policy_ensembles", {}).get(model)
        value = getattr(self, "value_models", {}).get(model)
        values = getattr(self, "value_ensembles", {}).get(model) or ([(value, 1.0)] if value is not None else None)
        mulligan = getattr(self, "mulligan_ensembles", {}).get(model)
        if mulligan is None and values is None:
            return self._predict_v62(model, opcode, rows)
        if mulligan is None and not self.v62_eot_only_value:
            return self._predict_ensemble(values, opcode, rows)
        turn0_members = mulligan or policy or [(model, 1.0)]
        other_members = values or [(model, 1.0)]
        groups = ([], [])
        for i, row in enumerate(rows):
            turn0 = is_turn0(row)
            groups[0 if turn0 else 1].append(i)
        results = [None] * len(rows)
        for members, indices in zip((turn0_members, other_members), groups):
            if indices:
                preds = self._predict_ensemble(members, opcode, [rows[i] for i in indices])
                for i, pred in zip(indices, preds, strict=True):
                    results[i] = pred
        return results

    def _predict_ensemble(self, members, opcode, rows):
        if len(members) == 1 and members[0][1] == 1.0:
            return self._predict_v62(members[0][0], opcode, rows)
        values = np.zeros(len(rows), dtype=np.float32)
        logits = [np.zeros(len(row["act_ids"]), dtype=np.float32) for row in rows] if opcode != 2 else None
        for target, weight in members:
            # _predict_v62 has already applied this member's logit scale and mask mode.
            preds = self._predict_v62(target, opcode, rows)
            if len(preds) != len(rows):
                raise ValueError("Ensemble prediction row count mismatch")
            for i, pred in enumerate(preds):
                if logits is not None:
                    value, member_logits = pred
                    member_logits = np.asarray(member_logits, dtype=np.float32)
                    if member_logits.shape != logits[i].shape:
                        raise ValueError("Ensemble prediction action count mismatch")
                    logits[i] += np.float32(weight) * member_logits
                else:
                    value = pred
                values[i] += np.float32(weight) * np.float32(value)
        results = list(values) if logits is None else list(zip(values, logits))
        wire.validate_results(results, opcode != 2)
        return results

    def _predict_v62(self, model, opcode, rows):
        encoder, cards, use_q, eot_global_ids, eot_strip_ids, logit_scale, lookup = self.encoders[model]
        mode = self.eot_mask_modes.get(model, "legacy" if self.v62_eot_mask else "none")
        results = [None] * len(rows)
        cache = self.v62_cache
        unique, keys, destinations = [], [], []
        pending = {}
        for i, row in enumerate(rows):
            if opcode == 2:
                row = self._mask_v62_eot_row(row, eot_global_ids, eot_strip_ids, mode)
                row = dict(row, act_ids=[], act_info=[], act_flags=[])
            key = None
            if cache is not None:
                key = _v62_row_key((id(model), mode), opcode == 2, row, encoder.max_events)
                if key in pending:
                    cache.dedupe_hits += 1
                    destinations[pending[key]].append(i)
                    continue
                results[i] = cache.get(key)
                if results[i] is not None:
                    continue
                pending[key] = len(unique)
            unique.append(row)
            keys.append(key)
            destinations.append([i])

        fast = lookup is not None and all(_in_range(r, len(cards)) for r in unique)
        if fast:
            lengths = [estimate_wire_seq_len(r, encoder.max_events, encoder.max_seq_len) for r in unique]
            order = sorted(range(len(unique)), key=lengths.__getitem__)
        else:
            steps = [encoder.encode_wire_row(r, cards) for r in unique]
            order = sorted(range(len(unique)), key=lambda i: steps[i].value_pos)
        groups = [order[start:start + self.v62_limit] for start in range(0, len(order), self.v62_limit)]
        for indices in groups:
            if fast:
                rows_to_encode = [unique[i] for i in indices]
                encode = self.mw_encoder or encode_wire_batch_v2
                batch = encode(rows_to_encode, encoder, *lookup)
            else:
                group = [steps[i] for i in indices]
                batch = (collate_steps_v2(group, encoder.tokenizer, use_cache=True)
                         if isinstance(encoder, V622Encoder) else collate_steps(group))
            if self.device.type == "cuda":
                batch = {k: t.pin_memory() for k, t in batch.items()}
            batch = {k: t.to(self.device, dtype=self.dtype if t.is_floating_point() else t.dtype,
                             non_blocking=True) for k, t in batch.items()}
            if use_q:
                _, values, logits = model(batch, return_q=True)
            elif isinstance(model, V622Model):
                logits, values = model(batch, value_only=opcode == 2)
            else:
                logits, values = model(batch)
            values = values.float().cpu().numpy()
            if opcode != 2:
                logits = logits.float().cpu().numpy()
                if logit_scale != 1.0:
                    logits = logits * logit_scale
            for j, i in enumerate(indices):
                result = (values[j] if opcode == 2 else
                          (values[j], logits[j, :len(unique[i]["act_ids"])].copy()))
                for dst in destinations[i]:
                    results[dst] = result
        wire.validate_results(results, opcode != 2)
        if cache is not None:
            for key, dst in zip(keys, destinations):
                cache.put(key, results[dst[0]])
        return results


class MixedAutoServer(wire.AutoServer):
    def control(self, request):
        result = super().control(request)
        if request["op"] == "stats":
            result["v62_cache"] = self.worker.cache_stats()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--raw-heads", type=int, help="Attention heads for nonstandard raw weights")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eot-mask-version", type=int, default=3)
    parser.add_argument("--v62-eot-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--v62-eot-only-value", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--v62-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--v62-cache-rows", type=int, default=16384)
    parser.add_argument("--max-batch", type=int)
    parser.add_argument("--coalesce-ms", type=float, default=1.0)
    parser.add_argument("--cpu-threads", type=int, default=1)
    for slot in range(2):
        parser.add_argument(f"--v62-eot-mask-mode{slot}", choices=EOT_MASK_MODES)
        value_group = parser.add_mutually_exclusive_group()
        value_group.add_argument(f"--v62-value-ckpt{slot}", type=Path)
        value_group.add_argument(f"--v62-value-ensemble{slot}")
        for option in ("policy-ensemble", "policy-weights", "value-weights", "value-mask-modes", "mulligan-ckpt"):
            parser.add_argument(f"--v62-{option}{slot}")
        parser.add_argument(f"--v62-aux-autonet-ckpt{slot}")
        parser.add_argument(f"--v62-aux-autonet-alpha{slot}", type=float, default=0.5)
        parser.add_argument(f"--v62-aux-autonet-turn0{slot}", action=argparse.BooleanOptionalAction, default=False)
        add_autonet_value_args(parser, str(slot))
        parser.add_argument(f"--v62-aux-autonet-policy-ckpt{slot}")
        parser.add_argument(f"--v62-aux-autonet-policy-alpha{slot}", type=float, default=0.0)
        parser.add_argument(f"--use-q-head{slot}", action=argparse.BooleanOptionalAction, default=False)
        parser.add_argument(f"--policy-logit-scale{slot}", type=float, default=1.0)
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--v62-ckpt{slot}", type=Path)
        group.add_argument(f"--legacy-ckpt{slot}", type=Path)
    args = parser.parse_args()
    for slot in range(2):
        try:
            policy = csv_items(getattr(args, f"v62_policy_ensemble{slot}"))
            values = csv_items(getattr(args, f"v62_value_ensemble{slot}"))
            mulligan = csv_items(getattr(args, f"v62_mulligan_ckpt{slot}"))
            auxiliary = csv_items(getattr(args, f"v62_aux_autonet_ckpt{slot}"))
            alpha = autonet_alpha(getattr(args, f"v62_aux_autonet_alpha{slot}"))
            has_v62_policy = (not getattr(args, f"legacy_ckpt{slot}")
                              and bool(policy or getattr(args, f"v62_ckpt{slot}")))
            resolve_autonet_value_routes(args, auxiliary, alpha, str(slot), has_v62_policy=has_v62_policy)
            auxiliary_policy = csv_items(getattr(args, f"v62_aux_autonet_policy_ckpt{slot}"))
            pol_alpha = autonet_alpha(getattr(args, f"v62_aux_autonet_policy_alpha{slot}"), allow_zero=True)
            ensemble_weights(policy, getattr(args, f"v62_policy_weights{slot}"))
            ensemble_weights(values, getattr(args, f"v62_value_weights{slot}"))
            ensemble_mask_modes(values, getattr(args, f"v62_value_mask_modes{slot}"), "legacy")
            if (policy or values or mulligan or auxiliary or auxiliary_policy or pol_alpha > 0) and not has_v62_policy:
                raise ValueError(f"Ensembles require a v6.2 policy in slot {slot}")
        except ValueError as exc:
            parser.error(str(exc))
    if args.max_batch is not None and args.max_batch < 1:
        parser.error("--max-batch must be positive")
    if not math.isfinite(args.coalesce_ms) or args.coalesce_ms < 0:
        parser.error("--coalesce-ms must be finite and nonnegative")
    if args.cpu_threads < 1 or (args.cpu_threads != 1 and torch.device(args.device).type != "cpu"):
        parser.error("--cpu-threads must be positive and can only be changed for CPU inference")
    torch.set_num_threads(args.cpu_threads)
    # The original queue reads process-wide limits. Mixed batches are split
    # again after length sorting so the v6.2 forward pass stays within its cap.
    wire.DEFAULT_BATCH = args.max_batch or (256 if args.legacy_ckpt0 or args.legacy_ckpt1 else 32)
    wire.COALESCE_SEC = args.coalesce_ms / 1000
    worker = MixedWorker(args)
    try:
        for slot in range(2):
            path = getattr(args, f"v62_ckpt{slot}")
            if path or getattr(args, f"v62_policy_ensemble{slot}"):
                worker.add_v62(slot, path, args)
            elif path := getattr(args, f"legacy_ckpt{slot}"):
                if getattr(args, f"use_q_head{slot}"):
                    parser.error(f"--use-q-head{slot} requires --v62-ckpt{slot}")
                worker.reload(slot, str(path), eot_mask_version=args.eot_mask_version)
        if not worker.slots:
            parser.error("Specify at least one checkpoint")
        with MixedAutoServer(("127.0.0.1", args.port), worker, static_weights=True) as server:
            print(f"READY {server.server_address[1]}", flush=True)
            server.serve_forever()
    finally:
        worker.close()
        if worker.mw_encoder is not None:
            worker.mw_encoder.report()
        if worker.eval2x_profile:
            print("EVAL2X_PROFILE " + json.dumps(worker.eval2x_stats), flush=True)


if __name__ == "__main__":
    main()
