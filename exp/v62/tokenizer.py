import heapq
import json
import re
from collections import Counter, defaultdict
import os
from pathlib import Path

SPECIAL = "pad text missing unknown event dense entity component deck played action value sep bos_glossary bos_history bos_state".split()
PIECE = re.compile(r" ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+")


def catalog():
    root = Path(__file__).resolve().parents[1]
    prompts = {}
    for path in ("runs/v82-assets/card_prompts.json", "afterstate/raw_policy/p3722_prompts.json"):
        prompts.update(json.loads((root / path).read_text(encoding="utf-8-sig")))
    export = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve() / "data/cards-export.json"
    if export.is_file():
        if __package__ == "exp.v62":
            from ..build_v82_embeddings import card_prompt
        else:
            from build_v82_embeddings import card_prompt
        by_id = {rec["Id"]: rec for rec in json.loads(export.read_text(encoding="utf-8-sig"))}
        for card, rec in by_id.items():
            if not prompts.get(card, "").strip():
                prompts[card] = card_prompt(rec, by_id)
    return prompts


def base(piece):
    return tuple(b + 16 for b in piece.encode())


def merge(word, pair, idx):
    out = []
    i = 0
    while i < len(word):
        if word[i:i+2] == pair:
            out.append(idx)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class V62Tokenizer:
    def __init__(self, merges=(), cards=None):
        self.vocab = [f"<{s}>".encode() for s in SPECIAL] + [bytes([i]) for i in range(256)]
        self.ranks = {}
        for a, b in merges:
            self.ranks[a, b] = len(self.vocab)
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.card_tokens = {k: tuple(v) for k, v in (cards or {}).items()}
        self._cache = {}

    @classmethod
    def train(cls, prompts=None, vocab_size=4096):
        prompts = catalog() if prompts is None else prompts
        freq = Counter(p for t in prompts.values() for p in PIECE.findall(re.sub(r"\s+", " ", t)))
        words = {p: base(p) for p in freq}
        counts, owners = Counter(), defaultdict(set)

        def update(p, sign, changed):
            w = words[p]
            for pair in zip(w, w[1:]):
                counts[pair] += sign * freq[p]
                changed.add(pair)
                if sign > 0:
                    owners[pair].add(p)
                else:
                    owners[pair].discard(p)

        changed = set()
        for p in words:
            update(p, 1, changed)
        heap, merges = [], []
        for idx in range(272, vocab_size):
            for pair in changed:
                if counts[pair]:
                    heapq.heappush(heap, (-counts[pair], pair))
            while heap:
                neg, pair = heapq.heappop(heap)
                if counts[pair] == -neg:
                    break
            else:
                break
            merges.append(pair)
            changed.clear()
            for p in tuple(owners[pair]):
                update(p, -1, changed)
                words[p] = merge(words[p], pair, idx)
                update(p, 1, changed)
        tok = cls(merges)
        tok._cache.update(words)
        tok.card_tokens = {k: tuple(tok.encode_text(t)) for k, t in prompts.items()}
        return tok

    def encode_text(self, text: str) -> list[int]:
        out = []
        # Whitespace runs have no trained merges. Keep their bytes for exact decoding.
        for p in PIECE.findall(text):
            if p not in self._cache:
                w = base(p)
                while len(w) > 1:
                    idx, pair = min((self.ranks.get(pair, len(self.vocab)), pair)
                                    for pair in zip(w, w[1:]))
                    if idx == len(self.vocab):
                        break
                    w = merge(w, pair, idx)
                self._cache[p] = w
            out.extend(self._cache[p])
        return out

    def decode_text(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode()

    def encode_card(self, card_id: str):
        return self.card_tokens.get(card_id, ()), card_id not in self.card_tokens

    def save(self, path):
        Path(path).write_text(json.dumps(dict(merges=list(self.ranks), cards=self.card_tokens),
                                         sort_keys=True, separators=(",", ":")), encoding="utf8")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf8")))
