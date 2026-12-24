from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exp.v62.tokenizer import V62Tokenizer
from exp.v62_value_lab import build_fused_embeddings as builder


def test_centered_projection_fixed_sign_and_variance():
    rows = np.array([[3., 0., 0.], [-3., 0., 0.], [0., 2., 0.], [0., -2., 0.],
                     [0., 0., 1.], [0., 0., -1.]])
    projected, explained = builder.project(rows + 8, dim=2)
    np.testing.assert_allclose(projected, rows[:, :2], atol=1e-12)
    np.testing.assert_array_equal(builder.project(rows + 8, dim=2)[0], projected)
    assert explained == pytest.approx(13 / 14)


def test_embedding_union_and_independent_half_norms():
    base = {"both": [0., 4.], "base-only": [1., 0.]}
    vp3 = {"both": [8., 0.], "vp3-only": [-2., 0.]}
    fused = builder.fuse(base, vp3, dim=2)
    assert list(fused) == ["base-only", "both", "vp3-only"]
    np.testing.assert_allclose(fused["both"], [0, np.sqrt(.5), np.sqrt(.5), 0])
    np.testing.assert_equal(fused["base-only"], [1, 0, 0, 0])
    np.testing.assert_equal(fused["vp3-only"], [0, 0, -1, 0])
    assert builder.cosine(base, "both", "vp3-only") is None
    assert builder.cosine(fused, "both", "vp3-only") == pytest.approx(-np.sqrt(.5))


def test_reader_uses_catalog_order_and_optional_card_delta():
    tok = V62Tokenizer(cards={"z": [12], "a": [8, 12]})
    weight = torch.zeros(3, 384)
    weight[1, :] = 1
    weight[2, :] = 9

    def reader(ids, mask):
        assert ids.device.type == "cpu" and torch.equal(mask, ids.ne(0))
        x = ids.sum(dim=1).float()[:, None, None].expand(-1, 1, 384)
        return torch.cat((x, x + 2), dim=1)

    model = SimpleNamespace(config=SimpleNamespace(d_model=384), reader=reader,
                            card_id_delta=SimpleNamespace(weight=weight, num_embeddings=3))
    cards, vectors = builder.reader_vectors(model, tok, batch_size=1)
    assert cards == ["a", "z"]
    np.testing.assert_equal(vectors, np.full((2, 384), 22))
    model.card_id_delta = None
    np.testing.assert_equal(builder.reader_vectors(model, tok, batch_size=2)[1][:, 0], [21, 13])
