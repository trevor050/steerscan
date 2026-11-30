from __future__ import annotations

import numpy as np
import pytest

from steerscan.probe import LinearProbe, last_token_features


def _fake_hidden_states(n_layers: int = 6, batch: int = 2, seq: int = 5, hidden: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=(batch, seq, hidden)).astype(np.float32) for _ in range(n_layers + 1))


def test_last_token_features_indexing() -> None:
    hs = _fake_hidden_states()
    x = last_token_features(hs, [1, 3])
    np.testing.assert_array_equal(x, np.concatenate([hs[2][0, -1], hs[4][0, -1]]))
    xb = last_token_features(hs, [1, 3], batch_index=None)
    assert xb.shape == (2, 8)
    np.testing.assert_array_equal(xb[1], np.concatenate([hs[2][1, -1], hs[4][1, -1]]))
    xr = last_token_features(hs, [0], token_index=[2, 4], batch_index=None)
    np.testing.assert_array_equal(xr[0], hs[1][0, 2])
    np.testing.assert_array_equal(xr[1], hs[1][1, 4])
    with pytest.raises(ValueError):
        last_token_features(hs, [6])


def test_probe_score_and_roundtrip(tmp_path) -> None:
    hs = _fake_hidden_states()
    rng = np.random.default_rng(1)
    w = rng.normal(size=8).astype(np.float32)
    probe = LinearProbe(
        {"format": "steerscan.probe/1", "layers": [1, 3], "w": w.tolist(), "b": 0.5, "thresholds": {"0.001": 1.0}}
    )
    x = last_token_features(hs, [1, 3])
    assert probe.score(x) == pytest.approx(float(x.astype(np.float64) @ w.astype(np.float64) + 0.5), rel=1e-6)
    assert probe.score_hidden_states(hs) == pytest.approx(probe.score(x))
    r = probe.scan(x)
    assert r.flagged == (r.score > 1.0)
    path = tmp_path / "p.json"
    probe.save(path)
    again = LinearProbe.from_file(path)
    assert again.score(x) == probe.score(x)
    with pytest.raises(ValueError):
        probe.score(np.zeros(7))


def test_shipped_qwen_probe() -> None:
    probe = LinearProbe.qwen35_4b()
    assert probe.layers == [8, 12, 16, 20, 24, 28]
    assert probe.w.shape == (6 * 2560,)
    assert probe.threshold(0.001) == pytest.approx(3.8576, abs=1e-3)
    assert probe.model["model"] == "Qwen/Qwen3.5-4B"


def test_composition_equals_sklearn_pipeline() -> None:
    pytest.importorskip("sklearn")
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from steerscan.fit import compose_linear, fit_probe

    rng = np.random.default_rng(0)
    n, d = 400, 60
    X = rng.normal(size=(n, d)).astype(np.float32) * rng.uniform(0.1, 5, size=d) + rng.normal(size=d) * 3
    y = (X[:, :3].sum(1) + rng.normal(size=n) > 0).astype(int)
    sc = StandardScaler().fit(X)
    pca = PCA(16, random_state=0).fit(sc.transform(X))
    clf = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(pca.transform(sc.transform(X)), y)
    w, b = compose_linear(sc, pca, clf)
    ref = clf.decision_function(pca.transform(sc.transform(X)))
    np.testing.assert_allclose(X.astype(np.float64) @ w + b, ref, rtol=1e-5, atol=1e-5)

    cal = rng.normal(size=(200, d)).astype(np.float32)
    model = fit_probe(X, y, cal, n_components=16, layers=[3], model="toy")
    probe = LinearProbe(model)
    np.testing.assert_allclose(probe.score(X), ref, rtol=1e-4, atol=1e-4)
    assert probe.threshold(0.01) == pytest.approx(float(np.quantile(probe.score(cal), 0.99)), rel=1e-5)


def test_recorder_matches_hidden_states() -> None:
    torch = pytest.importorskip("torch")
    from steerscan.probe import LastTokenRecorder, find_decoder_layers

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, h):
            return (h + torch.tanh(self.lin(h)),)

    class LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([Block() for _ in range(5)])

    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = torch.nn.Module()
            self.visual.layers = torch.nn.ModuleList([Block() for _ in range(9)])
            self.language_model = LM()

        def forward(self, h):
            hs = [h]
            for blk in self.language_model.layers:
                h = blk(h)[0]
                hs.append(h)
            return tuple(hs)

    torch.manual_seed(0)
    model = Toy()
    assert find_decoder_layers(model) is model.language_model.layers
    x = torch.randn(2, 7, 4)
    with LastTokenRecorder(model, [1, 3]) as rec, torch.no_grad():
        hs = model(x)
        model(torch.randn(2, 1, 4))  # a decode step must not overwrite the prefill capture
    np.testing.assert_allclose(rec.features(), last_token_features(hs, [1, 3]), rtol=1e-6)
    np.testing.assert_allclose(rec.features(None), last_token_features(hs, [1, 3], batch_index=None), rtol=1e-6)
    assert not model.language_model.layers[1]._forward_hooks
