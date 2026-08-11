import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
MODULE_PATH = SCRIPTS / "sae_preservation.py"
SPEC = importlib.util.spec_from_file_location("sae_preservation", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_topk_overlap_identity_and_disjoint():
    source = np.asarray([5.0, 4.0, 3.0, 2.0, 1.0])
    assert MODULE.topk_overlap(source, source.copy(), 2) == 1.0
    shifted = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    assert MODULE.topk_overlap(source, shifted, 2) == 0.0


def test_retained_at_100_style_relaxes_exact_overlap():
    source = np.asarray([9.0, 8.0, 7.0, 0.0, 0.0, 0.0])
    reconstructed = np.asarray([1.0, 6.0, 5.0, 9.0, 8.0, 7.0])
    strict = MODULE.topk_overlap(source, reconstructed, 3)
    relaxed = MODULE.topk_retained_at_k(source, reconstructed, 3, 6)
    assert strict < relaxed
    assert relaxed == 1.0


def test_projected_direction_cosine_identity():
    directions = np.eye(3, dtype=np.float32)
    components = np.eye(3, dtype=np.float32)
    observed = MODULE.projected_direction_cosines_pca(directions, components, 3)
    np.testing.assert_allclose(observed, np.ones(3), atol=1e-7)


def test_top_two_margin():
    assert np.isclose(MODULE.top_two_margin(np.asarray([0.1, 0.7, 0.4])), 0.3)
