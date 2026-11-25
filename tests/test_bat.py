import numpy as np
import pytest
from tailguard.bat import Candidate, ParetoArchive, BatConfig, BinaryBatOptimizer
from tailguard.methods import c_gamma


def _candidate(risk, size, d=10):
    mask = np.array([True] * size + [False] * (d - size))
    return Candidate(mask, np.array([.5, .5]), risk)


def test_archive_removes_dominated_and_keeps_tradeoff():
    archive = ParetoArchive()
    assert archive.add(_candidate(.2, 7))
    assert archive.add(_candidate(.15, 8))
    assert archive.add(_candidate(.25, 4))
    assert not archive.add(_candidate(.4, 9))
    assert len(archive.points) == 3
    assert archive.add(_candidate(.1, 3))
    assert len(archive.points) == 1
    assert archive.compromise().risk == pytest.approx(.1)


def test_hyperparameter_mappings():
    assert c_gamma(np.array([0., 0.])) == (2 ** -5, 2 ** -12)
    assert c_gamma(np.array([1., 1.])) == (2 ** 8, 2 ** 3)


def test_optimizer_seeded_and_never_empty():
    def evaluator(mask, theta):
        return [float(.1 + .02 * mask.sum() + .03 * theta[0]), .1, .2, .15, .1, .11]
    config = BatConfig(population=3, iterations=2)
    opt1 = BinaryBatOptimizer(4, evaluator, 42, config)
    opt2 = BinaryBatOptimizer(4, evaluator, 42, config)
    p1, p2 = opt1.fit(), opt2.fit()
    assert p1.mask.sum() >= 1
    assert np.array_equal(p1.mask, p2.mask)
    assert np.array_equal(p1.theta, p2.theta)
    assert len(opt1.trace) == 2
