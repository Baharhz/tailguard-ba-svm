import numpy as np
import pytest
from tailguard.objectives import (diagnostic_loss, upper_tail_risk,
                                  dominates, normalized_utilities, expected_calibration_error)


def test_weighted_classwise_error():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 0])
    assert diagnostic_loss(y, pred) == pytest.approx(.5)
    assert diagnostic_loss(y, y) == 0
    assert diagnostic_loss(y, 1 - y) == pytest.approx(1)


def test_cvar_topk_is_not_exact_equation_for_six_losses():
    losses = [0, 0, 0, 0, 1, 2]
    assert upper_tail_risk(losses, .75, "topk") == pytest.approx(1.5)
    assert upper_tail_risk(losses, .75, "exact") == pytest.approx(5. / 3.)


def test_tail_limits():
    assert upper_tail_risk([.1, .2, .3, .4], 0, "exact") == pytest.approx(.25)
    assert upper_tail_risk([.1, .2, .3, .4], .9, "exact") == pytest.approx(.4)
    with pytest.raises(ValueError):
        upper_tail_risk([], .75)
    with pytest.raises(ValueError):
        upper_tail_risk([1, np.nan])


def test_domination_and_normalization():
    assert dominates((.10, .4), (.15, .5))
    assert not dominates((.10, .7), (.15, .5))
    u = normalized_utilities(np.array([[.1, .8], [.3, .2]]))
    assert np.allclose(u, [.2, .8])


def test_calibration_error():
    assert expected_calibration_error(np.array([0, 1]), np.array([0, 1])) == 0
