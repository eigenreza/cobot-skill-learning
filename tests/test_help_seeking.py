import numpy as np
from cobot.help_seeking import AssistanceGate, correction_chunks


def test_help_follows_slowdown_and_requires_stable_recovery():
    gate=AssistanceGate()
    assert gate.update(True,0)=="slow"
    assert gate.update(False,9)=="slow"
    assert gate.update(False,10)=="helper"
    assert gate.interventions==1
    for tick in [12,16,20,24]:assert gate.update(False,tick,True,True)=="helper"
    assert gate.update(False,28,True,True)=="policy"
    assert gate.update(True,29)=="slow"
    assert gate.update(True,39)=="helper"
    assert gate.interventions==2


def test_correction_chunks_do_not_cross_helper_segments():
    segments=[(np.zeros((2,56)),np.ones((2,3))),(np.ones((3,56)),np.full((3,3),2))]
    observations,actions=correction_chunks(segments)
    assert observations.shape==(5,56)
    np.testing.assert_array_equal(actions[:2],np.ones((2,8,3)))
    np.testing.assert_array_equal(actions[2:],np.full((3,8,3),2))
