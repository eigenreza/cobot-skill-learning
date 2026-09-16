import numpy as np
from cobot.env import ManipulationEnv
from cobot.perturbations import PerturbedEnv


def test_neutral_change_preserves_physics():
    first, second = ManipulationEnv(), PerturbedEnv()
    try:
        np.testing.assert_allclose(first.reset(10009), second.reset(10009), atol=1e-7)
        for action in [[.2, -.1, .05]] * 5:
            np.testing.assert_allclose(first.step(action)[0], second.step(action)[0], atol=1e-7)
    finally:
        first.close(); second.close()


def test_actuator_delay_is_exact_and_resets():
    env = PerturbedEnv(perturbation={"actuator_delay_ms":100})
    try:
        env.reset(10000)
        command=np.array([.4,.2,.1])
        env.step(command); np.testing.assert_array_equal(env.last_action, [0,0,0])
        env.step(-command); np.testing.assert_array_equal(env.last_action, [0,0,0])
        env.step(command); np.testing.assert_array_equal(env.last_action, command)
        env.reset(10000); env.step(command)
        np.testing.assert_array_equal(env.last_action, [0,0,0])
    finally: env.close()


def test_mass_and_noise_are_controlled():
    base = PerturbedEnv(); altered = PerturbedEnv(perturbation={"mass_multiplier":2.,"state_noise_std_m":.01})
    try:
        body=base.model.body("object").id
        assert altered.model.body_mass[body] == 2*base.model.body_mass[body]
        first=altered.reset(10010); second=altered.reset(10010)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(base.reset(10010)[11:], first[11:],atol=1e-5)
    finally:base.close();altered.close()
