import numpy as np
import pytest

from gradientclimb.simulation import FINISH_DISTANCE, VectorHillEnv


def test_same_course_and_actions_have_identical_trajectories():
    a = VectorHillEnv(num_envs=1, seed=19, terrain="rough", auto_reset=False)
    b = VectorHillEnv(num_envs=1, seed=19, terrain="rough", auto_reset=False)
    first, _ = a.reset(400)
    second, _ = b.reset(400)
    np.testing.assert_array_equal(first, second)
    for index in range(90):
        action = np.array([1 if index % 9 < 6 else 2])
        aa = a.step(action)
        bb = b.step(action)
        np.testing.assert_array_equal(aa[0], bb[0])
        assert a.state(samples=8) == b.state(samples=8)
        if aa[4]["episodes"]:
            assert aa[4]["episodes"] == bb[4]["episodes"]
            break


def test_finish_score_outranks_incomplete_and_episode_requires_restart():
    env = VectorHillEnv(num_envs=1, seed=1, auto_reset=False)
    env.best_x[0] = FINISH_DISTANCE
    _, _, terminated, _, info = env.step(np.array([0]))
    assert terminated[0]
    assert info["episodes"][0]["termination"] == "finish"
    assert info["episodes"][0]["score"] > 2000
    with pytest.raises(RuntimeError):
        env.step(np.array([0]))
    env.reset(1)
    assert not env.done[0]
    assert env.score() == 0


@pytest.mark.parametrize("terrain", ["rolling", "rough", "alpine"])
def test_terrain_generation_is_repeatable_and_differs_by_seed(terrain):
    env = VectorHillEnv(num_envs=1, terrain=terrain)
    env.reset(123)
    heights_1, slopes_1 = env.ground(np.linspace(0, 300, 151)[None, :])
    env.reset(123)
    heights_2, slopes_2 = env.ground(np.linspace(0, 300, 151)[None, :])
    np.testing.assert_array_equal(heights_1, heights_2)
    np.testing.assert_array_equal(slopes_1, slopes_2)
    env.reset(124)
    heights_3, _ = env.ground(np.linspace(0, 300, 151)[None, :])
    assert not np.array_equal(heights_1, heights_3)
