import numpy as np
from scipy.optimize import linprog

from cobot.execution import ActionScheduler
from cobot.safety import Capsule, filter_command, scale_command
from cobot.path_safety import StopReplanner, primary_summary


def test_scalar_solution_matches_independent_linear_program():
    rng = np.random.default_rng(593)
    for _ in range(150):
        nominal = rng.uniform(-1, 1, 3)
        matrix = rng.normal(size=(10, 3))
        bound = rng.uniform(-1, 1, 10)
        expected = linprog([-1.0], A_ub=-(matrix @ nominal)[:, None],
                           b_ub=-bound, bounds=[(0, 1)], method="highs")
        command, feasible = scale_command(nominal, matrix, bound)
        assert feasible == expected.success
        if feasible:
            np.testing.assert_allclose(command, nominal * expected.x[0], atol=1e-9)
            assert np.min(matrix @ command - bound) >= -1e-9
        else:
            np.testing.assert_array_equal(command, np.zeros(3))


def test_scalar_solution_handles_stopping_empty_and_impossible_rows():
    nominal = np.array([1., .3, -.4])
    action, feasible = scale_command(nominal, np.empty((0, 3)), np.empty(0))
    assert feasible
    np.testing.assert_array_equal(action, nominal)
    action, feasible = scale_command(nominal, np.array([[-1., 0, 0]]), np.array([0.]))
    assert feasible
    np.testing.assert_array_equal(action, np.zeros(3))
    action, feasible = scale_command(nominal, np.zeros((1, 3)), np.array([.1]))
    assert not feasible
    np.testing.assert_array_equal(action, np.zeros(3))


def test_path_emergency_is_explicit_and_only_below_fixed_distance():
    maps = np.repeat((np.eye(3) * .15)[None], 2, axis=0)
    robot = Capsule(np.array([[-.1, 0, 0], [.1, 0, 0]]), .04, maps)
    for clearance in [.015, .005]:
        human = Capsule(robot.points + [0, .08 + clearance, 0], .04)
        action, info = filter_command([0, 1, 0], [robot], [human], "path",
                                      prediction_seconds=.5, critical_distance=.01, human_speed=0.)
        assert info["emergency_retreat"] == (clearance < .01)
        assert not info["prediction_certified"]
        if clearance >= .01:
            np.testing.assert_array_equal(action, np.zeros(3))
            assert not info["feasible"]
        else:
            assert action[1] < 0


def test_flush_rejects_inflight_results_and_restarts_at_current_tick():
    scheduler = ActionScheduler("rtc")
    ticket = scheduler.begin(0, 3)
    scheduler.flush(2)
    assert not scheduler.complete(ticket, np.ones((8, 3)))
    assert scheduler.needs_request(2)
    fresh = scheduler.begin(2, 0)
    np.testing.assert_array_equal(fresh.previous, 0)
    assert fresh.identifier != ticket.identifier
    scheduler.complete(fresh, np.ones((8, 3)) * .2)
    np.testing.assert_allclose(scheduler.action(2), .2)


def test_stop_replanning_uses_consecutive_filtered_stops():
    scheduler = ActionScheduler("wait")
    monitor = StopReplanner(.15, .05)
    ticket = scheduler.begin(0, 0)
    scheduler.complete(ticket, np.ones((8, 3)))
    scheduler.action(0)
    assert not monitor.observe(np.ones(3), np.zeros(3), scheduler, 1)
    assert not monitor.observe(np.ones(3), np.zeros(3), scheduler, 2)
    assert monitor.observe(np.ones(3), np.zeros(3), scheduler, 3)
    assert scheduler.needs_request(3)
    assert not monitor.observe(np.ones(3), np.zeros(3), scheduler, 4)
    assert not monitor.observe(np.ones(3), np.ones(3), scheduler, 5)
    assert monitor.stopped_steps == 0


def test_primary_endpoint_excludes_late_success_and_late_violation():
    rows = [{"seconds": .05 * (i+1), "distance": .1, "before_distance": .1,
             "feasible": True, "prediction_error": 0., "speed_scale": 1.,
             "tool_speed": .02, "emergency_retreat": False, "replan": False}
            for i in range(500)]
    rows[400]["distance"] = 0.
    positions = np.zeros((501, 3))
    summary = primary_summary(rows, positions, success=True, success_seconds=20.05)
    assert not summary["success"] and summary["success_seconds"] is None
    assert summary["seconds"] == 15 and summary["steps"] == 300
    assert not summary["violation"] and not summary["moving_violation"]
    rows[100]["distance"] = .03
    assert primary_summary(rows, positions, False, None)["moving_violation"]
    rows[100]["tool_speed"] = .01
    assert not primary_summary(rows, positions, False, None)["moving_violation"]


def test_feasible_scalar_braking_preserves_predicted_capsule_distance():
    from cobot.safety import separation_constraints, capsule_distance
    rng = np.random.default_rng(627)
    feasible_count = 0
    for _ in range(1000):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        direction = rotation[:, 1]
        points = np.array([[-.1, 0, 0], [.1, 0, 0]]) @ rotation.T
        maps = np.repeat((np.eye(3) * .15)[None], 2, axis=0)
        robot = Capsule(points, .04, maps)
        human = Capsule(points + direction * rng.uniform(.2, .4), .04)
        matrix, bound, _ = separation_constraints([robot], [human], .5, .04, .25, .01)
        nominal = direction * rng.uniform(-1, 1)
        command, feasible = scale_command(nominal, matrix, bound)
        if not feasible:
            continue
        feasible_count += 1
        assert np.linalg.norm(command) <= np.linalg.norm(nominal) + 1e-10
        assert np.linalg.norm(np.cross(command, nominal)) < 1e-10
        for fraction in [0., .25, .5, .75, 1.]:
            moved = Capsule(points + command * .15 * .5 * fraction
                            + direction * .01 * fraction, .04)
            person = Capsule(human.points - direction * .25 * .5 * fraction, .04)
            assert capsule_distance(moved, person) >= .04 - 1e-9
    assert feasible_count > 500
