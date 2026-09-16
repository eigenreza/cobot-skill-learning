import numpy as np
from scipy.optimize import minimize
from cobot.safety import Capsule, closest_points, separation_constraints, project_command


def test_segment_distance_covers_parallel_crossing_and_degenerate_cases():
    a,b=closest_points([0,0,0],[1,0,0],[.5,-1,0],[.5,1,0])
    np.testing.assert_allclose(a,b,atol=1e-12)
    a,b=closest_points([0,0,0],[0,0,0],[1,0,0],[2,0,0])
    np.testing.assert_allclose([a,b],[[0,0,0],[1,0,0]])
    a,b=closest_points([0,0,0],[1,0,0],[0,1,0],[1,1,0])
    assert abs(np.linalg.norm(a-b)-1)<1e-12


def test_projection_matches_independent_constrained_optimizer():
    rng=np.random.default_rng(51)
    for _ in range(40):
        matrix=rng.normal(size=(12,3));safe=rng.uniform(-.7,.7,3)
        bound=matrix @ safe-rng.uniform(.02,.5,12)
        nominal=rng.uniform(-1,1,3)
        actual,feasible=project_command(nominal,matrix,bound)
        expected=minimize(lambda x:.5*np.sum((x-nominal)**2),safe,jac=lambda x:x-nominal,
                          constraints={'type':'ineq','fun':lambda x:matrix @ x-bound,'jac':lambda x:matrix},
                          bounds=[(-1,1)]*3,method='SLSQP',options={'ftol':1e-12,'maxiter':500})
        assert expected.success and feasible
        np.testing.assert_allclose(actual,expected.x,atol=2e-5)


def test_infeasible_motion_is_reported_without_a_safety_certificate():
    command,feasible=project_command(np.zeros(3),np.array([[1.,0,0],[-1.,0,0]]),np.array([2.,2.]))
    assert not feasible
    np.testing.assert_array_equal(command,np.zeros(3))


def test_predicted_capsules_preserve_separation_throughout_hold_interval():
    rng=np.random.default_rng(7321)
    violations_without_filter=0
    for _ in range(3000):
        rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
        direction=rotation[:,1]
        radius=.04;minimum=.04;dt=.5;human_speed=.25
        distance=2*radius+minimum+rng.uniform(.07,.18)
        robot_points=np.array([[-.1,0,0],[.1,0,0]]) @ rotation.T
        human_points=robot_points+direction*distance
        maps=np.repeat((np.eye(3)*.15)[None],2,axis=0)
        robot=Capsule(robot_points,radius,maps)
        human=Capsule(human_points,radius)
        matrix,bound,_=separation_constraints([robot],[human],dt,minimum,human_speed,.01)
        nominal=direction*rng.uniform(.4,1.)
        command,feasible=project_command(nominal,matrix,bound)
        assert feasible
        human_velocity=-direction*human_speed
        for fraction in [0.,.25,.5,.75,1.]:
            t=dt*fraction
            moved_robot=robot_points+np.einsum('ijk,k->ij',maps,command)*t+direction*.01*fraction
            moved_human=human_points+human_velocity*t
            a,b=closest_points(*moved_robot,*moved_human)
            assert np.linalg.norm(a-b)-2*radius>=minimum-1e-8
        a,b=closest_points(*(robot_points+nominal*.15*dt),*(human_points+human_velocity*dt))
        violations_without_filter+=np.linalg.norm(a-b)-2*radius<minimum
    assert violations_without_filter>500


def test_capsule_envelopes_contain_all_robot_collision_vertices():
    from cobot.env import ManipulationEnv
    from cobot.safety_geometry import CapsuleModel,geometry_points
    env=ManipulationEnv('push');model=CapsuleModel(env)
    assert len(model.robot)>=9 and len(model.human)==3
    for item in model.robot:
        for geom in [item['geometry']]:
            for point in geometry_points(env.model,int(geom)):
                a,b=closest_points(*item['points'],point,point)
                assert np.linalg.norm(a-b)<=item['radius']+1e-8
    env.close()


def test_scripted_human_stays_within_velocity_assumption():
    from cobot.safety_geometry import HumanMotion
    for seed in range(100):
        motion=HumanMotion(seed)
        path=np.asarray([motion.position(t) for t in np.arange(0,15,.01)])
        assert np.max(np.linalg.norm(np.diff(path,axis=0),axis=1)/.01)<=.25
