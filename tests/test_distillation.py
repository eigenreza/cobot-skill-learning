import copy
import torch
from cobot.distillation import endpoint,teacher_trajectory,distillation_loss
from cobot.policies import Policy,PolicyConfig


def test_endpoint_boundary_is_exact_and_noise_boundary_matches_sampling():
    policy=Policy(PolicyConfig(family='student',width=32))
    obs=torch.randn(4,56);state=torch.randn(4,8,3)
    torch.testing.assert_close(endpoint(policy,obs,state,torch.ones(4)),state,rtol=0,atol=0)
    torch.testing.assert_close(endpoint(policy,obs,state,torch.zeros(4)).clamp(-1,1),policy.sample(obs,state))


def test_consistency_targets_do_not_backpropagate_and_fit_teacher_pairs():
    torch.manual_seed(71);torch.set_num_threads(1)
    teacher=Policy(PolicyConfig(family='flow',width=32))
    student=Policy(PolicyConfig(family='student',width=32));average=copy.deepcopy(student)
    obs=torch.randn(64,56);noise=torch.randn(64,8,3)
    path=teacher_trajectory(teacher,obs,noise)
    assert not path.requires_grad
    optimizer=torch.optim.Adam(student.parameters(),lr=.003);losses=[]
    for _ in range(200):
        optimizer.zero_grad();loss=distillation_loss(student,average,obs,path);loss.backward();optimizer.step();losses.append(float(loss.detach()))
        with torch.no_grad():
            for a,b in zip(average.parameters(),student.parameters(),strict=True):a.lerp_(b,.1)
    assert sum(losses[-20:])<sum(losses[:20])*.6
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in average.parameters())
