import numpy as np
import torch
from cobot.practice import ResidualActorCritic,PracticedPolicy,advantages,clipped_loss,optimize_residual
from cobot.policies import Policy,PolicyConfig
from cobot.training import seed_everything


def test_finite_episode_advantages_match_hand_calculation():
    advantage,returns=advantages([1.,2.],[.2,.3],gamma=.9,lam=.8)
    np.testing.assert_allclose(advantage,[1+.9*.3-.2+.9*.8*(2-.3),2-.3],rtol=1e-6)
    np.testing.assert_allclose(returns,advantage+[.2,.3])


def test_clipping_has_correct_gradient_for_both_signs():
    ratios=torch.tensor([1.5,.5,.5,1.5],requires_grad=True)
    loss=clipped_loss(ratios.log(),torch.zeros(4),torch.tensor([1.,-1.,1.,-1.]))
    loss.backward()
    torch.testing.assert_close(ratios.grad,torch.tensor([0.,0.,-.25,.25]))


def test_initial_residual_preserves_base_and_stays_bounded():
    seed_everything(401)
    base=Policy(PolicyConfig(family='flow')).eval(); residual=ResidualActorCritic()
    policy=PracticedPolicy(base,residual)
    obs=torch.randn(4,56);noise=torch.randn(4,8,3)
    torch.testing.assert_close(base.sample(obs,noise),policy.sample(obs,noise))
    residual.actor[-1].bias.data.fill_(100)
    result=policy.sample(obs,noise)
    assert result.abs().max()<=1
    assert (result-base.sample(obs,noise)).abs().max()<=.250001


def test_optimizer_improves_reward_on_quadratic_bandit():
    seed_everything(401);model=ResidualActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    features=torch.zeros(512,80)
    initial=float((model.actor(features)-.3).square().mean())
    for _ in range(12):
        with torch.no_grad():
            distribution=model.distribution(features);action=distribution.sample();reward=-(action-.3).square().sum(-1)
            batch={'features':features.numpy(),'raw_actions':action.numpy(),'log_probability':distribution.log_prob(action).sum(-1).numpy(),
                   'advantage':reward.numpy(),'returns':reward.numpy()}
        optimize_residual(model,optimizer,[batch],epochs=3)
    assert float((model.actor(features)-.3).square().mean())<initial*.4
