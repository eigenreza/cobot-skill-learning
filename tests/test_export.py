import numpy as np
import pytest
import torch

from cobot.export import export_model, run_onnx
from cobot.policies import Policy, PolicyConfig


@pytest.mark.parametrize("family", ["bc", "act", "flow", "diffusion"])
def test_onnx_outputs_match_torch(tmp_path, family):
    torch.set_num_threads(1)
    torch.manual_seed(23)
    model = Policy(PolicyConfig(family=family,width=64)).eval()
    file = tmp_path / "policy.onnx"
    export_model(model,file,steps=4)
    observation=torch.randn(1,56)
    noise=torch.randn(1,8,3)
    with torch.no_grad():
        expected=model.sample(observation,noise,steps=4).numpy()
    actual=run_onnx(file,observation.numpy(),noise.numpy())
    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-5)


def test_noise_actor_and_composite_export_match_the_frozen_generator(tmp_path):
    from cobot.noise_practice import NoiseActor, NoiseSteeredPolicy
    from cobot.noise_export import NoiseActorExport
    from cobot.export import clean_model, session
    torch.set_num_threads(1)
    torch.manual_seed(41)
    base=Policy(PolicyConfig(family="flow",width=32)).eval()
    actor=NoiseActor(56,24,width=32,layers=2).eval()
    policy=NoiseSteeredPolicy(base,actor,1.5).eval()
    observation=torch.randn(1,56)
    wrapper=NoiseActorExport(policy)
    actor_path=tmp_path/"actor.onnx"
    torch.onnx.export(wrapper,(observation,),str(actor_path),input_names=["observation"],output_names=["noise"],opset_version=17,dynamo=False)
    clean_model(actor_path)
    latent=session(actor_path).run(None,{"observation":observation.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(latent,wrapper(observation).numpy(),atol=2e-5,rtol=2e-5)
        assert np.abs(latent).max()<=1.5
        expected=base.sample(observation,torch.from_numpy(latent)).numpy()
        first=policy.sample(observation,torch.randn(1,8,3)).numpy()
        second=policy.sample(observation,torch.randn(1,8,3)).numpy()
    np.testing.assert_array_equal(first,second)
    np.testing.assert_allclose(first,expected,atol=2e-5,rtol=2e-5)
    file=tmp_path/"policy.onnx"
    export_model(policy,file)
    actual=run_onnx(file,observation.numpy(),np.zeros((1,8,3),dtype=np.float32))
    np.testing.assert_allclose(actual,first,atol=2e-5,rtol=2e-5)
