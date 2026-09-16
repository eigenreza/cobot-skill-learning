"""Policy export, metadata removal and numerical parity checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .training import load_policy


class ExportPolicy(nn.Module):
    def __init__(self, policy, steps=8, solver="euler"):
        super().__init__()
        self.policy = policy
        self.steps = steps
        self.solver = solver

    def forward(self, observation, noise):
        return self.policy.sample(observation,noise,self.steps,self.solver)


def clean_model(path):
    model=onnx.load(path)
    model.producer_name=""
    model.producer_version=""
    model.doc_string=""
    model.graph.doc_string=""
    del model.metadata_props[:]
    for node in model.graph.node:
        node.doc_string=""
    for value in list(model.graph.input)+list(model.graph.output)+list(model.graph.value_info):
        value.doc_string=""
    onnx.checker.check_model(model)
    onnx.save(model,path)


def export_model(policy,path,steps=8,solver="euler"):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    wrapper=ExportPolicy(policy.cpu().eval(),steps,solver)
    observation=torch.zeros(1,policy.config.observation_dim)
    noise=torch.zeros(1,policy.config.horizon,3)
    torch.onnx.export(wrapper,(observation,noise),str(path),input_names=["observation","noise"],
                      output_names=["actions"],opset_version=17,dynamo=False)
    clean_model(path)
    return path


def session(path):
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    return ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])


def run_onnx(path,observation,noise):
    engine=session(path)
    values={"observation":np.asarray(observation,dtype=np.float32),
            "noise":np.asarray(noise,dtype=np.float32)}
    return engine.run(None,{x.name:values[x.name] for x in engine.get_inputs()})[0]


def export_checkpoint(checkpoint,output,steps=8,solver="euler"):
    policy,source=load_policy(checkpoint)
    output=export_model(policy,output,steps,solver)
    rng=np.random.default_rng(7301)
    engine=session(output)
    errors=[]
    for _ in range(32):
        obs=(rng.normal(size=(1,policy.config.observation_dim))
             *policy.observation_scale.numpy()+policy.observation_mean.numpy()).astype(np.float32)
        noise=rng.normal(size=(1,policy.config.horizon,3)).astype(np.float32)
        with torch.no_grad():
            expected=policy.sample(torch.from_numpy(obs),torch.from_numpy(noise),steps,solver).numpy()
        values={"observation":obs,"noise":noise}
        actual=engine.run(None,{x.name:values[x.name] for x in engine.get_inputs()})[0]
        errors.append(float(np.abs(expected-actual).max()))
    if max(errors)>2e-5:
        raise ValueError("ONNX parity tolerance exceeded.")
    report={"training":source["run_config"],"steps":steps,"solver":solver,"opset":17,
            "max_absolute_error":max(errors),"checked_inputs":len(errors),
            "bytes":output.stat().st_size,"sha256":hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def export_realtime(checkpoint, output, steps=8):
    from .realtime import RealtimePolicy
    policy, source = load_policy(checkpoint)
    wrapper = RealtimePolicy(policy.cpu().eval(), steps)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = (torch.zeros(1, 56), torch.zeros(1, policy.config.horizon, 3),
              torch.zeros(1, policy.config.horizon, 3), torch.zeros(1, policy.config.horizon, 1),
              torch.zeros(1, policy.config.horizon, 1, dtype=torch.bool))
    names = ["observation", "noise", "previous", "weights", "frozen"]
    torch.onnx.export(wrapper, inputs, str(output), input_names=names, output_names=["actions"],
                      opset_version=17, dynamo=False)
    clean_model(output)
    engine = session(output)
    rng = np.random.default_rng(7301)
    errors = []
    for _ in range(32):
        data = [rng.normal(size=tuple(x.shape)).astype(np.float32) for x in inputs]
        data[0] = data[0] * policy.observation_scale.numpy() + policy.observation_mean.numpy()
        data[2] = data[2].clip(-1, 1)
        data[3] = rng.uniform(size=data[3].shape).astype(np.float32)
        data[4] = rng.uniform(size=data[4].shape) > 0.5
        with torch.no_grad():
            expected = wrapper(*(torch.from_numpy(x) for x in data)).numpy()
        actual = engine.run(None, dict(zip(names, data)))[0]
        errors.append(float(np.abs(actual-expected).max()))
    if max(errors) > 3e-5:
        raise ValueError("Real-time ONNX parity tolerance exceeded.")
    report = {"training": source["run_config"], "steps": steps, "guidance_limit": 5.0,
              "opset": 17, "max_absolute_error": max(errors), "checked_inputs": len(errors),
              "bytes": output.stat().st_size, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
