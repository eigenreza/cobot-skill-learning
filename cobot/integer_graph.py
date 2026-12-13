"""Explicit inference graphs for calibration and quantization-aware refinement."""

import math

import torch
from torch.nn import functional as F


def fake_quantize(value, scale, low=-127, high=127):
    normalized = value / scale
    rounded = (normalized.sign() * (normalized.abs() + .5).floor()).clamp(low, high) * scale
    return value + (rounded - value).detach()


class FloatGraph:
    def __init__(self, policy, ranges=None, bits=8):
        self.policy, self.ranges, self.bits = policy, ranges, bits
        self.nodes, self.values, self.maximums = [], {}, {}
        self.batch = 1

    def weight(self, value, per_channel=False):
        if self.ranges is None:
            return value
        limit = 2 ** (self.bits - 1) - 1
        maximum = value.detach().abs().amax(-1, keepdim=True) if per_channel else value.detach().abs().max()
        return fake_quantize(value, maximum.clamp_min(1e-8) / limit, -limit, limit)

    def add(self, name, operation, inputs=(), **attributes):
        xs = [self.values[i] for i in inputs]
        if operation == "input":
            value = attributes.pop("value")
        elif operation == "constant":
            parameter = attributes.get("parameter")
            if parameter:
                value = self.weight(self.policy.get_parameter(parameter))
            else:
                value = xs[0].new_tensor(attributes["value"])
            if attributes.get("batch"):
                value = value.expand(self.batch, *value.shape[1:])
        elif operation == "linear":
            layer = self.policy.get_submodule(attributes["layer"])
            value = F.linear(xs[0], self.weight(layer.weight, True), layer.bias)
        elif operation == "norm":
            layer = self.policy.get_submodule(attributes["layer"])
            value = F.layer_norm(xs[0], layer.normalized_shape, self.weight(layer.weight), layer.bias, layer.eps)
        elif operation == "silu":
            value = F.silu(xs[0])
        elif operation == "gelu":
            value = F.gelu(xs[0])
        elif operation == "add":
            value = xs[0] + xs[1] * attributes.get("factor", 1.)
        elif operation == "concat":
            value = torch.cat(xs, dim=attributes["axis"])
        elif operation == "matmul":
            value = (xs[0] @ xs[1]) * attributes.get("factor", 1.)
        elif operation == "softmax":
            value = xs[0].softmax(-1)
        elif operation == "reshape":
            shape = [self.batch if v == "batch" else v for v in attributes["shape"]]
            value = xs[0].reshape(shape)
        elif operation == "transpose":
            value = xs[0].transpose(*attributes["axes"])
        elif operation == "clip":
            value = xs[0].clamp(-1, 1)
        else:
            raise ValueError("Unknown inference operation.")
        self.maximums[name] = max(self.maximums.get(name, 0.), float(value.detach().abs().max()))
        if self.ranges is not None and operation not in {"reshape", "transpose"}:
            scale = self.ranges[name]
            value = fake_quantize(value, scale, 0 if operation == "softmax" else -127,
                                  255 if operation == "softmax" else 127)
        self.values[name] = value
        self.nodes.append({"name": name, "operation": operation, "inputs": list(inputs), **attributes})
        return name

    def attention(self, prefix, module, tokens, memory, n, m):
        heads, width = 4, 64
        def project(label, source, length):
            key = self.add(prefix + label, "linear", [source], layer=module + "." + label)
            key = self.add(prefix + label + "shape", "reshape", [key], shape=["batch", length, heads, width // heads])
            return self.add(prefix + label + "heads", "transpose", [key], axes=[1, 2])
        q, k, v = project("q", tokens, n), project("k", memory, m), project("v", memory, m)
        kt = self.add(prefix + "kt", "transpose", [k], axes=[-1, -2])
        score = self.add(prefix + "score", "matmul", [q, kt], factor=1 / math.sqrt(width // heads))
        weights = self.add(prefix + "probability", "softmax", [score])
        values = self.add(prefix + "values", "matmul", [weights, v])
        values = self.add(prefix + "merged", "transpose", [values], axes=[1, 2])
        values = self.add(prefix + "flat", "reshape", [values], shape=["batch", n, width])
        return self.add(prefix + "out", "linear", [values], layer=module + ".out")

    def block(self, prefix, module, tokens, n, memory=None, m=2):
        norm = self.add(prefix + "norm1", "norm", [tokens], layer=module + ".norm1")
        attention = self.attention(prefix + "self.", module + ".self_attention", norm, norm, n, n)
        tokens = self.add(prefix + "residual1", "add", [tokens, attention])
        if memory is not None:
            norm = self.add(prefix + "norm2", "norm", [tokens], layer=module + ".norm2")
            attention = self.attention(prefix + "cross.", module + ".cross_attention", norm, memory, n, m)
            tokens = self.add(prefix + "residual2", "add", [tokens, attention])
        norm = self.add(prefix + "norm3", "norm", [tokens], layer=module + ".norm3")
        ff = self.add(prefix + "ff0", "linear", [norm], layer=module + ".ff.0")
        ff = self.add(prefix + "gelu", "gelu", [ff])
        ff = self.add(prefix + "ff2", "linear", [ff], layer=module + ".ff.2")
        return self.add(prefix + "residual3", "add", [tokens, ff])

    def sample(self, observation, noise=None, steps=2):
        self.nodes, self.values = [], {}
        self.batch = len(observation)
        obs = self.add("observation", "input", value=self.policy.normalize(observation))
        config = self.policy.config
        if config.family == "act":
            observed = self.add("obs", "linear", [obs], layer="model.obs")
            observed = self.add("observed", "reshape", [observed], shape=["batch", 1, 64])
            latent = self.add("latent_zero", "constant", [obs], value=[[0.] * config.latent_dim], batch=True)
            latent = self.add("latent", "linear", [latent], layer="model.latent")
            latent = self.add("latent_token", "reshape", [latent], shape=["batch", 1, 64])
            memory = self.add("memory", "concat", [observed, latent], axis=1)
            memory = self.block("memory.", "model.memory_encoder", memory, 2)
            tokens = self.add("queries", "constant", [obs], parameter="model.queries", batch=True)
            for index in range(2):
                tokens = self.block(f"decoder{index}.", f"model.decoder.{index}", tokens, config.horizon, memory)
            action = self.add("head", "linear", [tokens], layer="model.head")
        elif config.family == "flow":
            if noise is None:
                raise ValueError("Flow inference requires explicit initial noise.")
            feature = obs
            for index in [0, 2]:
                feature = self.add(f"encoder{index}", "linear", [feature], layer=f"encoder.{index}")
                feature = self.add(f"encoder{index}activation", "silu", [feature])
            action = self.add("noise", "input", value=noise)
            for step in range(steps):
                prefix = f"step{step}."
                angles = self.policy.frequencies * (step / steps)
                embedding = torch.cat([angles.sin(), angles.cos()]).detach().cpu().tolist()
                time = self.add(prefix + "time", "constant", [obs], value=[embedding], batch=True)
                flat = self.add(prefix + "state", "reshape", [action], shape=["batch", config.horizon * 3])
                value = self.add(prefix + "input", "concat", [feature, flat, time], axis=-1)
                for index in [0, 2, 4]:
                    value = self.add(prefix + f"model{index}", "linear", [value], layer=f"model.{index}")
                    if index != 4:
                        value = self.add(prefix + f"model{index}activation", "silu", [value])
                value = self.add(prefix + "field", "reshape", [value], shape=["batch", config.horizon, 3])
                action = self.add(prefix + "integrated", "add", [action, value], factor=1 / steps)
        else:
            raise ValueError("Integer study supports Flow and ACT.")
        output = self.add("output", "clip", [action])
        return self.values[output]

    def scales(self):
        scales = {}
        for node in self.nodes:
            name, operation = node["name"], node["operation"]
            if operation in {"reshape", "transpose"}:
                scales[name] = scales[node["inputs"][0]]
            elif operation == "softmax":
                scales[name] = 1 / 255
            elif operation == "clip":
                scales[name] = 1 / 127
            else:
                scales[name] = max(self.maximums[name], 1e-5) / 127
        return scales
