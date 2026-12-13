"""Integer inference with packed weights, lookup activations and wide accumulators."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .policies import PolicyConfig

SHIFT = 30


def quantize(value, scale, low=-127, high=127):
    value = np.asarray(value, dtype=np.float64) / scale
    rounded = np.sign(value) * np.floor(np.abs(value) + .5)
    return np.clip(rounded, low, high).astype(np.int64)


def round_divide(value, denominator):
    value = np.asarray(value, dtype=np.int64)
    return np.sign(value) * ((np.abs(value) + denominator // 2) // denominator)


def multiplier(ratio):
    return np.rint(np.asarray(ratio) * 2 ** SHIFT).astype(np.int64)


def rescale(value, coefficient):
    value = np.asarray(value, dtype=np.int64)
    bound = int(np.max(np.abs(value))) * int(np.max(np.abs(coefficient)))
    if bound > 2 ** 62:
        raise OverflowError("Integer rescaling exceeds its checked accumulator range.")
    return round_divide(value * coefficient, 2 ** SHIFT)


def pack_weights(values, bits):
    flat = np.asarray(values, dtype=np.int64).ravel() & (2 ** bits - 1)
    binary = (flat[:, None] >> np.arange(bits)) & 1
    return np.packbits(binary.astype(np.uint8).ravel(), bitorder="little")


def unpack_weights(packed, shape, bits):
    count = math.prod(shape)
    binary = np.unpackbits(packed, bitorder="little")[:count * bits].reshape(count, bits)
    values = binary.astype(np.int64) @ (1 << np.arange(bits))
    values = np.where(values >= 2 ** (bits - 1), values - 2 ** bits, values)
    return values.reshape(shape)


class IntegerPolicy:
    def __init__(self, policy, graph, bits):
        if bits not in {4, 6, 8}:
            raise ValueError("Weight precision must be 4, 6 or 8 bits.")
        self.config = policy.config
        self.bits, self.scales = bits, graph.scales()
        self.observation_mean = policy.observation_mean.detach().cpu().numpy()
        self.observation_scale = policy.observation_scale.detach().cpu().numpy()
        self.nodes = copy.deepcopy(graph.nodes)
        self.parameters = {}
        self.last_macs = 0
        limit = 2 ** (bits - 1) - 1
        def weight(name, per_channel=False):
            if name not in self.parameters:
                values = policy.get_parameter(name).detach().cpu().numpy()
                maximum = np.abs(values).max(-1, keepdims=True) if per_channel else np.abs(values).max()
                scale = np.maximum(maximum, 1e-8) / limit
                self.parameters[name] = {"values": quantize(values, scale, -limit, limit), "scale": scale}
            return self.parameters[name]
        for node in self.nodes:
            name, operation = node["name"], node["operation"]
            output_scale = self.scales[name]
            input_scales = [self.scales[key] for key in node["inputs"]]
            if operation == "constant":
                if node.get("parameter"):
                    parameter = weight(node["parameter"])
                    node["coefficient"] = multiplier(parameter["scale"] / output_scale)
                else:
                    node["quantized"] = quantize(node.pop("value"), output_scale)
            elif operation == "linear":
                layer = policy.get_submodule(node["layer"])
                parameter = weight(node["layer"] + ".weight", True)
                node["coefficient"] = multiplier(input_scales[0] * parameter["scale"].reshape(-1) / output_scale)
                node["bias"] = quantize(layer.bias.detach().cpu().numpy(), output_scale, -2**31, 2**31-1) if layer.bias is not None else 0
            elif operation == "norm":
                layer = policy.get_submodule(node["layer"])
                parameter = weight(node["layer"] + ".weight")
                node["coefficient"] = multiplier(parameter["scale"] / (2 ** 14 * output_scale))
                node["bias"] = quantize(layer.bias.detach().cpu().numpy(), output_scale, -2**31, 2**31-1)
                width = layer.normalized_shape[0]
                node["epsilon"] = max(1, round(layer.eps * width**4 / input_scales[0]**2))
            elif operation in {"silu", "gelu"}:
                values = torch.arange(-127, 128, dtype=torch.float64) * input_scales[0]
                transformed = F.silu(values) if operation == "silu" else F.gelu(values)
                node["lookup"] = quantize(transformed.numpy(), output_scale)
            elif operation == "softmax":
                node["lookup"] = np.rint(np.exp(np.arange(-254, 1) * input_scales[0]) * 2 ** 24).astype(np.int64)
            elif operation == "add":
                node["coefficients"] = [multiplier(input_scales[0] / output_scale),
                    multiplier(input_scales[1] * node.get("factor", 1.) / output_scale)]
            elif operation == "concat":
                node["coefficients"] = [multiplier(scale / output_scale) for scale in input_scales]
            elif operation == "matmul":
                node["coefficient"] = multiplier(math.prod(input_scales) * node.get("factor", 1.) / output_scale)
            elif operation == "clip":
                node["coefficient"] = multiplier(input_scales[0] / output_scale)

    def run(self, observation, noise=None, trace=False):
        batch = len(observation)
        normalized = (np.asarray(observation) - self.observation_mean) / self.observation_scale
        values = {}
        macs = 0
        for node in self.nodes:
            name, operation = node["name"], node["operation"]
            xs = [values[key] for key in node["inputs"]]
            if operation == "input":
                value = quantize(normalized if name == "observation" else noise, self.scales[name])
            elif operation == "constant":
                if node.get("parameter"):
                    value = rescale(self.parameters[node["parameter"]]["values"], node["coefficient"])
                else:
                    value = node["quantized"]
                if node.get("batch"):
                    value = np.broadcast_to(value, (batch, *value.shape[1:]))
            elif operation == "linear":
                weight = self.parameters[node["layer"] + ".weight"]["values"]
                accumulator = xs[0] @ weight.T
                macs += accumulator.size * weight.shape[-1]
                value = rescale(accumulator, node["coefficient"]) + node["bias"]
            elif operation == "norm":
                width = xs[0].shape[-1]
                centered = xs[0] * width - xs[0].sum(-1, keepdims=True)
                variance = (centered * centered).sum(-1, keepdims=True) * width + node["epsilon"]
                root = np.fromiter((math.isqrt(int(v)) for v in variance.ravel()), dtype=np.int64).reshape(variance.shape)
                unit = round_divide(centered * width * 2 ** 14, root)
                gamma = self.parameters[node["layer"] + ".weight"]["values"]
                value = rescale(unit * gamma, node["coefficient"]) + node["bias"]
            elif operation in {"silu", "gelu"}:
                value = node["lookup"][xs[0] + 127]
            elif operation == "softmax":
                shifted = xs[0] - xs[0].max(-1, keepdims=True)
                exponential = node["lookup"][shifted + 254]
                value = round_divide(exponential * 255, exponential.sum(-1, keepdims=True))
            elif operation == "add":
                value = rescale(xs[0], node["coefficients"][0]) + rescale(xs[1], node["coefficients"][1])
            elif operation == "concat":
                value = np.concatenate([rescale(x, scale) for x, scale in zip(xs, node["coefficients"], strict=True)], axis=node["axis"])
            elif operation == "matmul":
                accumulator = xs[0] @ xs[1]
                macs += accumulator.size * xs[0].shape[-1]
                value = rescale(accumulator, node["coefficient"])
            elif operation == "reshape":
                shape = [batch if v == "batch" else v for v in node["shape"]]
                value = xs[0].reshape(shape)
            elif operation == "transpose":
                value = np.swapaxes(xs[0], *node["axes"])
            elif operation == "clip":
                value = rescale(xs[0], node["coefficient"])
            else:
                raise ValueError("Unknown integer operation.")
            if operation not in {"reshape", "transpose"}:
                value = np.clip(value, 0 if operation == "softmax" else -127,
                                255 if operation == "softmax" else 127)
            if value.dtype != np.int64:
                raise TypeError("Network arithmetic left the integer representation.")
            values[name] = value
        self.last_macs = macs // batch
        result = (values["output"] * self.scales["output"]).astype(np.float32)
        return (result, values) if trace else result

    def sample(self, observation, noise=None, steps=2, solver="euler", **kwargs):
        if self.config.family == "flow" and (steps != 2 or solver != "euler"):
            raise ValueError("This integer Flow graph has two Euler steps.")
        return torch.from_numpy(self.run(observation.detach().cpu().numpy(),
            None if noise is None else noise.detach().cpu().numpy()))

    def memory(self):
        counts = [parameter["values"].size for parameter in self.parameters.values()]
        return {"weight_parameters": sum(counts), "packed_weight_bytes": sum(math.ceil(n * self.bits / 8) for n in counts),
                "float_weight_bytes": sum(counts) * 4, "bits": self.bits, "activation_bits": 8,
                "accumulator_bits": 64, "macs_per_chunk": self.last_macs,
                "bias_bytes": sum(np.asarray(n["bias"], dtype=np.int64).nbytes for n in self.nodes if "bias" in n),
                "lookup_bytes": sum(n["lookup"].nbytes for n in self.nodes if "lookup" in n),
                "coefficient_bytes": sum(np.asarray(n["coefficient"], dtype=np.int64).nbytes for n in self.nodes if "coefficient" in n)
                    + sum(sum(np.asarray(c, dtype=np.int64).nbytes for c in n["coefficients"]) for n in self.nodes if "coefficients" in n),
                "constant_bytes": sum(n["quantized"].nbytes for n in self.nodes if "quantized" in n),
                "input_normalization_bytes": self.observation_mean.nbytes + self.observation_scale.nbytes,
                "storage_definition": "Packed weights and typed buffer payloads; excludes archive and text metadata overhead and temporary emulator arrays.",
                "mac_definition": "Dense and attention matrix products; scalar rescaling, normalization and lookups excluded."}

    def save(self, path):
        arrays = {}
        def encode(value):
            if isinstance(value, np.ndarray):
                key = f"array_{len(arrays)}"
                arrays[key] = value
                return {"array": key}
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(item) for item in value]
            return value
        weights = {}
        for name, parameter in self.parameters.items():
            packed = pack_weights(parameter["values"], self.bits)
            weights[name] = {"shape": list(parameter["values"].shape), "packed": encode(packed)}
        metadata = encode({"policy_config": self.config.to_dict(), "bits": self.bits, "scales": self.scales,
                           "observation_mean": self.observation_mean, "observation_scale": self.observation_scale,
                           "nodes": self.nodes, "weights": weights, "memory": self.memory()})
        arrays["metadata"] = np.frombuffer(json.dumps(metadata, separators=(",", ":")).encode(), dtype=np.uint8)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez(stream, **arrays)
        return self.memory()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            def decode(value):
                if isinstance(value, dict):
                    if set(value) == {"array"}:
                        return archive[value["array"]].copy()
                    return {key: decode(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [decode(item) for item in value]
                return value
            metadata = decode(json.loads(archive["metadata"].tobytes()))
        result = cls.__new__(cls)
        result.config = PolicyConfig(**metadata["policy_config"])
        for key in ["bits", "scales", "observation_mean", "observation_scale", "nodes"]:
            setattr(result, key, metadata[key])
        result.last_macs = metadata["memory"]["macs_per_chunk"]
        result.parameters = {name: {"values": unpack_weights(data["packed"], data["shape"], result.bits)}
                             for name, data in metadata["weights"].items()}
        return result
