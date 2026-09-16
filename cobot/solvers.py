"""Fixed-step ODE integration and Gaussian-path sampling."""

import math
import torch


def integrate(field, initial, steps=8, solver="euler", start=0.0, end=1.0):
    if steps < 1 or solver not in {"euler", "heun", "multistep"}:
        raise ValueError("Invalid solver or step count.")
    x = initial
    dt = (end - start) / steps
    previous = None
    for i in range(steps):
        t = start + i * dt
        velocity = field(x, t)
        if solver == "heun":
            x = x + dt * (velocity + field(x + dt * velocity, t + dt)) / 2
        elif solver == "multistep" and previous is not None:
            x = x + dt * (1.5 * velocity - 0.5 * previous)
        else:
            x = x + dt * velocity
        previous = velocity
    return x


def coefficients(family, t):
    if family == "flow":
        return t, 1 - t
    return math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)


def sample_path(field, noise, family, steps=8, solver="euler", fixed=None, mask=None):
    if family not in {"flow", "diffusion"} or steps < 1:
        raise ValueError("Invalid sampling settings.")
    if solver not in {"euler", "heun", "multistep"}:
        raise ValueError("Unknown solver.")
    start, end = (0.0, 1.0) if family == "flow" else (1.0, 0.0)
    dt = (end - start) / steps
    x = noise
    previous_data, previous_h = None, None

    def enforce(state, t):
        if fixed is None or mask is None:
            return state
        alpha, sigma = coefficients(family, t)
        return torch.where(mask, alpha * fixed + sigma * noise, state)

    for i in range(steps):
        t, next_t = start + i * dt, start + (i + 1) * dt
        x = enforce(x, t)
        prediction = field(x, t)
        if solver == "multistep":
            alpha, sigma = coefficients(family, t)
            next_alpha, next_sigma = coefficients(family, next_t)
            data = x + sigma * prediction if family == "flow" else alpha * x - sigma * prediction
            # The final endpoint uses the first-order limit as noise vanishes.
            if i == steps - 1:
                x = data
            else:
                lam = math.log(max(alpha, 1e-12) / max(sigma, 1e-12))
                next_lam = math.log(next_alpha / next_sigma)
                h = next_lam - lam
                estimate = data
                if previous_data is not None and previous_h is not None:
                    estimate = data + 0.5 * h / previous_h * (data - previous_data)
                weight = -next_alpha * math.expm1(-h)
                x = next_sigma / sigma * x + weight * estimate
                previous_h = h
            previous_data = data
        else:
            factor = 1.0 if family == "flow" else math.pi / 2
            velocity = factor * prediction
            proposal = enforce(x + dt * velocity, next_t)
            if solver == "heun":
                second = factor * field(proposal, next_t)
                x = x + dt * (velocity + second) / 2
            else:
                x = proposal
        x = enforce(x, next_t)
    return x
