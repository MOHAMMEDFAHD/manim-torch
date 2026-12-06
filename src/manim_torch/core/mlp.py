"""Forward and backward through a small network, for one example, computed by PyTorch.

The network is an ``nn.Sequential`` of ``nn.Linear`` layers, each optionally
followed by an activation (``nn.Tanh``, ``nn.ReLU`` or ``nn.Sigmoid``). The
loss is cross-entropy against one class. For each linear layer ``k``:

- ``z = W a_prev + b`` is its output and ``a = act(z)`` the activation after it.
- ``δ = ∂L/∂z`` is the error signal that backpropagation sends to it.
- ``∂L/∂W = δ a_prevᵀ`` and ``∂L/∂b = δ``.

All values and gradients come from PyTorch (``torch.autograd.grad``). The
formulas above are only used in the tests, to check autograd's answers.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

__all__ = ["LayerTrace", "MLPTrace", "mlp_trace", "sgd_step"]

ACTIVATIONS: dict[type[nn.Module], str] = {nn.Tanh: "tanh", nn.ReLU: "relu", nn.Sigmoid: "sigmoid"}


@dataclass(frozen=True)
class LayerTrace:
    """One linear layer, with what flowed through it in both directions.

    All tensors are float64 and detached.

    Attributes:
        weight: ``W``, shape ``(out, in)``.
        bias: ``b``, shape ``(out,)``.
        z: ``W a_prev + b``, shape ``(out,)``.
        activation: ``"tanh"``, ``"relu"``, ``"sigmoid"``, or ``None`` if
            nothing follows the layer.
        a: The activation applied to ``z``, or ``z`` itself if there is none.
        delta: ``∂L/∂z``, from autograd.
        weight_grad: ``∂L/∂W``, from autograd.
        bias_grad: ``∂L/∂b``, from autograd.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    z: torch.Tensor
    activation: str | None
    a: torch.Tensor
    delta: torch.Tensor
    weight_grad: torch.Tensor
    bias_grad: torch.Tensor


@dataclass(frozen=True)
class MLPTrace:
    """A forward and backward pass through a small network, for one example.

    Attributes:
        x: The input, float64, shape ``(n,)``.
        layers: One :class:`LayerTrace` per linear layer, input side first.
        target: The class the loss compares against.
        probs: ``softmax`` of the last layer's output.
        loss: ``cross_entropy`` of the last layer's output against ``target``.
    """

    x: torch.Tensor
    layers: tuple[LayerTrace, ...]
    target: int
    probs: torch.Tensor
    loss: float

    @property
    def sizes(self) -> tuple[int, ...]:
        """Neurons per layer, input first, such as ``(3, 5, 3)``."""
        return (self.x.numel(), *(layer.z.numel() for layer in self.layers))


def _layers(model: nn.Module) -> list[tuple[nn.Linear, str | None]]:
    # Split a Sequential into (linear, activation name) pairs, refusing anything else.
    if not isinstance(model, nn.Sequential):
        raise TypeError(f"expected an nn.Sequential, got {type(model).__name__}")
    modules = list(model)
    pairs: list[tuple[nn.Linear, str | None]] = []
    k = 0
    while k < len(modules):
        linear = modules[k]
        if not isinstance(linear, nn.Linear):
            raise ValueError(
                f"layer {k} is {type(linear).__name__}; expected nn.Linear, "
                "optionally followed by nn.Tanh, nn.ReLU or nn.Sigmoid"
            )
        name = None
        if k + 1 < len(modules) and not isinstance(modules[k + 1], nn.Linear):
            following = modules[k + 1]
            name = ACTIVATIONS.get(type(following))
            if name is None:
                raise ValueError(
                    f"layer {k + 1} is {type(following).__name__}; supported activations "
                    "are nn.Tanh, nn.ReLU and nn.Sigmoid"
                )
            k += 1
        pairs.append((linear, name))
        k += 1
    if not pairs:
        raise ValueError("the model has no layers")
    return pairs


def mlp_trace(model: nn.Module, x: torch.Tensor, target: int) -> MLPTrace:
    """Run one example forward and backward through ``model``.

    The model is copied to float64 first, so it is not changed, and its
    gradients are not touched.

    Args:
        model: An ``nn.Sequential`` of ``nn.Linear`` layers, each optionally
            followed by ``nn.Tanh``, ``nn.ReLU`` or ``nn.Sigmoid``.
        x: One input, shape ``(in_features,)``.
        target: The correct class, between 0 and the number of outputs.

    Raises:
        TypeError: If ``model`` is not an ``nn.Sequential``.
        ValueError: If it has other modules, or ``x`` or ``target`` don't fit it.

    Example:
        >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
        <torch._C.Generator object at ...>
        >>> model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3))
        >>> trace = mlp_trace(model, torch.tensor([1.0, 0.0, -1.0]), target=2)
        >>> trace.sizes
        (3, 5, 3)
        >>> torch.allclose(trace.layers[-1].delta, trace.probs - torch.eye(3)[2].double())
        True
    """
    pairs = _layers(copy.deepcopy(model).double())
    first = pairs[0][0]
    if not isinstance(x, torch.Tensor) or tuple(x.shape) != (first.in_features,):
        shape = tuple(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__
        raise ValueError(f"expected x of shape ({first.in_features},), got {shape}")
    outputs = pairs[-1][0].out_features
    if not 0 <= int(target) < outputs:
        raise ValueError(f"target must be a class from 0 to {outputs - 1}, got {target}")

    value = x.detach().to(torch.float64)
    zs, acts = [], []
    for linear, name in pairs:
        z = linear(value)
        a = getattr(torch, name)(z) if name is not None else z
        zs.append(z)
        acts.append(a)
        value = a
    logits = value
    loss = functional.cross_entropy(logits.unsqueeze(0), torch.tensor([int(target)]))
    params = [p for linear, _ in pairs for p in (linear.weight, linear.bias)]
    grads = torch.autograd.grad(loss, [*zs, *params])
    deltas, param_grads = grads[: len(zs)], grads[len(zs) :]

    layers = tuple(
        LayerTrace(
            weight=linear.weight.detach().clone(),
            bias=linear.bias.detach().clone(),
            z=zs[k].detach(),
            activation=name,
            a=acts[k].detach(),
            delta=deltas[k].detach(),
            weight_grad=param_grads[2 * k].detach(),
            bias_grad=param_grads[2 * k + 1].detach(),
        )
        for k, (linear, name) in enumerate(pairs)
    )
    return MLPTrace(
        x=x.detach().to(torch.float64),
        layers=layers,
        target=int(target),
        probs=torch.softmax(logits.detach(), dim=0),
        loss=loss.item(),
    )


def sgd_step(model: nn.Module, x: torch.Tensor, target: int, lr: float) -> nn.Module:
    """Return a copy of ``model`` after one plain SGD step on this example.

    Each weight and bias moves against its gradient: ``W - lr * ∂L/∂W``. The
    gradients come from :func:`mlp_trace`, so from autograd. ``model`` itself
    is not changed.

    Raises:
        ValueError: If ``lr`` is not positive, or as :func:`mlp_trace` does.
    """
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    trace = mlp_trace(model, x, target)
    stepped = copy.deepcopy(model).double()
    linears = [linear for linear, _ in _layers(stepped)]
    with torch.no_grad():
        for linear, layer in zip(linears, trace.layers, strict=True):
            linear.weight.sub_(lr * layer.weight_grad)
            linear.bias.sub_(lr * layer.bias_grad)
    return stepped
