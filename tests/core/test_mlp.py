import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from manim_torch.core.mlp import mlp_trace, sgd_step

DERIVATIVE = {
    "tanh": lambda z, a: 1 - a**2,
    "sigmoid": lambda z, a: a * (1 - a),
    "relu": lambda z, a: (z > 0).double(),
    None: lambda z, a: torch.ones_like(z),
}


def d10_model():
    torch.manual_seed(0)
    x, y = torch.randn(4, 3), torch.tensor([0, 2, 1, 2])
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3))
    return model, x[0], int(y[0])


def test_forward_values_equal_a_plain_run():
    model, x, y = d10_model()
    trace = mlp_trace(model, x, y)
    m64 = model.double()
    z1 = m64[0](x.double())
    assert torch.equal(trace.layers[0].z, z1)
    assert torch.equal(trace.layers[0].a, torch.tanh(z1))
    assert torch.equal(trace.layers[1].z, m64[2](torch.tanh(z1)))
    assert trace.sizes == (3, 5, 3)
    assert trace.layers[1].activation is None


def test_the_textbook_formulas_match_autograd():
    model, x, y = d10_model()
    t = mlp_trace(model, x, y)
    l1, l2 = t.layers
    d2 = t.probs - torch.eye(3, dtype=torch.float64)[y]
    assert torch.allclose(l2.delta, d2)
    assert torch.allclose(l2.weight_grad, torch.outer(l2.delta, l1.a))
    assert torch.allclose(l2.bias_grad, l2.delta)
    d1 = (l2.weight.T @ l2.delta) * (1 - l1.a**2)
    assert torch.allclose(l1.delta, d1)
    assert torch.allclose(l1.weight_grad, torch.outer(l1.delta, t.x))
    assert t.loss == pytest.approx(-torch.log(t.probs[y]).item())


def test_the_model_is_left_alone():
    model, x, y = d10_model()
    before = [p.clone() for p in model.parameters()]
    mlp_trace(model, x, y)
    sgd_step(model, x, y, lr=0.5)
    for p, q in zip(model.parameters(), before, strict=True):
        assert torch.equal(p, q)
        assert p.grad is None
        assert p.dtype == torch.float32


def test_one_sgd_step_lowers_the_loss():
    model, x, y = d10_model()
    before = mlp_trace(model, x, y)
    stepped = sgd_step(model, x, y, lr=0.5)
    after = mlp_trace(stepped, x, y)
    assert after.loss < before.loss
    assert torch.allclose(
        after.layers[0].weight, before.layers[0].weight - 0.5 * before.layers[0].weight_grad
    )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (nn.Linear(3, 2), "nn.Sequential"),
        (nn.Sequential(nn.Tanh()), "expected nn.Linear"),
        (nn.Sequential(nn.Linear(3, 2), nn.Softmax(dim=0)), "supported activations"),
        (nn.Sequential(), "no layers"),
    ],
)
def test_unsupported_models_raise(model, message):
    with pytest.raises((TypeError, ValueError), match=message):
        mlp_trace(model, torch.zeros(3), 0)


def test_bad_inputs_raise():
    model, x, _ = d10_model()
    with pytest.raises(ValueError, match="shape"):
        mlp_trace(model, torch.zeros(4), 0)
    with pytest.raises(ValueError, match="shape"):
        mlp_trace(model, [0.0, 0.0, 0.0], 0)
    with pytest.raises(ValueError, match="target"):
        mlp_trace(model, x, 3)
    with pytest.raises(ValueError, match="lr"):
        sgd_step(model, x, 0, lr=0)


@settings(max_examples=40)
@given(
    sizes=st.lists(st.integers(1, 5), min_size=2, max_size=4),
    act=st.sampled_from([nn.Tanh, nn.ReLU, nn.Sigmoid, None]),
    seed=st.integers(0, 10_000),
    data=st.data(),
)
def test_backprop_formulas_hold_for_random_networks(sizes, act, seed, data):
    torch.manual_seed(seed)
    modules = []
    for k in range(len(sizes) - 1):
        modules.append(nn.Linear(sizes[k], sizes[k + 1]))
        if act is not None and k < len(sizes) - 2:
            modules.append(act())
    model = nn.Sequential(*modules)
    x = torch.randn(sizes[0])
    y = data.draw(st.integers(0, sizes[-1] - 1))
    t = mlp_trace(model, x, y)
    layers = t.layers
    assert torch.allclose(layers[-1].delta, t.probs - torch.eye(sizes[-1], dtype=torch.float64)[y])
    for k in range(len(layers) - 1, -1, -1):
        prev = t.x if k == 0 else layers[k - 1].a
        assert torch.allclose(layers[k].weight_grad, torch.outer(layers[k].delta, prev))
        assert torch.allclose(layers[k].bias_grad, layers[k].delta)
        if k > 0:
            below = layers[k - 1]
            gate = DERIVATIVE[below.activation](below.z, below.a)
            expected = (layers[k].weight.T @ layers[k].delta) * gate
            assert torch.allclose(below.delta, expected)
