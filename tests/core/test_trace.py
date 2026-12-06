import json
import math

import jsonschema
import pytest
import torch
from torch import nn

from manim_torch import __version__
from manim_torch.core.broadcast import broadcast_plan
from manim_torch.core.linear_map import linear_map_2d
from manim_torch.core.mlp import mlp_trace
from manim_torch.core.recorder import OpRecorder
from manim_torch.core.trace import SCHEMA_VERSION, export_trace, trace_schema, write_trace

VALIDATOR = jsonschema.Draft202012Validator(trace_schema())


def valid(trace):
    VALIDATOR.validate(trace)
    # and it survives a trip through JSON text
    return json.loads(json.dumps(trace, allow_nan=False))


def test_the_schema_itself_is_valid():
    jsonschema.Draft202012Validator.check_schema(trace_schema())


def test_header():
    trace = valid(export_trace("t04_strides"))
    assert trace["schema"] == "manim-torch/trace"
    assert trace["schema_version"] == SCHEMA_VERSION
    assert trace["film_id"] == "t04_strides"
    assert trace["torch_version"] == torch.__version__
    assert trace["manim_torch_version"] == __version__
    assert trace["objects"] == {}


def test_tensor_layout_and_values_round_trip():
    base = torch.arange(24.0).reshape(2, 3, 4)
    view = base.permute(2, 0, 1)[1:, :, ::2]
    t = valid(export_trace("x", v=view))["objects"]["v"]
    assert t["shape"] == list(view.shape)
    assert t["stride"] == list(view.stride())
    assert t["storage_offset"] == view.storage_offset()
    assert t["dtype"] == "float32"
    assert torch.equal(torch.tensor(t["values"], dtype=torch.float32), view)
    assert t["display"][0][0] == ["1", "9"]


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.bool, torch.float16, torch.bfloat16, torch.float64]
)
def test_dtypes_round_trip(dtype):
    t = (torch.arange(6) % 3).reshape(2, 3).to(dtype)
    entry = valid(export_trace("x", t=t))["objects"]["t"]
    assert torch.equal(torch.tensor(entry["values"], dtype=dtype), t)
    assert entry["dtype"] == str(dtype).removeprefix("torch.")


def test_special_floats_and_complex_numbers():
    t = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.5])
    entry = valid(export_trace("x", t=t))["objects"]["t"]
    assert entry["values"] == ["nan", "inf", "-inf", 1.5]
    c = torch.tensor([1 + 2j, -1j])
    entry = valid(export_trace("x", c=c))["objects"]["c"]
    assert entry["values"] == [[1.0, 2.0], [0.0, -1.0]]
    assert entry["dtype"] == "complex64"
    n = valid(export_trace("x", z=complex(0, 1), nan=math.nan))["objects"]
    assert n["z"]["value"] == [0.0, 1.0]
    assert n["nan"] == {"kind": "number", "value": "nan", "display": "nan"}


def test_conjugate_and_negative_views_are_resolved():
    c = torch.tensor([1 + 2j]).conj()
    assert valid(export_trace("x", c=c))["objects"]["c"]["values"] == [[1.0, -2.0]]


def test_graph_nodes_edges_and_gradients():
    x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        y = torch.sin(x * w) + x
    rec.graph.backward(y)
    g = valid(export_trace("d08", graph=rec.graph))["objects"]["graph"]
    assert [n["name"] for n in g["nodes"]] == ["x", "w", "mul", "sin", "add"]
    assert g["edges"] == [[0, 2], [1, 2], [2, 3], [3, 4], [0, 4]]
    assert g["nodes"][0]["grad"]["values"] == rec.graph.node(0).grad.item()
    assert g["nodes"][2]["grad_fn"] == "MulBackward0"
    assert g["nodes"][3]["value"]["display"] == "-0.279"


def test_modules_records_lists_text_and_none():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 2), nn.Tanh())
    objects = valid(
        export_trace(
            "x",
            model=model,
            plan=broadcast_plan((4, 1, 3), (5, 1)),
            linear=linear_map_2d(torch.eye(2)),
            mlp=mlp_trace(nn.Sequential(nn.Linear(3, 2)), torch.ones(3), 1),
            pair=(torch.ones(1), 2.5),
            notes={"why": "because", 3: None},
        )
    )["objects"]
    assert set(objects["model"]["parameters"]) == {"0.weight", "0.bias"}
    assert torch.equal(
        torch.tensor(objects["model"]["parameters"]["0.weight"]["values"]), model[0].weight
    )
    plan = objects["plan"]
    assert plan["type"] == "BroadcastPlan"
    assert plan["fields"]["result"]["items"][0] == {"kind": "number", "value": 4, "display": "4"}
    roles = plan["fields"]["operands"]["items"][1]["fields"]["roles"]["items"]
    assert {r["kind"] for r in roles} == {"text"}
    assert objects["linear"]["fields"]["rank"]["value"] == 2
    assert objects["mlp"]["type"] == "MLPTrace"
    assert objects["pair"]["items"][1]["display"] == "2.5"
    assert objects["notes"]["fields"] == {
        "why": {"kind": "text", "value": "because"},
        "3": {"kind": "none"},
    }


def test_things_a_trace_cannot_hold():
    with pytest.raises(TypeError, match=r"x\[1\] is a object"):
        export_trace("f", x=[1, object()])
    with pytest.raises(TypeError, match="type"):
        export_trace("f", cls=dataclass_type())
    with pytest.raises(ValueError, match="film_id"):
        export_trace("")


def dataclass_type():
    from manim_torch.core.linear_map import LinearMap2D

    return LinearMap2D  # the class itself, not an instance


def test_write_trace(tmp_path):
    path = tmp_path / "trace.json"
    trace = write_trace(path, "demo", t=torch.ones(2))
    assert json.loads(path.read_text(encoding="utf-8")) == trace
    valid(trace)


def test_bad_traces_fail_the_schema():
    trace = export_trace("x", t=torch.ones(2))
    trace["objects"]["t"]["kind"] = "matrix"
    with pytest.raises(jsonschema.ValidationError):
        VALIDATOR.validate(trace)
    with pytest.raises(jsonschema.ValidationError):
        VALIDATOR.validate({**export_trace("x"), "schema_version": 2})
