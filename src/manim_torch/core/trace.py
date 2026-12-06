"""Write every value a film shows as JSON, for the project website.

:func:`export_trace` takes named objects (tensors, numbers, recorded graphs,
modules, and the dataclasses from :mod:`manim_torch.core`) and returns a
plain ``dict`` that :func:`json.dumps` can write. The layout is described in
``docs/trace_schema.md`` and checked by the JSON Schema in
``manim_torch/core/trace_schema.json``.

Values are written exactly as PyTorch holds them. Each tensor and number also
carries ``display``: the text the film shows, from :func:`~manim_torch.core.format.fmt`.
JSON has no ``NaN`` or infinity, so those are written as the strings
``"nan"``, ``"inf"`` and ``"-inf"``. A complex number is written as
``[real, imaginary]``.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import torch
from torch import nn

from manim_torch import __version__
from manim_torch.core.format import fmt
from manim_torch.core.recorder import Graph

__all__ = ["SCHEMA_VERSION", "export_trace", "trace_schema", "write_trace"]

SCHEMA_VERSION = 1
"""Raised when the layout changes in a way that could break a reader."""

Number = int | float | str | list[Any]


def _number(value: complex | float | bool) -> Number:
    # A JSON-safe number: bools and ints as they are, special floats as text.
    if isinstance(value, bool | int):
        return value
    if isinstance(value, complex):
        return [_number(value.real), _number(value.imag)]
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _nested(values: Any, leaf: Any) -> Any:
    if isinstance(values, list):
        return [_nested(v, leaf) for v in values]
    return leaf(values)


def _tensor(t: torch.Tensor) -> dict[str, Any]:
    t = t.detach()
    plain = t.cpu().resolve_conj().resolve_neg()
    values = plain.tolist()
    return {
        "kind": "tensor",
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "storage_offset": t.storage_offset(),
        "dtype": str(t.dtype).removeprefix("torch."),
        "values": _nested(values, _number),
        "display": _nested(values, fmt),
    }


def _graph(graph: Graph) -> dict[str, Any]:
    return {
        "kind": "graph",
        "nodes": [
            {
                "id": node.id,
                "name": node.name,
                "inputs": list(node.inputs),
                "grad_fn": node.grad_fn,
                "value": _tensor(node.value),
                "grad": None if node.grad is None else _tensor(node.grad),
            }
            for node in graph
        ],
        "edges": [list(edge) for edge in graph.edges],
    }


def _encode(obj: Any, path: str) -> dict[str, Any]:
    if isinstance(obj, torch.Tensor):
        return _tensor(obj)
    if isinstance(obj, Graph):
        return _graph(obj)
    if isinstance(obj, nn.Module):
        return {
            "kind": "module",
            "type": type(obj).__name__,
            "parameters": {name: _tensor(p) for name, p in obj.named_parameters()},
        }
    if obj is None:
        return {"kind": "none"}
    if isinstance(obj, enum.Enum):
        return {"kind": "text", "value": str(obj.value)}
    if isinstance(obj, str):
        return {"kind": "text", "value": obj}
    if isinstance(obj, bool | int | float | complex):
        return {"kind": "number", "value": _number(obj), "display": fmt(obj)}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "kind": "record",
            "type": type(obj).__name__,
            "fields": {
                f.name: _encode(getattr(obj, f.name), f"{path}.{f.name}")
                for f in dataclasses.fields(obj)
            },
        }
    if isinstance(obj, Mapping):
        return {
            "kind": "record",
            "type": "dict",
            "fields": {str(k): _encode(v, f"{path}[{k!r}]") for k, v in obj.items()},
        }
    if isinstance(obj, list | tuple):
        return {"kind": "list", "items": [_encode(v, f"{path}[{k}]") for k, v in enumerate(obj)]}
    raise TypeError(
        f"{path} is a {type(obj).__name__}, which a trace can't hold; pass tensors, numbers, "
        "text, recorded graphs, modules, dataclasses, or lists and dicts of those"
    )


def export_trace(film_id: str, **objects: Any) -> dict[str, Any]:
    """Return every named object as JSON-ready data for the website.

    Args:
        film_id: The film these values belong to, such as ``"t04_strides"``.
        **objects: The values the film shows, by name.

    Raises:
        ValueError: If ``film_id`` is empty.
        TypeError: If an object (or something inside it) can't be written.

    Example:
        >>> trace = export_trace("demo", t=torch.arange(4).reshape(2, 2).T)
        >>> trace["objects"]["t"]["values"], trace["objects"]["t"]["stride"]
        ([[0, 2], [1, 3]], [1, 2])
    """
    if not film_id:
        raise ValueError("film_id must not be empty")
    return {
        "schema": "manim-torch/trace",
        "schema_version": SCHEMA_VERSION,
        "film_id": film_id,
        "torch_version": torch.__version__,
        "manim_torch_version": __version__,
        "objects": {name: _encode(obj, name) for name, obj in objects.items()},
    }


def write_trace(path: str | Path, film_id: str, **objects: Any) -> dict[str, Any]:
    """Write :func:`export_trace` to ``path`` as UTF-8 JSON and return it."""
    trace = export_trace(film_id, **objects)
    Path(path).write_text(json.dumps(trace, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return trace


def trace_schema() -> dict[str, Any]:
    """The JSON Schema that every trace follows."""
    text = resources.files("manim_torch.core").joinpath("trace_schema.json").read_text("utf-8")
    schema: dict[str, Any] = json.loads(text)
    return schema
