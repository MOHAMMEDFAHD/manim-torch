# Trace files

Each film can write a trace: a JSON file with every value it shows, taken
from PyTorch when the film renders. The project website reads these files,
so it never has to type or recompute a number.

`scripts/build_web.py` writes one per film as `web/<film_id>/trace.json`. You
can make your own with `manim_torch.core.trace.export_trace`:

```python
import json
import torch
from manim_torch.core.trace import export_trace

x = torch.arange(6).reshape(2, 3)
trace = export_trace("my_film", x=x, xt=x.T)
print(json.dumps(trace, indent=1))
```

The JSON Schema is shipped with the package as
`manim_torch/core/trace_schema.json`, and `trace_schema()` returns it. Every
trace the tests write is checked against it.

## The top level

| Key | Value |
| --- | --- |
| `schema` | Always `"manim-torch/trace"`. |
| `schema_version` | `1`. It goes up when the layout changes in a way that could break a reader. |
| `film_id` | Which film, such as `"t04_strides"`. |
| `torch_version` | The PyTorch version that computed the values. |
| `manim_torch_version` | The manim-torch version that wrote the file. |
| `objects` | The film's values by name. Each one has a `kind`, listed below. |

## Kinds

**`tensor`**

| Key | Value |
| --- | --- |
| `shape` | `list(t.shape)` |
| `stride` | `list(t.stride())`, in elements |
| `storage_offset` | `t.storage_offset()` |
| `dtype` | Such as `"float32"`, `"int64"`, `"bool"`, `"complex64"` |
| `values` | `t.tolist()`: nested lists shaped like the tensor, exactly as PyTorch holds them |
| `display` | The same nested lists, each value as the text the film shows |

**`number`**: `value` and `display`, as for one tensor element.

**`text`**: `value`, a string. Enums, such as broadcasting's axis roles, are
written as their value.

**`none`**: nothing else; it stands for Python's `None`.

**`graph`**: a computation recorded with `OpRecorder`.

| Key | Value |
| --- | --- |
| `nodes` | One per tensor, in the order they were made: `id`, `name`, `inputs` (ids), `grad_fn` (such as `"MulBackward0"`, or `null` for a leaf), `value` (a tensor), and `grad` (a tensor, or `null` before backward or when the output doesn't depend on it) |
| `edges` | `[input id, node id]` pairs |

**`module`**: an `nn.Module`, as `type` (such as `"Sequential"`) and
`parameters`, a tensor per name from `named_parameters()`.

**`record`**: a dataclass from `manim_torch.core`, or a dict. `type` is the
class name (or `"dict"`), and `fields` maps each field to a value of any kind.

**`list`**: a list or tuple, as `items`, each of any kind.

## Numbers JSON can't hold

- `NaN`, infinity and minus infinity are written as the strings `"nan"`,
  `"inf"` and `"-inf"`.
- A complex number is written as `[real, imaginary]`. In a complex tensor
  every element is such a pair, so read `dtype` to tell a complex vector
  from a real matrix.

## Reading a tensor back

```python
import torch

entry = trace["objects"]["xt"]
values = torch.tensor(entry["values"], dtype=getattr(torch, entry["dtype"]))
```

This works for real dtypes without `"nan"` or `"inf"` strings. The tests
check that this gives back exactly the tensor that was written.
