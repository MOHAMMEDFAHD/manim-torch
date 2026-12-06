"""Record a PyTorch computation as a graph, with real values and real gradients.

Inside ``with OpRecorder() as rec:``, every PyTorch call that returns a
tensor becomes a node of ``rec.graph``. Tensors made before the block are
leaves. After the block, :meth:`Graph.backward` asks autograd for the
gradient of an output with respect to every node, so the gradients a film
shows are exactly the ones PyTorch computes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.overrides import TorchFunctionMode, resolve_name

__all__ = ["Graph", "Node", "OpRecorder"]

# Names PyTorch gives some operators, shortened to what people write.
_SHORT_NAMES = {
    "__add__": "add",
    "__radd__": "add",
    "__sub__": "sub",
    "__rsub__": "sub",
    "__mul__": "mul",
    "__rmul__": "mul",
    "__truediv__": "div",
    "__rtruediv__": "div",
    "__matmul__": "matmul",
    "__pow__": "pow",
    "__neg__": "neg",
}


@dataclass
class Node:
    """One tensor in a recorded computation."""

    id: int
    name: str
    """For a leaf, its name; for an operation, the PyTorch function, such as ``mul``."""
    inputs: tuple[int, ...]
    """Ids of the nodes this one was computed from (empty for leaves)."""
    value: torch.Tensor
    """A detached copy of the tensor's value when it was made."""
    tensor: torch.Tensor = field(repr=False)
    """The tensor itself, kept for asking autograd about it."""
    grad_fn: str | None
    """The name of the autograd node that made it, such as ``MulBackward0``."""
    grad: torch.Tensor | None = None
    """Filled in by :meth:`Graph.backward`."""

    @property
    def is_leaf(self) -> bool:
        """Whether the tensor came from outside the recorded block."""
        return not self.inputs and self.grad_fn is None

    def __deepcopy__(self, memo: dict[int, Any]) -> Node:
        # A node is a record of what happened, so a copy is the same record.
        # PyTorch can't deep-copy a tensor in the middle of a graph, and Manim
        # deep-copies drawings (and the nodes they hold) all the time.
        return self


@dataclass
class Graph:
    """The nodes of a recorded computation, in the order they were made."""

    nodes: list[Node] = field(default_factory=list)

    def __iter__(self) -> Iterator[Node]:
        return iter(self.nodes)

    def __len__(self) -> int:
        return len(self.nodes)

    def node(self, id: int) -> Node:
        """Return the node with this id."""
        return self.nodes[id]

    def find(self, tensor: torch.Tensor) -> Node:
        """Return the node recorded for ``tensor``.

        Raises:
            ValueError: If the tensor was not recorded.
        """
        for node in self.nodes:
            if node.tensor is tensor:
                return node
        raise ValueError("this tensor is not in the recorded graph")

    @property
    def edges(self) -> list[tuple[int, int]]:
        """Every ``(input id, node id)`` pair, in recording order."""
        return [(i, node.id) for node in self.nodes for i in node.inputs]

    def leaves(self) -> list[Node]:
        """The nodes that came from outside the recorded block."""
        return [node for node in self.nodes if node.is_leaf]

    def backward(self, output: torch.Tensor) -> None:
        """Fill in every node's gradient of ``output``, computed by autograd.

        Nodes that don't require grad, or that ``output`` doesn't depend on,
        keep ``grad=None``.

        Raises:
            ValueError: If ``output`` is not a recorded tensor with one element.
        """
        out = self.find(output)
        if out.tensor.numel() != 1:
            raise ValueError(
                f"backward needs an output with one element, got shape {tuple(out.tensor.shape)}"
            )
        wanted = [n for n in self.nodes if n.tensor.requires_grad]
        grads = torch.autograd.grad(
            out.tensor, [n.tensor for n in wanted], retain_graph=True, allow_unused=True
        )
        for node in self.nodes:
            node.grad = None
        for node, grad in zip(wanted, grads, strict=True):
            node.grad = None if grad is None else grad.detach().clone()

    def check_against_autograd(self) -> None:
        """Check the recorded edges against autograd's own graph.

        For every recorded operation, the inputs that require grad must be
        exactly the tensors autograd's node for it points back to.

        Raises:
            ValueError: If the two graphs disagree.
        """
        for node in self.nodes:
            fn = node.tensor.grad_fn
            if fn is None:
                continue
            expected = {_autograd_id(self.node(i).tensor) for i in node.inputs}
            expected.discard(None)
            found = {id(f) for f, _ in fn.next_functions if f is not None}
            if not expected <= found:
                raise ValueError(
                    f"node {node.id} ({node.name}) disagrees with autograd: recorded inputs "
                    "are not all among its autograd inputs"
                )


class OpRecorder(TorchFunctionMode):
    """Record every PyTorch call that makes a tensor, inside a ``with`` block.

    Args:
        names: Names for tensors made before the block, such as
            ``{"x": x, "w": w}``. Unnamed ones are called ``input 0``, ``input 1``...

    Example:
        >>> x = torch.tensor(2.0, requires_grad=True)
        >>> with OpRecorder(names={"x": x}) as rec:
        ...     y = (x * 3).sin()
        >>> [n.name for n in rec.graph]
        ['x', 'mul', 'sin']
    """

    def __init__(self, names: Mapping[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.graph = Graph()
        self._names = {id(t): name for name, t in (names or {}).items()}
        self._ids: dict[int, int] = {}
        self._unnamed = 0

    def __enter__(self) -> OpRecorder:
        # TorchFunctionMode.__enter__ has no type hints in PyTorch.
        super().__enter__()  # type: ignore[no-untyped-call]
        return self

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = resolve_name(func) or getattr(func, "__name__", "op")
        if name.endswith("__get__"):
            return out
        results = [out] if isinstance(out, torch.Tensor) else list(_tensors_in(out))
        if not results:
            return out
        given = list(_tensors_in((args, kwargs)))
        short = name.rsplit(".", 1)[-1]
        short = _SHORT_NAMES.get(short, short)
        if any(r is t for r in results for t in given):
            if short.endswith("_") and not short.endswith("__"):
                raise ValueError(
                    f"OpRecorder can't draw the in-place operation {short}: it changes a tensor "
                    f"already in the graph; use the out-of-place {short[:-1]} instead"
                )
            return out  # a call that hands back its input, such as .contiguous()
        inputs = tuple(self._node_id(t) for t in given)
        if len(results) == 1 and isinstance(out, torch.Tensor):
            self._add(out, short, inputs)
        else:
            for k, result in enumerate(results):
                self._add(result, f"{short}[{k}]", inputs)
        return out

    def _node_id(self, tensor: torch.Tensor) -> int:
        known = self._ids.get(id(tensor))
        if known is not None and self.graph.node(known).tensor is tensor:
            return known
        name = self._names.get(id(tensor))
        if name is None:
            name = f"input {self._unnamed}"
            self._unnamed += 1
        return self._add(tensor, name, ())

    def _add(self, tensor: torch.Tensor, name: str, inputs: tuple[int, ...]) -> int:
        node = Node(
            id=len(self.graph.nodes),
            name=name,
            inputs=inputs,
            value=tensor.detach().clone(),
            tensor=tensor,
            grad_fn=None if tensor.grad_fn is None else tensor.grad_fn.name(),
        )
        self.graph.nodes.append(node)
        self._ids[id(tensor)] = node.id
        return node.id


def _tensors_in(obj: Any) -> Iterable[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _tensors_in(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _tensors_in(item)


def _autograd_id(tensor: torch.Tensor) -> int | None:
    # The autograd node a tensor feeds into its consumers: its grad_fn, or for
    # a leaf that requires grad, the AccumulateGrad node that stores .grad.
    if tensor.grad_fn is not None:
        return id(tensor.grad_fn)
    if tensor.requires_grad:
        view = tensor.view_as(tensor)
        assert view.grad_fn is not None
        return id(view.grad_fn.next_functions[0][0])
    return None
