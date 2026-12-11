"""manim-torch: animations of what PyTorch does inside, made with Manim Community.

Every number a manim-torch scene shows comes from PyTorch when the scene
renders. The maths lives in :mod:`manim_torch.core`, which never imports
Manim; the drawings only turn its results into shapes.

Importing ``manim_torch`` is cheap: the drawing classes, which need Manim,
load the first time you use one.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from manim_torch.theme import Theme, get_theme, set_theme

if TYPE_CHECKING:
    from manim_torch.core.recorder import OpRecorder
    from manim_torch.mobjects import (
        BracketMatrix,
        CodeLines,
        CodePanel,
        CompGraph,
        GraphBox,
        MemoryRibbon,
        MLPDiagram,
        RibbonCell,
        ShapeBadge,
        TensorCell,
        TensorGrid,
        TextAxes,
        ViewLink,
    )
    from manim_torch.scenes import TorchLinearMapScene

__version__ = "0.1.0"

__all__ = [
    "BracketMatrix",
    "CodeLines",
    "CodePanel",
    "CompGraph",
    "GraphBox",
    "MLPDiagram",
    "MemoryRibbon",
    "OpRecorder",
    "RibbonCell",
    "ShapeBadge",
    "TensorCell",
    "TensorGrid",
    "TextAxes",
    "Theme",
    "TorchLinearMapScene",
    "ViewLink",
    "__version__",
    "get_theme",
    "set_theme",
]

_DRAWINGS = (
    "BracketMatrix",
    "CodeLines",
    "CodePanel",
    "CompGraph",
    "GraphBox",
    "MLPDiagram",
    "MemoryRibbon",
    "RibbonCell",
    "ShapeBadge",
    "TensorCell",
    "TensorGrid",
    "TextAxes",
    "ViewLink",
)


def __getattr__(name: str) -> Any:
    if name in _DRAWINGS:
        return getattr(import_module("manim_torch.mobjects"), name)
    if name == "TorchLinearMapScene":
        return import_module("manim_torch.scenes").TorchLinearMapScene
    if name == "OpRecorder":
        return import_module("manim_torch.core.recorder").OpRecorder
    raise AttributeError(f"module 'manim_torch' has no attribute {name!r}")
