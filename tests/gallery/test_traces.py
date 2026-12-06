import json

import jsonschema
import pytest
import torch

from _films import FILMS
from manim_torch.core.trace import export_trace, trace_schema

VALIDATOR = jsonschema.Draft202012Validator(trace_schema())


def test_every_gallery_film_is_listed():
    from pathlib import Path

    gallery = Path(__file__).resolve().parents[2] / "gallery"
    films = {p.stem for p in gallery.glob("[a-z][0-9][0-9]_*.py")}
    assert films == {entry.film_id for entry in FILMS}


@pytest.mark.parametrize("entry", FILMS, ids=lambda e: e.film_id)
def test_each_film_writes_a_valid_trace(entry):
    scene, numbers = entry.load()
    assert scene.film_id == entry.film_id
    n = numbers()
    trace = json.loads(json.dumps(export_trace(entry.film_id, **n), allow_nan=False))
    VALIDATOR.validate(trace)
    assert set(trace["objects"]) == set(n)
    # every top-level tensor reads back exactly
    for name, value in n.items():
        if isinstance(value, torch.Tensor) and not value.is_complex():
            entry_ = trace["objects"][name]
            back = torch.tensor(entry_["values"], dtype=getattr(torch, entry_["dtype"]))
            assert torch.equal(back, value.detach()), name
