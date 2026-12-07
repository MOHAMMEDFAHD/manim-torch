import numpy as np
import pytest
import torch
from manim import tempconfig
from PIL import Image
from t11_reductions import SCORES, ReductionsFilm, X, t11_numbers


def test_sums_fold_the_named_axis():
    n = t11_numbers()
    x = torch.tensor(X)
    # dim 0 disappears: one sum per column.
    assert n["sum0"].tolist() == [x[0, j].item() + x[1, j].item() for j in range(3)]
    assert n["sum1"].tolist() == [sum(row) for row in X]
    assert n["total"].item() == sum(map(sum, X))
    assert n["sum0"].shape == (3,) and n["sum1"].shape == (2,)


def test_keepdim_and_the_square_matrix_trap():
    n = t11_numbers()
    assert n["mean1_keep"].shape == (2, 1) and n["mean1"].shape == (2,)
    assert torch.equal(n["centred"].mean(dim=1), torch.zeros(2))
    with pytest.raises(RuntimeError) as error:
        n["x"] - n["mean1"]
    assert str(error.value) == n["mismatch"]
    # Square input: no error, but the rows are not centred.
    assert n["wrong"].shape == n["right"].shape == (3, 3)
    assert not torch.equal(n["wrong"].mean(dim=1), torch.zeros(3))
    assert torch.equal(n["right"].mean(dim=1), torch.zeros(3))


def test_max_values_indices_and_gradients():
    n = t11_numbers()
    assert n["max_values"].tolist() == [max(row) for row in SCORES]
    assert n["max_indices"].tolist() == [row.index(max(row)) for row in SCORES]
    one_hot = torch.zeros(2, 3)
    one_hot[torch.arange(2), n["max_indices"]] = 1
    assert torch.equal(n["max_grad"], one_hot)
    assert torch.equal(n["sum_grad"], torch.ones(2, 3))


def test_variance_and_its_correction():
    n = t11_numbers()
    row = n["row"]
    gaps = ((row - row.mean()) ** 2).sum().item()
    assert n["dev_sum"] == gaps == 2.0
    assert n["var1"] == pytest.approx(gaps / (len(row) - 1))
    assert n["var0"] == pytest.approx(gaps / len(row))
    assert n["var0"] == pytest.approx(np.var(row.numpy()))  # NumPy divides by N


def test_channel_means():
    n = t11_numbers()
    assert n["batch_shape"] == (8, 3, 4, 4)
    assert n["channel_shape"] == (1, 3, 1, 1)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ReductionsFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("1 + 4 = 5, 2 + 5 = 7, 3 + 6 = 9" in w for w in words)
    assert any("4 + 5 + 6 = 15" in w for w in words)
    times = [t for t, _ in film.captions]
    assert times == sorted(times)


def test_last_frame_is_the_same_every_time(tmp_path):
    frames = []
    for run in range(2):
        settings = {
            "media_dir": str(tmp_path / str(run)),
            "quality": "low_quality",
            "save_last_frame": True,
            "write_to_movie": False,
            "disable_caching": True,
            "verbosity": "ERROR",
        }
        with tempconfig(settings):
            ReductionsFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
