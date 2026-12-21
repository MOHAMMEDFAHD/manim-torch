import numpy as np
from manim import tempconfig
from PIL import Image
from t07_gather import GatherFilm, t07_numbers


def test_gather_and_scatter_add():
    n = t07_numbers()
    assert n["gathered"].tolist() == [[12, 10], [21, 21]]
    assert n["scattered"].tolist() == [[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]]
    assert n["grad"].tolist() == n["scattered"].tolist()


def test_list_indexing_copies():
    n = t07_numbers()
    assert n["picked"].tolist() == [[12, 10], [22, 20]]
    assert not n["picked_shared"]
    assert n["after_write"].tolist() == n["x"].tolist()


def test_duplicates_masks_and_cross_entropy():
    n = t07_numbers()
    assert n["scatter_plain"][1, 1] in (7.0, 8.0)
    assert n["scatter_max"][1, 1] == 8.0
    assert n["masked"].tolist() == [20, 21, 22]
    assert np.isclose(n["loss_gather"], n["loss_ce"])


def test_dim_zero_and_out_of_range():
    n = t07_numbers()
    assert n["gathered_rows"].tolist() == [[20, 11, 22]]
    assert "out of bounds" in n["out_of_range"]


def test_pairs_and_their_equivalents():
    n = t07_numbers()
    assert n["pairs"].tolist() == [12, 20]
    assert n["rows_swapped"].tolist() == [[20, 21, 22], [10, 11, 12]]
    assert n["broadcast"].tolist() == n["picked"].tolist()
    assert n["index_select"].tolist() == n["picked"].tolist()
    assert n["take_along"].tolist() == n["gathered"].tolist()


def test_writing_with_an_index_goes_into_x():
    n = t07_numbers()
    assert n["list_write"].tolist() == [[-1, 11, -1], [-1, 21, -1]]
    assert n["masked_write"].tolist() == [[10, 11, 12], [0, 0, 0]]
    assert n["index_put_acc"][1, 1].item() == 15.0


def test_embedding_lookup_and_gradient():
    n = t07_numbers()
    assert n["lookup_same"]
    assert n["looked_up"].tolist()[0] == [6.0, 7.0, 8.0]
    assert n["emb_grad"].tolist() == [[1.0] * 3, [0.0] * 3, [2.0] * 3, [0.0] * 3]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = GatherFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "With dim=1 the index picks a column, in the same row: x[0, 2] = 12." in words
    assert any(w.startswith("Row 1 sends both its ones") for w in words)
    assert any(w.startswith("Column 0 reads row 1") for w in words)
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
            GatherFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
