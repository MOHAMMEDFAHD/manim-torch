# Gallery

Each film is one file in the `gallery/` folder of the repository, named by its
concept ID. Every number a film shows is computed by PyTorch when it renders,
and its subtitles are saved next to the video as a WebVTT caption file.

| ID | Film | File | Notebook |
| --- | --- | --- | --- |
| T.04 | Strides and memory layout | `gallery/t04_strides.py` | `notebooks/t04_strides.ipynb` |
| T.08 | Broadcasting | `gallery/t08_broadcasting.py` | `notebooks/t08_broadcasting.ipynb` |
| L.03 | A matrix as a linear map | `gallery/l03_linear_map.py` | `notebooks/l03_linear_map.ipynb` |
| L.13 | Eigenvalues and eigenvectors | `gallery/l13_eigen.py` | `notebooks/l13_eigen.ipynb` |
| D.08 | Reverse-mode differentiation | `gallery/d08_reverse_mode.py` | `notebooks/d08_reverse_mode.ipynb` |
| D.10 | Backpropagation through a small network | `gallery/d10_backprop_mlp.py` | `notebooks/d10_backprop_mlp.ipynb` |

## Render a film

From the repository root, after installing the package:

```bash
manim -qm gallery/t04_strides.py StridesFilm
```

`-qm` renders at 720p. Use `-ql` for a quick 480p check or `-qh` for 1080p.
The video and its `.vtt` captions are written under `media/videos/`.

## Build the files for the website

`scripts/build_web.py` renders every film and writes what the project website
needs into `web/<film_id>/`: `video.mp4`, `poster.png` (the moment the film marks with `mark_poster()`),
`captions.vtt` and `trace.json` (every value the film shows, see
[Trace files](trace_schema.md)). It also writes `web/index.json`, which lists
the films.

```bash
python scripts/build_web.py                  # all films at 1080p
python scripts/build_web.py --quality l      # a quick 480p build
python scripts/build_web.py --only l03_linear_map
python scripts/build_web.py --trace-only     # traces only, no rendering
```

## Notebooks

Each film has a Colab notebook in `notebooks/`. It checks the same ideas with
real PyTorch and ends with a short scene that draws your own tensor. See
`notebooks/README.md` for how to run them.
