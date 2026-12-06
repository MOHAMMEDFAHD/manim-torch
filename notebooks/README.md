# Notebooks

One Colab notebook per film. Each one checks the film's ideas with real
PyTorch, then draws them with a short Manim scene you can change.

| ID | Notebook |
| --- | --- |
| T.04 | [Strides and memory layout](t04_strides.ipynb) |
| T.08 | [Broadcasting](t08_broadcasting.ipynb) |
| L.03 | [A matrix as a linear map](l03_linear_map.ipynb) |
| L.13 | [Eigenvalues and eigenvectors](l13_eigen.ipynb) |
| D.08 | [Reverse-mode differentiation](d08_reverse_mode.ipynb) |
| D.10 | [Backpropagation through a small network](d10_backprop_mlp.ipynb) |

## Run on Colab

Open the notebook in Colab and run the cells in order. The first code cell
installs Manim and manim-torch.

While the repository is private, Colab can't install manim-torch from GitHub.
Download the `wheel` artifact from the latest CI run (Actions, the run,
Artifacts), unzip it, upload `manim_torch-*.whl` to Colab's file panel, then
run the first cell.

## Run locally

With manim-torch installed (`pip install -e ".[dev]"`), open the notebook in
Jupyter, or run all of them as CI does:

```bash
pytest --nbmake notebooks
```

Keep notebooks saved without outputs.
