# Notebooks

One Colab notebook per film. Each one checks the film's ideas with real
PyTorch, then draws them with a short Manim scene you can change.

| ID | Notebook |
| --- | --- |
| T.01 | [Tensor as an n-dimensional array](t01_tensor.ipynb) |
| T.02 | [Creation sequences](t02_creation.ipynb) |
| T.03 | [Shape, rank and number of elements](t03_shape.ipynb) |
| T.04 | [Strides and memory layout](t04_strides.ipynb) |
| T.05 | [Views: reshape, transpose, permute](t05_views.ipynb) |
| T.06 | [Basic indexing and slicing](t06_slicing.ipynb) |
| T.07 | [Gather, scatter and advanced indexing](t07_gather.ipynb) |
| T.08 | [Broadcasting](t08_broadcasting.ipynb) |
| T.09 | [Concatenate, stack and split](t09_cat_stack.ipynb) |
| T.10 | [Element-wise and special functions](t10_elementwise.ipynb) |
| T.11 | [Reductions along an axis](t11_reductions.ipynb) |
| T.12 | [Scans (prefix operations)](t12_scans.ipynb) |
| T.13 | [Sorting, top-k and quantiles](t13_sort.ipynb) |
| T.14 | [Comparison, where and clamp](t14_where.ipynb) |
| T.15 | [Sliding windows](t15_unfold.ipynb) |
| T.16 | [Histograms, bincount and unique](t16_histogram.ipynb) |
| T.17 | [Type promotion and dtypes](t17_dtypes.ipynb) |
| L.01 | [Dot product, cosine similarity, cross product](l01_dot_product.ipynb) |
| L.02 | [Outer and Kronecker products](l02_outer.ipynb) |
| L.03 | [A matrix as a linear map](l03_linear_map.ipynb) |
| L.04 | [Matrix multiplication and batching](l04_matmul.ipynb) |
| L.05 | [Einsum and tensor contraction](l05_einsum.ipynb) |
| L.06 | [Vector norms](l06_vector_norms.ipynb) |
| L.07 | [Matrix norms and the condition number](l07_condition.ipynb) |
| L.08 | [Determinant and log-determinant](l08_determinant.ipynb) |
| L.09 | [Linear systems and the inverse](l09_solve.ipynb) |
| L.10 | [LU factorization with partial pivoting](l10_lu.ipynb) |
| L.11 | [Cholesky factorization](l11_cholesky.ipynb) |
| L.12 | [QR factorization](l12_qr.ipynb) |
| L.13 | [Eigenvalues and eigenvectors](l13_eigen.ipynb) |
| L.14 | [Power iteration](l14_power_iteration.ipynb) |
| L.15 | [Singular value decomposition and rank](l15_svd.ipynb) |
| L.16 | [Pseudoinverse and least squares](l16_pinv.ipynb) |
| L.17 | [Matrix exponential and powers](l17_matrix_exp.ipynb) |
| D.01 | [The derivative and finite differences](d01_derivative.ipynb) |
| D.02 | [Partial and directional derivatives](d02_directional.ipynb) |
| D.03 | [Gradient and gradient fields](d03_gradient.ipynb) |
| D.04 | [The Jacobian matrix](d04_jacobian.ipynb) |
| D.05 | [The Hessian and curvature](d05_hessian.ipynb) |
| D.06 | [The computational graph](d06_graph.ipynb) |
| D.07 | [The multivariate chain rule](d07_chain_rule.ipynb) |
| D.08 | [Reverse-mode differentiation](d08_reverse_mode.ipynb) |
| D.09 | [Forward mode and dual numbers](d09_forward_mode.ipynb) |
| D.10 | [Backpropagation through a small network](d10_backprop_mlp.ipynb) |
| D.11 | [Graph control: leaves, accumulation, detach and no-grad](d11_graph_control.ipynb) |
| D.12 | [Custom autograd functions and gradient checking](d12_gradcheck.ipynb) |
| D.13 | [Higher-order derivatives and Hessian-vector products](d13_hessian_vector.ipynb) |
| D.14 | [Numerical integration](d14_integration.ipynb) |

## Run on Colab

Open the notebook in Colab with its badge and run the cells in order. The
first code cell installs Manim and manim-torch from PyPI.

To try changes that aren't released yet, download the `wheel` artifact from
a CI run (Actions, the run, Artifacts), unzip it, upload `manim_torch-*.whl`
to Colab's file panel, then run the first cell: it installs the wheel instead.

## Run locally

With manim-torch installed (`pip install -e ".[dev]"`), open the notebook in
Jupyter, or run all of them as CI does:

```bash
pytest --nbmake notebooks
```

Keep notebooks saved without outputs.
