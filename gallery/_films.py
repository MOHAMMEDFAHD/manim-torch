"""The films in the gallery: module, scene class and numbers function for each.

Used by ``scripts/build_web.py`` and the tests, so every film is built and
checked the same way.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FilmEntry:
    """Where one film lives."""

    film_id: str
    module: str
    scene: str
    numbers: str

    def load(self) -> tuple[type[Any], Callable[[], dict[str, Any]]]:
        """Import the film's module and return its scene class and numbers function."""
        module = importlib.import_module(self.module)
        return getattr(module, self.scene), getattr(module, self.numbers)


FILMS = (
    FilmEntry("t01_tensor", "t01_tensor", "TensorFilm", "t01_numbers"),
    FilmEntry("t02_creation", "t02_creation", "CreationFilm", "t02_numbers"),
    FilmEntry("t03_shape", "t03_shape", "ShapeFilm", "t03_numbers"),
    FilmEntry("t04_strides", "t04_strides", "StridesFilm", "t04_numbers"),
    FilmEntry("t05_views", "t05_views", "ViewsFilm", "t05_numbers"),
    FilmEntry("t06_slicing", "t06_slicing", "SlicingFilm", "t06_numbers"),
    FilmEntry("t07_gather", "t07_gather", "GatherFilm", "t07_numbers"),
    FilmEntry("t08_broadcasting", "t08_broadcasting", "BroadcastingFilm", "t08_numbers"),
    FilmEntry("t09_cat_stack", "t09_cat_stack", "CatStackFilm", "t09_numbers"),
    FilmEntry("t10_elementwise", "t10_elementwise", "ElementwiseFilm", "t10_numbers"),
    FilmEntry("t11_reductions", "t11_reductions", "ReductionsFilm", "t11_numbers"),
    FilmEntry("t12_scans", "t12_scans", "ScanFilm", "t12_numbers"),
    FilmEntry("t13_sort", "t13_sort", "SortFilm", "t13_numbers"),
    FilmEntry("t14_where", "t14_where", "WhereFilm", "t14_numbers"),
    FilmEntry("t15_unfold", "t15_unfold", "UnfoldFilm", "t15_numbers"),
    FilmEntry("t16_histogram", "t16_histogram", "HistogramFilm", "t16_numbers"),
    FilmEntry("t17_dtypes", "t17_dtypes", "DtypeFilm", "t17_numbers"),
    FilmEntry("l01_dot_product", "l01_dot_product", "DotProductFilm", "l01_numbers"),
    FilmEntry("l02_outer", "l02_outer", "OuterFilm", "l02_numbers"),
    FilmEntry("l03_linear_map", "l03_linear_map", "LinearMapFilm", "l03_numbers"),
    FilmEntry("l04_matmul", "l04_matmul", "MatmulFilm", "l04_numbers"),
    FilmEntry("l05_einsum", "l05_einsum", "EinsumFilm", "l05_numbers"),
    FilmEntry("l06_vector_norms", "l06_vector_norms", "VectorNormsFilm", "l06_numbers"),
    FilmEntry("l07_condition", "l07_condition", "ConditionFilm", "l07_numbers"),
    FilmEntry("l08_determinant", "l08_determinant", "DeterminantFilm", "l08_numbers"),
    FilmEntry("l09_solve", "l09_solve", "SolveFilm", "l09_numbers"),
    FilmEntry("l10_lu", "l10_lu", "LUFilm", "l10_numbers"),
    FilmEntry("l11_cholesky", "l11_cholesky", "CholeskyFilm", "l11_numbers"),
    FilmEntry("l12_qr", "l12_qr", "QRFilm", "l12_numbers"),
    FilmEntry("l13_eigen", "l13_eigen", "EigenFilm", "l13_numbers"),
    FilmEntry("l14_power_iteration", "l14_power_iteration", "PowerIterationFilm", "l14_numbers"),
    FilmEntry("l15_svd", "l15_svd", "SVDFilm", "l15_numbers"),
    FilmEntry("l16_pinv", "l16_pinv", "PinvFilm", "l16_numbers"),
    FilmEntry("l17_matrix_exp", "l17_matrix_exp", "MatrixExpFilm", "l17_numbers"),
    FilmEntry("d01_derivative", "d01_derivative", "DerivativeFilm", "d01_numbers"),
    FilmEntry("d02_directional", "d02_directional", "DirectionalFilm", "d02_numbers"),
    FilmEntry("d03_gradient", "d03_gradient", "GradientFilm", "d03_numbers"),
    FilmEntry("d04_jacobian", "d04_jacobian", "JacobianFilm", "d04_numbers"),
    FilmEntry("d05_hessian", "d05_hessian", "HessianFilm", "d05_numbers"),
    FilmEntry("d06_graph", "d06_graph", "GraphFilm", "d06_numbers"),
    FilmEntry("d07_chain_rule", "d07_chain_rule", "ChainRuleFilm", "d07_numbers"),
    FilmEntry("d08_reverse_mode", "d08_reverse_mode", "ReverseModeFilm", "d08_numbers"),
    FilmEntry("d09_forward_mode", "d09_forward_mode", "ForwardModeFilm", "d09_numbers"),
    FilmEntry("d10_backprop_mlp", "d10_backprop_mlp", "BackpropFilm", "d10_numbers"),
    FilmEntry("d11_graph_control", "d11_graph_control", "GraphControlFilm", "d11_numbers"),
    FilmEntry("d12_gradcheck", "d12_gradcheck", "GradcheckFilm", "d12_numbers"),
    FilmEntry("d13_hessian_vector", "d13_hessian_vector", "HessianVectorFilm", "d13_numbers"),
    FilmEntry("d14_integration", "d14_integration", "IntegrationFilm", "d14_numbers"),
)
