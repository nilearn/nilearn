"""Types or Type aliases used by Nilearn.

Many of those correspond to the types of variable
declared in nilearn._utils.doc.

Several of them can be enforced at run time using
nilearn._utils.param_validation.check_params.

To expand the functionality of check_params you need to:

-   describe the expected type for that parameter / attribute
    in this module ``nilearn.typing``
    It must be something that ``isinstance`` can handle.

-   expand the ``type_map`` dictionary of ``check_params``
    to pair the name of the parameter / attribute with its expected type.
"""

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar

import numpy as np
import pandas as pd
from joblib.memory import Memory
from nibabel import Nifti1Image
from numpy import ndarray
from numpy.typing import DTypeLike

if TYPE_CHECKING:
    import polars as pl
    from matplotlib.colors import Colormap

_KT = TypeVar("_KT")
_VT = TypeVar("_VT")

if TYPE_CHECKING:

    class TypedBunch(dict[_KT, _VT]):
        """Typed stand-in for sklearn.utils.Bunch."""

        def __getattr__(self, key: str) -> _VT: ...
        def __setattr__(self, key: str, value: _VT) -> None: ...

else:
    # to avoid TypedBunch existing at runtime
    # with empty __getattr__/__setattr__
    TypedBunch = dict

Integer: TypeAlias = int | np.integer
Float: TypeAlias = float | np.floating
NonNullScalar: TypeAlias = Float | Integer
Scalar: TypeAlias = NonNullScalar | None
SingleConfound: TypeAlias = pd.DataFrame | np.ndarray | str | pathlib.Path

Annotate: TypeAlias = bool
AvailableMeshes: TypeAlias = Literal[
    "fsaverage3",
    "fsaverage4",
    "fsaverage5",
    "fsaverage6",
    "fsaverage7",
    "fsaverage",
]
BgOnData: TypeAlias = bool
BlackBg: TypeAlias = Literal[True, False, "auto"]
BorderSize: TypeAlias = Integer
CbarTickFormat: TypeAlias = str
ColorBar: TypeAlias = bool
if TYPE_CHECKING:
    ColormapLike: TypeAlias = Colormap | str | None
else:
    ColormapLike: TypeAlias = str | None
ClusterThreshold: TypeAlias = Integer
Connected: TypeAlias = bool
CopyHeader: TypeAlias = bool
DType: TypeAlias = DTypeLike | None
# Dataframes and series accepted as input by the public API,
# converted to pandas with nilearn._utils.dataframes.to_pandas.
# Only used where non-pandas inputs are supported:
# see https://github.com/nilearn/nilearn/issues/6335
if TYPE_CHECKING:
    DataFrameLike: TypeAlias = pd.DataFrame | pl.DataFrame
    SeriesLike: TypeAlias = pd.Series | pl.Series
else:
    DataFrameLike: TypeAlias = pd.DataFrame
    SeriesLike: TypeAlias = pd.Series
DataDir: TypeAlias = str | pathlib.Path | None
Detrend: TypeAlias = bool
DesignOnly: TypeAlias = bool
DisplayMode: TypeAlias = Literal[
    "ortho", "tiled", "mosaic", "x", "y", "z", "yx", "xz", "yz"
]
DisplayModeGlassBrain: TypeAlias = Literal[
    "ortho",
    "x",
    "y",
    "z",
    "xz",
    "yx",
    "yz",
    "l",
    "r",
    "lr",
    "lzr",
    "lyr",
    "lzry",
    "lyrz",
]
DrawCross: TypeAlias = bool
ForceResample: TypeAlias = bool
HeightControl: TypeAlias = Literal[None, "fpr", "fdr", "bonferroni"]
if TYPE_CHECKING:
    HrfModel: TypeAlias = (
        Literal[
            "spm",
            "spm + derivative",
            "spm + derivative + dispersion",
            "fir",
            "glover",
            "glover + derivative",
            "glover + derivative + dispersion",
        ]
        | Callable
        | list[Callable]
        | None
    )
else:
    HrfModel: TypeAlias = str | Callable | list | None

HighPass: TypeAlias = Scalar
# Index along the last dimension of an image (see image.index_img).
# Tuples are not included: numpy treats them as multidimensional indices.
ImgIndex: TypeAlias = (
    int
    | slice
    | range
    | list[int]
    | list[bool]
    | np.ndarray
    | SeriesLike
    | DataFrameLike
)
LowerCutoff: TypeAlias = Float
LowPass: TypeAlias = Scalar
MaskStrategy: TypeAlias = Literal[
    "background", "epi", "whole-brain-template", "gm-template", "wm-template"
]
MemoryLike: TypeAlias = Memory | str | pathlib.Path | None
MemoryLevel: TypeAlias = Integer
NJobs: TypeAlias = Integer
# 'ols' or 'arN' where N is a positive integer (e.g. 'ar1', 'ar3').
# This pattern cannot be expressed with Literal,
# so validation happens at run time.
NoiseModel: TypeAlias = str
NPerm: TypeAlias = Integer
NSubject: TypeAlias = int | list[int] | tuple[int, ...] | None
NiimgLike: TypeAlias = Nifti1Image | str | pathlib.Path
Opening: TypeAlias = bool | Integer
OutputFile: TypeAlias = str | pathlib.Path | None
Radiological: TypeAlias = bool
ReductionStrategy: TypeAlias = Literal[
    "mean",
    "median",
    "sum",
    "minimum",
    "maximum",
    "standard_deviation",
    "variance",
]
RandomState: TypeAlias = Integer | np.random.RandomState | None
ReportEngine: TypeAlias = Literal["matplotlib", "plotly", "brainsprite"]
ResamplingInterpolation: TypeAlias = Literal["continuous", "nearest"]
Resolution: TypeAlias = Integer | None
Resume: TypeAlias = bool
ScreeningPercentile: TypeAlias = Scalar
if TYPE_CHECKING:
    Signals: TypeAlias = np.ndarray | pd.DataFrame | pl.DataFrame
else:
    Signals: TypeAlias = np.ndarray | pd.DataFrame
SmoothingFwhm: TypeAlias = Scalar
Standardize: TypeAlias = Literal["zscore_sample", "psc", None]
StandardizeConfounds: TypeAlias = bool
SupportedRegressors: TypeAlias = Literal[
    "ridge",
    "ridge_regressor",
    "lasso",
    "lasso_regressor",
    "svr",
    "dummy_regressor",
]
SupportedClassifiers: TypeAlias = Literal[
    "svc_l1",
    "svc_l2",
    "svc",
    "logistic_l1",
    "logistic_l2",
    "logistic",
    "ridge_classifier",
    "dummy_classifier",
]
TableLike: TypeAlias = str | pathlib.Path | pd.DataFrame
TargetAffine: TypeAlias = ndarray | list | tuple | None

# Note that this is usable as for static type checking,
# as type checkers will complain
# about using a generic and would prefer "list[int]" to "list".
TargetShape: TypeAlias = tuple | list | ndarray | None

Threshold: TypeAlias = Scalar | str

Tfce: TypeAlias = bool
Title: TypeAlias = str | None
Tr: TypeAlias = Scalar
Transparency: TypeAlias = Float | Integer | NiimgLike | None
TransparencyRange: TypeAlias = list | tuple | None
TwoSidedTest: TypeAlias = bool
Url: TypeAlias = str | None
UpperCutoff: TypeAlias = Float
Verbose: TypeAlias = bool | Integer
Vmin: TypeAlias = Scalar
Vmax: TypeAlias = Scalar
