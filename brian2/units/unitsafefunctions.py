"""
Unit-aware replacements for numpy functions.
"""

from functools import wraps

import numpy as np

from .fundamentalunits import (
    DIMENSIONLESS,
    Quantity,
    check_units,
    fail_for_dimension_mismatch,
    get_dimensions,
    wrap_function_dimensionless,
    wrap_function_keep_dimensions,
    wrap_function_remove_dimensions,
)

__all__ = [
    "log",
    "log10",
    "exp",
    "expm1",
    "log1p",
    "exprel",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "diagonal",
    "ravel",
    "trace",
    "dot",
    "where",
    "ones_like",
    "zeros_like",
    "arange",
    "linspace",
    "ptp",
    "concat",
    "concatenate",
    "stack",
    "hstack",
    "vstack",
    "append",
]


def _dimensions_with_zero(first, second):
    """
    Dimensions shared by two arguments that already passed
    `fail_for_dimension_mismatch`. A plain (dimensionless) ``0`` is allowed to
    stand in for a value with any dimensions, in this case the dimensions of
    the other argument are returned.
    """
    dim = get_dimensions(first)
    if dim is DIMENSIONLESS:
        dim = get_dimensions(second)
    return dim


def concatenate(arrays, axis=0, out=None, **kwargs):
    """
    Join arrays along an existing axis, preserving their common dimensions.

    Arguments are the same as for `numpy.concatenate`. All input arrays must
    have matching dimensions (unitless zeros are allowed). If provided, `out`
    must have the same dimensions as the result.
    """
    arrays = list(arrays)
    if not arrays:
        return np.concat(arrays, axis=axis, out=out, **kwargs)
    dimensions = []
    for array in arrays:
        try:
            dimensions.append(get_dimensions(array))
        except TypeError:
            dimensions.append(None)  # e.g. string arrays accepted by numpy
    dim = next(
        (d for d in dimensions if d is not None and d is not DIMENSIONLESS),
        DIMENSIONLESS,
    )
    if dim is not DIMENSIONLESS:
        for array in arrays:
            fail_for_dimension_mismatch(
                array, dim, "Concatenated arrays need matching dimensions"
            )
    if out is not None:
        fail_for_dimension_mismatch(
            get_dimensions(out), dim, "Output has incorrect dimensions"
        )
    if dim is DIMENSIONLESS:
        return np.concatenate(arrays, axis=axis, out=out, **kwargs)
    result = np.concatenate(
        [np.asarray(array) for array in arrays],
        axis=axis,
        out=None if out is None else np.asarray(out),
        **kwargs,
    )
    return out if out is not None else Quantity(result, dim=dim)


# Alias as introduced by numpy 2.0
concat = concatenate


def stack(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    """
    Join arrays along a new axis, preserving their common dimensions.

    Arguments are the same as for `numpy.stack`. Dimensions are checked in the
    same way as for `concatenate`.
    """
    arrays = [np.asanyarray(array) for array in arrays]
    if not arrays:
        raise ValueError("need at least one array to stack")
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("all input arrays must have the same shape")
    if axis < 0:
        axis += arrays[0].ndim + 1
    expanded = [np.expand_dims(array, axis) for array in arrays]
    return concatenate(expanded, axis=axis, out=out, dtype=dtype, casting=casting)


def hstack(tup, *, dtype=None, casting="same_kind"):
    """
    Stack arrays horizontally, preserving their common dimensions.

    Arguments are the same as for `numpy.hstack`. Dimensions are checked in the
    same way as for `concatenate`.
    """
    arrays = [np.atleast_1d(array) for array in tup]
    axis = 0 if arrays and arrays[0].ndim == 1 else 1
    return concatenate(arrays, axis=axis, dtype=dtype, casting=casting)


def vstack(tup, *, dtype=None, casting="same_kind"):
    """
    Stack arrays vertically, preserving their common dimensions.

    Arguments are the same as for `numpy.vstack`. Dimensions are checked in the
    same way as for `concatenate`.
    """
    arrays = [np.atleast_2d(array) for array in tup]
    return concatenate(arrays, axis=0, dtype=dtype, casting=casting)


def append(arr, values, axis=None):
    """
    Append values to the end of an array, preserving their common dimensions.

    Arguments are the same as for `numpy.append`. Dimensions are checked in the
    same way as for `concatenate`.
    """
    arr = np.asanyarray(arr)
    if axis is None:
        if arr.ndim != 1:
            arr = arr.ravel()
        values = np.asanyarray(values).ravel()
        axis = arr.ndim - 1
    return concatenate((arr, values), axis=axis)


def where(condition, *args, **kwds):  # pylint: disable=C0111
    if len(args) == 0:
        # nothing to do
        return np.where(condition, *args, **kwds)
    elif len(args) == 2:
        # check that x and y have the same dimensions
        fail_for_dimension_mismatch(
            args[0], args[1], "x and y need to have the same dimensions"
        )

        # as both arguments have the same unit, just use the first one's
        # (unless it is a plain 0, which is compatible with any unit)
        dim = _dimensions_with_zero(args[0], args[1])
        if dim is DIMENSIONLESS:
            return np.where(condition, *args, **kwds)
        else:
            dimensionless_args = [np.asarray(arg) for arg in args]
            return Quantity.with_dimensions(
                np.where(condition, *dimensionless_args), dim
            )
    else:
        # illegal number of arguments, let numpy take care of this
        return np.where(condition, *args, **kwds)


where.__doc__ = np.where.__doc__
where._do_not_run_doctests = True

# Functions that work on dimensionless quantities only
sin = wrap_function_dimensionless(np.sin)
sinh = wrap_function_dimensionless(np.sinh)
arcsin = wrap_function_dimensionless(np.arcsin)
arcsinh = wrap_function_dimensionless(np.arcsinh)
cos = wrap_function_dimensionless(np.cos)
cosh = wrap_function_dimensionless(np.cosh)
arccos = wrap_function_dimensionless(np.arccos)
arccosh = wrap_function_dimensionless(np.arccosh)
tan = wrap_function_dimensionless(np.tan)
tanh = wrap_function_dimensionless(np.tanh)
arctan = wrap_function_dimensionless(np.arctan)
arctanh = wrap_function_dimensionless(np.arctanh)

log = wrap_function_dimensionless(np.log)
log10 = wrap_function_dimensionless(np.log10)
exp = wrap_function_dimensionless(np.exp)
expm1 = wrap_function_dimensionless(np.expm1)
log1p = wrap_function_dimensionless(np.log1p)

ptp = wrap_function_keep_dimensions(np.ptp)


@check_units(x=1, result=1)
def exprel(x):
    x = np.asarray(x)
    if issubclass(x.dtype.type, np.integer):
        result = np.empty_like(x, dtype=np.float64)
    else:
        result = np.empty_like(x)
    # Following the implementation of exprel from scipy.special
    if x.shape == ():
        if np.abs(x) < 1e-16:
            return 1.0
        elif x > 717:
            return np.inf
        else:
            return np.expm1(x) / x
    else:
        small = np.abs(x) < 1e-16
        big = x > 717
        in_between = np.logical_not(small | big)
        result[small] = 1.0
        result[big] = np.inf
        result[in_between] = np.expm1(x[in_between]) / x[in_between]
        return result


ones_like = wrap_function_remove_dimensions(np.ones_like)
zeros_like = wrap_function_remove_dimensions(np.zeros_like)


def wrap_function_to_method(func):
    """
    Wraps a function so that it calls the corresponding method on the
    Quantities object (if called with a Quantities object as the first
    argument). All other arguments are left untouched.
    """

    @wraps(func)
    def f(x, *args, **kwds):  # pylint: disable=C0111
        if isinstance(x, Quantity):
            return getattr(x, func.__name__)(*args, **kwds)
        else:
            # no need to wrap anything
            return func(x, *args, **kwds)

    f.__doc__ = func.__doc__
    f.__name__ = func.__name__
    f._do_not_run_doctests = True
    return f


@wraps(np.arange)
def arange(*args, **kwargs):
    # arange has a bit of a complicated argument structure unfortunately
    # we leave the actual checking of the number of arguments to numpy, though

    # default values
    start = kwargs.pop("start", 0)
    step = kwargs.pop("step", 1)
    stop = kwargs.pop("stop", None)
    if len(args) == 1:
        if stop is not None:
            raise TypeError("Duplicate definition of 'stop'")
        stop = args[0]
    elif len(args) == 2:
        if start != 0:
            raise TypeError("Duplicate definition of 'start'")
        if stop is not None:
            raise TypeError("Duplicate definition of 'stop'")
        start, stop = args
    elif len(args) == 3:
        if start != 0:
            raise TypeError("Duplicate definition of 'start'")
        if stop is not None:
            raise TypeError("Duplicate definition of 'stop'")
        if step != 1:
            raise TypeError("Duplicate definition of 'step'")
        start, stop, step = args
    elif len(args) > 3:
        raise TypeError("Need between 1 and 3 non-keyword arguments")
    if stop is None:
        raise TypeError("Missing stop argument.")
    fail_for_dimension_mismatch(
        start,
        stop,
        error_message=(
            "Start value {start} and stop value {stop} have to have the same units."
        ),
        start=start,
        stop=stop,
    )
    fail_for_dimension_mismatch(
        stop,
        step,
        error_message=(
            "Stop value {stop} and step value {step} have to have the same units."
        ),
        stop=stop,
        step=step,
    )
    dim = getattr(stop, "dim", DIMENSIONLESS)
    # start is a position-only argument in numpy 2.0
    # https://numpy.org/devdocs/release/2.0.0-notes.html#arange-s-start-argument-is-positional-only
    # TODO: check whether this is still the case in the final release
    if start == 0:
        return Quantity(
            np.arange(
                stop=np.asarray(stop),
                step=np.asarray(step),
                **kwargs,
            ),
            dim=dim,
        )
    else:
        return Quantity(
            np.arange(
                np.asarray(start),
                stop=np.asarray(stop),
                step=np.asarray(step),
                **kwargs,
            ),
            dim=dim,
        )


arange._do_not_run_doctests = True


@wraps(np.linspace)
def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None):
    fail_for_dimension_mismatch(
        start,
        stop,
        error_message=(
            "Start value {start} and stop value {stop} have to have the same units."
        ),
        start=start,
        stop=stop,
    )
    dim = _dimensions_with_zero(start, stop)
    result = np.linspace(
        np.asarray(start),
        np.asarray(stop),
        num=num,
        endpoint=endpoint,
        retstep=retstep,
        dtype=dtype,
    )
    return Quantity(result, dim=dim)


linspace._do_not_run_doctests = True

# these functions discard subclass info -- maybe a bug in numpy?
ravel = wrap_function_to_method(np.ravel)
diagonal = wrap_function_to_method(np.diagonal)
trace = wrap_function_to_method(np.trace)
dot = wrap_function_to_method(np.dot)

# This is a very minor detail: setting the __module__ attribute allows the
# automatic reference doc generation mechanism to attribute the functions to
# this module. Maybe also helpful for IDEs and other code introspection tools.
sin.__module__ = __name__
sinh.__module__ = __name__
arcsin.__module__ = __name__
arcsinh.__module__ = __name__
cos.__module__ = __name__
cosh.__module__ = __name__
arccos.__module__ = __name__
arccosh.__module__ = __name__
tan.__module__ = __name__
tanh.__module__ = __name__
arctan.__module__ = __name__
arctanh.__module__ = __name__

log.__module__ = __name__
exp.__module__ = __name__
ravel.__module__ = __name__
diagonal.__module__ = __name__
trace.__module__ = __name__
dot.__module__ = __name__
arange.__module__ = __name__
linspace.__module__ = __name__
