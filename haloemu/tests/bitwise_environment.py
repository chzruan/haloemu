"""The numerical environment in which the released-file tests compare bit for bit.

The released mass function emulators were built and their evidence files
written with one BLAS thread and the jit switch of the Gaussian processes
off. With two BLAS threads the served means move by up to 7e-14 and with
the jit on by up to 6.5e-12 (review of 2026-10-03, finding R5), enough to
fail an equality test. The fixtures of the released-file tests enter this
context so that the comparison does not depend on the allocation the test
suite runs on.
"""

from __future__ import annotations

import contextlib


@contextlib.contextmanager
def bitwise_environment():
    """One BLAS thread (``threadpoolctl``) and ``GPRegressor.use_jit = False`` for the duration."""
    from haloemu.core.gp import GPRegressor

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                                   # then the caller's environment must already be right
        threadpool_limits = None
    previous = GPRegressor.use_jit
    GPRegressor.use_jit = False
    try:
        if threadpool_limits is None:
            yield
        else:
            with threadpool_limits(limits=1):
                yield
    finally:
        GPRegressor.use_jit = previous
