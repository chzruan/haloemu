"""Per-call memoisation for derived-property recipes.

A recipe evaluates the same ingredient at the same θ many times. One
``xi_hh`` prediction called ``b_cum.predict_mass``, ``hmf.predict`` and
``xi_mm.predict`` six times each and re-predicted the small-r D-surface
twice — four times under the log-n mass continuation, which recurses into
``interp_D``. Every ingredient is a deterministic function of θ, so all but
the first evaluation is waste.

**Scope, not lifetime.** Memoisation is active only inside :func:`scope`,
which :meth:`haloemu.registry.Registry.predict` opens around a derived
recipe. Outside a scope the decorator is a straight pass-through, so
trained-artifact callers, the training paths and the tests behave exactly
as before — and an artifact mutated between calls (a seed-debias block
attached, say) can never be served a stale value. The cache is
thread-local, so concurrent predictions do not share entries.

Results are stored as copies and hits are returned as copies, so neither
the cache nor a caller can be corrupted by the other writing into an
array.
"""

from __future__ import annotations

import contextlib
import functools
import threading

import numpy as np

_state = threading.local()


class _Scope(dict):
    """Cache for one recipe evaluation.

    ``keep`` holds the argument tuples alive: unrecognised objects are
    keyed by ``id()``, which is only unambiguous while the object exists.
    """

    def __init__(self):
        super().__init__()
        self.keep = []


def active():
    """The cache for the current scope, or ``None`` outside one."""
    return getattr(_state, "cache", None)


@contextlib.contextmanager
def scope():
    """Activate memoisation for the duration of one recipe evaluation.

    Re-entrant: a nested scope shares the outer cache rather than starting
    a second one, so a recipe that resolves another recipe still collapses
    their shared ingredients.
    """
    outer = active()
    if outer is not None:
        yield outer
        return
    _state.cache = _Scope()
    try:
        yield _state.cache
    finally:
        _state.cache = None


def _key(obj):
    """Hashable, value-based key for one argument."""
    if isinstance(obj, np.ndarray):
        return ("a", obj.shape, obj.dtype.str, obj.tobytes())
    if isinstance(obj, np.generic):
        return ("v", type(obj).__name__, obj.item())
    if isinstance(obj, (str, bytes)):
        return ("v", type(obj).__name__, obj)
    if isinstance(obj, (bool, int, float, type(None))):
        # type in the key: hash(True) == hash(1), and 1.0 == 1
        return ("v", type(obj).__name__, obj)
    if isinstance(obj, (list, tuple)):
        return ("s", type(obj).__name__, tuple(_key(o) for o in obj))
    if isinstance(obj, dict):
        return ("d", tuple((str(k), _key(v)) for k, v in sorted(obj.items())))
    return ("o", id(obj))          # artifacts and the like: identity


def _copy(obj):
    """Deep-ish copy of a result: arrays copied, containers rebuilt."""
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, tuple):
        return tuple(_copy(o) for o in obj)
    if isinstance(obj, list):
        return [_copy(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _copy(v) for k, v in obj.items()}
    return obj


def memoized(fn):
    """Cache ``fn`` on its arguments while a :func:`scope` is active.

    Apply only to pure functions of their arguments — for methods that
    means everything they read off ``self`` must be fixed for the
    scope's lifetime, which holds for trained artifacts.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kw):
        cache = active()
        if cache is None:
            return fn(*args, **kw)
        key = (fn.__module__, fn.__qualname__, _key(args), _key(kw))
        hit = cache.get(key, _MISS)
        if hit is not _MISS:
            return _copy(hit)
        out = fn(*args, **kw)
        cache[key] = _copy(out)
        cache.keep.append(args)
        return out
    wrapper.__wrapped__ = fn
    return wrapper


_MISS = object()
