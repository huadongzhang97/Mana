"""Entry-owned expert metadata; no tensor storage or process-wide registry.

Only the weight store creates CachedExpertPayload for an arena entry. Its tensor
views keep their shape, dtype, strides and address for that entry's generation;
their values may change in place without invalidating a projection descriptor.
Callers must retain the arena lease until every CPU/GPU consumer has completed.
This mapping is not a lease and must never be reused after its entry is evicted.
Plain external dictionaries deliberately receive no metadata caching.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class ExpertProjection:
    rows: int
    columns: int
    bits: int
    device: object
    pointers: tuple


class CachedExpertPayload(Mapping):
    """Immutable tensor mapping and lazy backend-specific validated metadata."""
    __slots__ = ('_tensors', '_descriptors', '__weakref__')

    def __init__(self, tensors):
        self._tensors = MappingProxyType(dict(tensors))
        self._descriptors = {}

    def __getitem__(self, key):
        return self._tensors[key]

    def __iter__(self):
        return iter(self._tensors)

    def __len__(self):
        return len(self._tensors)

    def projection(self, backend, prefix, validate):
        key = backend, prefix
        if key not in self._descriptors:
            # Failure never leaves a partly validated descriptor in the cache.
            descriptor = validate(self._tensors)
            if not isinstance(descriptor, ExpertProjection):
                raise TypeError('expert descriptor validator returned the wrong type')
            self._descriptors[key] = descriptor
        return self._descriptors[key]
