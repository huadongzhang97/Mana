"""Versioned, payload-free weight descriptions. Layout is independent of execution.

Groups describe repeated experts without allocating one Python object per expert.
Each tensor has its own file, offset, stride, shape and encoding; scales can be
separate tensors. A descriptor does not imply that an executor supports it.
"""
import json
import math
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional, Tuple


def byte_count(value, name="bytes", positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError("%s must be a %s integer" % (name, "positive" if positive else "nonnegative"))
    return value


@dataclass(frozen=True)
class Quantization:
    method: str
    storage_dtype: str
    group_size: Optional[int] = None

    def __post_init__(self):
        if not self.method or not self.storage_dtype:
            raise ValueError("quantization method and storage dtype are required")
        if self.group_size is not None:
            byte_count(self.group_size, "quantization group size", True)


@dataclass(frozen=True)
class TensorLayout:
    role: str
    file: str
    offset: int
    nbytes: int
    stride: int
    shape: Optional[Tuple[int, ...]]
    quantization: Quantization

    def __post_init__(self):
        path = PurePosixPath(self.file)
        if (not self.role or not self.file or path.is_absolute() or ".." in path.parts
                or "\\" in self.file or PureWindowsPath(self.file).drive or ":" in self.file):
            raise ValueError("tensor file must be a relative path inside the model directory")
        byte_count(self.offset, "tensor offset")
        byte_count(self.nbytes, "tensor size", True)
        byte_count(self.stride, "tensor stride")
        if self.shape is not None:
            object.__setattr__(self, "shape", tuple(self.shape))
            for size in self.shape:
                byte_count(size, "tensor dimension", True)
            widths = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
            if self.quantization.method == "none" and self.quantization.storage_dtype in widths:
                if math.prod(self.shape) * widths[self.quantization.storage_dtype] != self.nbytes:
                    raise ValueError("unquantized tensor size does not match shape")


@dataclass(frozen=True)
class WeightBlock:
    key: str
    kind: str
    layer: Optional[int]
    index: int
    tensors: Tuple[TensorLayout, ...]
    host_bytes: int
    device_bytes: int
    operation: str = "opaque"

    @property
    def encoded_bytes(self):
        return sum(t.nbytes for t in self.tensors)


@dataclass(frozen=True)
class WeightGroup:
    name: str
    kind: str
    layer: Optional[int]
    count: int
    tensors: Tuple[TensorLayout, ...]
    host_bytes: int
    device_bytes: int
    operation: str = "opaque"

    def __post_init__(self):
        if not self.name or not self.kind or not self.operation:
            raise ValueError("weight group name and kind are required")
        byte_count(self.count, "group count", True)
        if self.layer is not None:
            byte_count(self.layer, "layer")
        object.__setattr__(self, "tensors", tuple(self.tensors))
        if not self.tensors or len({t.role for t in self.tensors}) != len(self.tensors):
            raise ValueError("tensor roles must be nonempty and unique within a block")
        byte_count(self.host_bytes, "host bytes", True)
        byte_count(self.device_bytes, "device bytes", True)
        if self.host_bytes < sum(t.nbytes for t in self.tensors):
            raise ValueError("host allocation cannot be smaller than encoded tensors")

    def block(self, index):
        byte_count(index, "block index")
        if index >= self.count:
            raise IndexError("weight block index outside group")
        tensors = tuple(TensorLayout(t.role, t.file, t.offset + index*t.stride,
                                    t.nbytes, 0, t.shape, t.quantization) for t in self.tensors)
        return WeightBlock(self.name + "/" + str(index), self.kind, self.layer, index,
                           tensors, self.host_bytes, self.device_bytes, self.operation)


@dataclass(frozen=True)
class WeightDescriptor:
    architecture: str
    groups: Tuple[WeightGroup, ...]
    coverage: str = "routed_experts"
    schema: int = 1
    source_repo: Optional[str] = None
    source_revision: Optional[str] = None

    def __post_init__(self):
        if type(self.schema) is not int or self.schema != 1 or not self.architecture or self.coverage not in ("routed_experts", "all_weights"):
            raise ValueError("unsupported weight descriptor schema, architecture or coverage")
        object.__setattr__(self, "groups", tuple(self.groups))
        if not self.groups or len({g.name for g in self.groups}) != len(self.groups):
            raise ValueError("weight groups must be nonempty and uniquely named")

    def validate_files(self, root):
        root = Path(root).resolve()
        sizes = {}
        for group in self.groups:
            for tensor in group.tensors:
                path = (root / tensor.file).resolve()
                if root not in path.parents:
                    raise ValueError("weight file escapes model directory")
                if path not in sizes:
                    sizes[path] = path.stat().st_size
                if tensor.offset + (group.count-1)*tensor.stride + tensor.nbytes > sizes[path]:
                    raise ValueError("truncated weight file: " + tensor.file)

    def summary(self):
        return dict(schema=self.schema, architecture=self.architecture, coverage=self.coverage,
                    source_repo=self.source_repo, source_revision=self.source_revision,
                    descriptor_sha256=hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
                        separators=(",", ":")).encode("utf-8")).hexdigest(),
                    groups=len(self.groups), blocks=sum(g.count for g in self.groups),
                    encoded_bytes=sum(sum(t.nbytes for t in g.tensors)*g.count for g in self.groups),
                    max_host_block_bytes=max(g.host_bytes for g in self.groups),
                    max_device_block_bytes=max(g.device_bytes for g in self.groups),
                    encodings=sorted({t.quantization.method for g in self.groups for t in g.tensors}))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if data.get("schema") != 1:
            raise ValueError("unsupported weight descriptor schema")
        groups = []
        for group in data["groups"]:
            tensors = [TensorLayout(**dict(t, quantization=Quantization(**t["quantization"])))
                       for t in group["tensors"]]
            groups.append(WeightGroup(**dict(group, tensors=tuple(tensors))))
        return cls(data["architecture"], tuple(groups), data["coverage"], data["schema"],
                   data.get("source_repo"), data.get("source_revision"))
