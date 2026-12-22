from typing import Annotated, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, Field


# Native capacity counters store whole bytes in an unsigned 64-bit integer.
MemoryGiB = Annotated[float, Field(strict=True, ge=2**-30, lt=2**34, allow_inf_nan=False)]


class MemoryLimits(BaseModel, extra="forbid"):
    ram_gib: Optional[MemoryGiB] = Field(description="Host memory budget in GiB, or null for automatic allocation")
    gpu_gib: Optional[MemoryGiB] = Field(description="GPU memory budget in GiB, or null for automatic allocation")


class KnowledgeBase(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    profile: str = "local"


class Binding(BaseModel):
    knowledge: List[str] = Field(default_factory=list, max_length=16)


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(5, ge=1, le=20)


class KnowledgeAnswer(Search):
    model: Optional[str] = None


class FlowRun(BaseModel):
    model: Optional[str] = None


class Chat(BaseModel):
    reasoning_effort: Optional[str] = None
    messages: List[dict] = Field(min_length=1, max_length=1024)
    model: Optional[str] = None
    app: str = Field("studio", max_length=100)
    conversation: Optional[str] = Field(None, max_length=100)
    max_tokens: int = Field(512, ge=1, le=8192)


class AgentRequest(BaseModel):
    model: Optional[str] = None
    reasoning_effort: Optional[str] = None
    task: str = Field(min_length=1, max_length=20000)
    app: str = Field("studio", max_length=100)
    conversation: Optional[str] = Field(None, max_length=100)
    permission: Optional[Literal["ask", "auto", "full", "workspace", "read-only"]] = None
    allow_exec: Optional[bool] = Field(default=None, strict=True)


class AgentPermissions(BaseModel, extra="forbid"):
    mode: Literal["ask", "auto", "full"]


class BenchmarkRequest(BaseModel, extra="forbid"):
    model: str = Field(min_length=1,max_length=200)
    prompt: str = Field(min_length=1,max_length=20000)
    max_tokens: int = Field(default=64,ge=1,le=4096)


class MessageDelivery(BaseModel):
    mode: Literal["queue", "steer"]


class Guidance(BaseModel):
    id: UUID
    text: str = Field(min_length=1, max_length=300000, pattern=r"\S")


class ChatTurn(BaseModel):
    share_history_with: Optional[str] = Field(None, max_length=256)
    max_tokens: int = Field(512, ge=1, le=8192)
    workspace_tools: bool = False
    reasoning_effort: Optional[str] = None
    id: UUID
    parent: Optional[UUID] = None
    content: str = Field(min_length=1, max_length=300000)
    model: Optional[str] = None
    app: str = Field("studio", min_length=1, max_length=100)
    conversation: str = Field(min_length=1, max_length=100)


class Flow(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    nodes: List[dict] = Field(min_length=1, max_length=64)


class Schedule(FlowRun):
    notify_channel: Optional[str] = Field(None,max_length=64)
    workflow: str
    interval_seconds: int = Field(ge=10, le=31536000)


class Policy(BaseModel):
    disabled: List[str] = Field(max_length=512)
