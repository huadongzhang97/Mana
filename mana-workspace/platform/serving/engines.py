"""Add tool orchestration and workspace receipts to Mana Engine sessions."""
from pathlib import Path

from mana_engine.api import ChatEngine as BaseChat, with_engine as run_session


class ChatEngine(BaseChat):
    def generate_tools(self,messages,tokens,definitions,on_token=None,reasoning_effort=None):
        from mana.agent.adapters import AgentEngine
        return AgentEngine(self,self.tool_family,reasoning_effort=reasoning_effort).generate_tools(messages,tokens,definitions,on_token)


def with_engine(spec, handler):
    def record_capacity(session):
        if spec.get("ownership_path") and getattr(session, "capacity_plan", None):
            from mana.agent.storage import write_json
            write_json(Path(spec["ownership_path"]).parent / "capacity.json", session.capacity_plan)
        return handler(session)

    return run_session(spec, record_capacity, chat_class=ChatEngine)
