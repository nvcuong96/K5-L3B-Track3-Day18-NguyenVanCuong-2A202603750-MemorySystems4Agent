from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import (
    build_chat_model,
    input_tokens_from_usage,
    message_text,
    turn_messages,
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent chỉ giữ lịch sử ngắn hạn bên trong từng thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Chỉ khởi tạo LangChain khi người dùng bật live mode và không ép offline.
        self.langchain_agent = (
            self._maybe_build_langchain_agent()
            if not force_offline and self.config.live_mode
            else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời bằng model thật nếu đã bật, nếu không chạy chế độ offline."""
        if self.langchain_agent is None:
            return self._reply_offline(thread_id, message)

        state = self.sessions.setdefault(thread_id, SessionState())
        # Ước lượng context trước lượt hiện tại, gồm lịch sử và câu hỏi mới.
        prompt_estimate = estimate_tokens(
            "\n".join(m["content"] for m in state.messages) + "\n" + message
        )
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        turn = turn_messages(result.get("messages", []))
        response = next(
            (message_text(item) for item in reversed(turn) if getattr(item, "type", None) == "ai"),
            "",
        )

        # Ưu tiên usage do provider trả về; nếu thiếu thì dùng estimator chung.
        input_tokens = input_tokens_from_usage(turn)
        output_tokens = sum(
            int((getattr(item, "usage_metadata", None) or {}).get("output_tokens", 0))
            for item in turn
        )
        state.prompt_tokens_processed += input_tokens if input_tokens is not None else prompt_estimate
        state.token_usage += output_tokens or estimate_tokens(response)
        # Lưu bản sao gọn phục vụ thống kê/fallback, còn live history nằm trong checkpointer.
        state.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        return {
            "response": response,
            "prompt_tokens": input_tokens if input_tokens is not None else prompt_estimate,
            "mode": "live",
        }

    def token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.token_usage if state else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.prompt_tokens_processed if state else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời xác định; chỉ dùng các tin nhắn đã có trong thread hiện tại."""
        state = self.sessions.setdefault(thread_id, SessionState())
        # Prompt chỉ bao gồm lịch sử thread này và tin nhắn mới, không có hồ sơ bền vững.
        prompt = "\n".join(
            f"{item['role']}: {item['content']}" for item in state.messages
        )
        prompt = f"{prompt}\nuser: {message}" if prompt else f"user: {message}"
        prompt_tokens = estimate_tokens(prompt)

        response = self._offline_response(message)
        state.messages.append({"role": "user", "content": message})
        state.messages.append({"role": "assistant", "content": response})
        state.prompt_tokens_processed += prompt_tokens
        state.token_usage += estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    @staticmethod
    def _offline_response(message: str) -> str:
        """Phản hồi dự phòng đơn giản, không suy diễn thông tin chưa được cung cấp."""
        text = message.strip()
        if not text:
            return "Bạn có thể cho mình biết thêm thông tin không?"
        return f"Mình đã ghi nhận: {text}"

    def _maybe_build_langchain_agent(self):
        """Tạo LangChain agent có checkpoint lịch sử ngắn hạn theo thread."""
        # Import lazy để benchmark offline không cần cài/khởi tạo SDK live.
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            system_prompt=(
                "Bạn là trợ lý hữu ích. Trả lời bằng ngôn ngữ người dùng đang dùng. "
                "Chỉ dựa vào nội dung hội thoại hiện tại; không giả vờ nhớ người dùng "
                "ở thread khác và không bịa thông tin cá nhân."
            ),
            checkpointer=InMemorySaver(),
        )
