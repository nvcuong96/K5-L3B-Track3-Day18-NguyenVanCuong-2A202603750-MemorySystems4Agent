from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import (
    build_chat_model,
    input_tokens_from_usage,
    message_text,
    turn_messages,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent kết hợp lịch sử thread, hồ sơ User.md và compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # Chỉ khởi tạo SDK/API model khi live mode được bật rõ ràng.
        self.langchain_agent = (
            self._maybe_build_langchain_agent()
            if not force_offline and self.config.live_mode
            else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Cập nhật hồ sơ/bộ nhớ rồi trả lời ở chế độ live hoặc offline."""
        if self.langchain_agent is None:
            return self._reply_offline(user_id, thread_id, message)

        # Lưu các fact trước khi dựng context để lượt hiện tại cũng dùng được fact mới.
        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        prompt_estimate = self._estimate_prompt_context_tokens(user_id, thread_id)
        context = self.compact_memory.context(thread_id)
        profile = self.profile_store.read_text(user_id)
        # Đưa persistent profile và compact summary vào prompt hiện tại.
        contextual_message = (
            "Thông tin hồ sơ lâu dài của người dùng:\n"
            f"{profile}\n\nTóm tắt hội thoại cũ trong thread này:\n"
            f"{context.get('summary', '')}\n\nTin nhắn hiện tại:\n{message}"
        )
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": contextual_message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        turn = turn_messages(result.get("messages", []))
        response = next(
            (message_text(item) for item in reversed(turn) if getattr(item, "type", None) == "ai"),
            "",
        )
        input_tokens = input_tokens_from_usage(turn)
        output_tokens = sum(
            int((getattr(item, "usage_metadata", None) or {}).get("output_tokens", 0))
            for item in turn
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + (
            input_tokens if input_tokens is not None else prompt_estimate
        )
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + (
            output_tokens or estimate_tokens(response)
        )
        self.compact_memory.append(thread_id, "assistant", response)
        return {
            "response": response,
            "prompt_tokens": input_tokens if input_tokens is not None else prompt_estimate,
            "mode": "live",
        }

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường offline xác định: cập nhật profile, compact context và bộ đếm."""
        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        answer_tokens = estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + answer_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _update_profile(self, user_id: str, message: str) -> None:
        """Ghi các fact nhận diện được; upsert giúp fact mới thay fact cũ."""
        for key, value in extract_profile_updates(message).items():
            self.profile_store.upsert_fact(user_id, key, value)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Student TODO: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        # Prompt gồm profile bền vững và trạng thái gọn của đúng thread hiện tại.
        context = self.compact_memory.context(thread_id)
        recent = context.get("messages", [])
        recent_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in recent if isinstance(item, dict)
        )
        text = "\n".join((
            self.profile_store.read_text(user_id),
            str(context.get("summary", "")),
            recent_text,
        ))
        return estimate_tokens(text)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời recall từ hồ sơ User.md, không phụ thuộc thread đã ghi fact."""
        facts = self.profile_store.facts(user_id)
        if not facts:
            return "Mình chưa có thông tin hồ sơ để nhắc lại. Bạn có thể cho mình biết thêm không?"

        # Chọn field theo các từ khóa trong câu hỏi; câu hỏi tổng quát lấy toàn bộ hồ sơ.
        query = message.casefold()
        selected: list[tuple[str, str]] = []
        cues = {
            "name": ("tên", "gọi là"),
            "profession": ("nghề", "công việc", "làm gì", "chức danh"),
            "location": ("ở đâu", "nơi ở", "đang ở", "sống ở", "địa điểm"),
            "response_style": ("style", "phong cách", "kiểu trả lời", "trả lời", "bullet", "ngắn gọn"),
            "interests": ("quan tâm", "sở thích", "đang học", "kỹ thuật", "tech"),
            "favorite_drink": ("uống", "đồ uống", "thức uống", "cà phê", "trà"),
            "favorite_food": ("món ăn", "thích ăn", "đồ ăn"),
            "pet": ("thú cưng", "nuôi", "con gì", "chó", "mèo"),
        }
        for key, labels in PROFILE_FIELDS.items():
            value = facts.get(key)
            if not value:
                continue
            if not query or any(cue in query for cue in cues.get(key, ())) or self._asks_for_profile(query):
                selected.append((labels, value))
        if not selected:
            # Dùng toàn hồ sơ cho câu recall có dạng "nhắc lại giúp mình..."
            # nhưng không khớp cue field cụ thể.
            if self._asks_for_profile(query):
                selected = [(PROFILE_FIELDS[k], v) for k, v in facts.items() if k in PROFILE_FIELDS]
        if selected:
            return "\n".join(f"- {label}: {value}" for label, value in selected)
        return "Mình chưa tìm thấy thông tin đó trong hồ sơ đã lưu."

    @staticmethod
    def _asks_for_profile(query: str) -> bool:
        return any(term in query for term in ("nhắc lại", "nhớ lại", "thông tin của mình", "về mình", "hồ sơ"))

    def _maybe_build_langchain_agent(self):
        """Tạo LangChain agent dùng LangGraph checkpointer cho lịch sử ngắn hạn."""
        # Import lazy để offline không cần cài SDK/provider live.
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        return create_agent(
            model=build_chat_model(self.config.model),
            tools=[],
            system_prompt=(
                "Bạn là trợ lý hữu ích. Trả lời bằng ngôn ngữ người dùng. "
                "Ưu tiên thông tin trong hồ sơ và tóm tắt được cung cấp; nếu thiếu "
                "thông tin thì nói rõ, không tự bịa fact cá nhân."
            ),
            checkpointer=InMemorySaver(),
        )
