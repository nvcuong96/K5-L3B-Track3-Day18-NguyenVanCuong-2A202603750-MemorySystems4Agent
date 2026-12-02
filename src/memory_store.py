from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    from vi_text import find_known_locations, normalize_text, split_sentences
except ImportError:  # package import
    from .vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Ước lượng token ổn định, trung bình khoảng 4 ký tự cho một token."""
    # Đây là ước lượng để so sánh tải prompt, không thay bộ đếm token của LLM.
    text = (text or "").strip()
    # Cộng 3 trước phép chia để làm tròn lên; chuỗi rỗng luôn có 0 token.
    return (len(text) + 3) // 4 if text else 0


@dataclass
class UserProfileStore:
    """Quản lý một file hồ sơ User.md riêng cho từng người dùng."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Thay ký tự không an toàn để ID không tạo đường dẫn ra ngoài root_dir.
        safe = re.sub(r"[^\w.-]+", "_", str(user_id).strip(), flags=re.UNICODE).strip("._")
        safe = safe or "user"
        return self.root_dir / f"{safe}.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        # Hồ sơ chưa tồn tại được xem như hồ sơ mới với tiêu đề mặc định.
        return path.read_text(encoding="utf-8") if path.is_file() else "# User Profile\n"

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        # Tạo thư mục cha trong lần ghi đầu tiên.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # Chỉ thay lần xuất hiện đầu tiên để tránh sửa nhầm nội dung khác.
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Read the structured facts written by ``upsert_fact``."""
        # Đọc các dòng Markdown theo định dạng "- key: value".
        result: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = re.match(r"^-\s+([^:]+):\s*(.*)$", line)
            if match:
                result[match.group(1).strip()] = match.group(2).strip()
        return result

    def upsert_fact(self, user_id: str, key: str, value: str) -> None:
        # Gán theo key sẽ cập nhật fact cũ hoặc thêm fact mới.
        facts = self.facts(user_id)
        facts[key] = value.strip()
        body = "\n".join(f"- {name}: {fact}" for name, fact in facts.items())
        self.write_text(user_id, "# User Profile\n\n" + body + ("\n" if body else ""))


def extract_profile_updates(message: str) -> dict[str, str]:
    """Student TODO: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    # Chuẩn hóa Unicode/khoảng trắng trước để các mẫu regex dễ khớp ổn định.
    text = normalize_text(message)
    if not text:
        return {}
    # A sentence containing a question is not reliable profile evidence.
    # Bỏ câu hỏi vì đó không phải bằng chứng đáng tin về thông tin người dùng.
    sentences = [s for s in split_sentences(text) if "?" not in s and not re.search(r"\b(ai|liệu|phải chăng)\b", s, re.I)]
    if not sentences:
        return {}
    result: dict[str, str] = {}

    def value_after(patterns: tuple[str, ...], sentence: str) -> str | None:
        # Thử lần lượt các cách diễn đạt; bỏ câu giả định, câu đùa và giá trị rỗng.
        for pattern in patterns:
            match = re.search(pattern, sentence, re.I)
            if match:
                value = match.group(1).strip(" .,!;:")
                # Ignore explicitly hypothetical, joking, or temporary details.
                if value and not re.search(r"\b(đùa|nói đùa|giả sử|ví dụ|chỉ đi họp|đi họp)\b", sentence, re.I):
                    return value
        return None

    # Các mẫu cho cách nói phổ biến của từng trường trong PROFILE_FIELDS.
    patterns = {
        # Tránh coi cụm "của mình là ..." (ví dụ đồ uống yêu thích) thành tên.
        "name": (r"\b(?:tên mình là|mình tên là|tôi tên là|tên tôi là|tên mình|(?<!của )mình là)\s+([^,;.!?]+)",),
        "profession": (r"\b(?:hiện(?: tại)? mình làm|mình làm nghề|nghề nghiệp của mình là|tôi làm nghề|tôi hiện làm|mình hiện làm|giờ mình làm|bây giờ mình làm|đang làm)\s+([^,;.!?]+)",),
        "response_style": (r"\b(?:thích|muốn)\s+(?:bạn\s+)?(?:câu trả lời|trả lời|phản hồi)\s+((?:ngắn gọn|chi tiết|đơn giản|thân thiện|trang trọng|bằng tiếng Việt|bằng tiếng Anh)(?:\s+[^.!?]*)?)",),
        "interests": (r"\b(?:mình quan tâm đến|tôi quan tâm đến|mối quan tâm của mình là|mình thích tìm hiểu|mình đang học về|tôi đang học về)\s+(.+)",),
        "favorite_drink": (r"\b(?:đồ uống yêu thích của mình là|mình thích uống|mình thường uống|món uống yêu thích là)\s+(.+)",),
        "favorite_food": (r"\b(?:món ăn yêu thích của mình là|món yêu thích của mình là|mình thích ăn|món mình thích là)\s+(.+)",),
        "pet": (r"\b(?:mình có|tôi có)\s+(?:một\s+)?(con\s+(?:chó|mèo|thỏ|chim|cá)[^.!?]*|(?:chó|mèo|thỏ|chim|cá)[^.!?]*)",),
    }
    for sentence in sentences:
        # Chỉ nhận địa danh khi câu nói rõ việc sống/chuyển đến đó; tránh nhầm
        # địa điểm họp, công tác, du lịch thành nơi ở. Địa danh cuối dùng cho đính chính.
        locations = find_known_locations(sentence)
        if locations and re.search(r"\b(ở|sống tại|chuyển đến|dọn đến|đang sống)\b", sentence, re.I) and not re.search(r"\b(đi họp|công tác|du lịch|ghé thăm|đùa)\b", sentence, re.I):
            loc = locations[-1][0]
            if not re.search(r"\b(không còn ở|đã rời|trước đây ở)\s+" + re.escape(loc) + r"\b", sentence, re.I):
                result["location"] = loc
        for key, key_patterns in patterns.items():
            value = value_after(key_patterns, sentence)
            if value:
                # Không lưu câu phủ định như một fact khẳng định mới.
                if re.search(r"\b(không còn|không phải|đã bỏ|đã nghỉ)\b", sentence, re.I):
                    continue
                if key == "response_style":
                    result[key] = sentence.strip(" .")
                elif key == "name" and re.search(r"\b(lập trình viên|kỹ sư|bác sĩ|giáo viên|sinh viên|nhân viên|quản lý)\b", value, re.I):
                    # "Mình là kỹ sư" mô tả nghề nghiệp, không phải tên.
                    result["profession"] = value
                else:
                    result[key] = value
    return result


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Student TODO: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    if max_items <= 0:
        return ""
    # Giữ tối đa max_items tin nhắn cuối trong nhóm cần tóm tắt.
    selected = messages[-max_items:]
    lines = []
    for item in selected:
        role = str(item.get("role", "user")).capitalize()
        content = normalize_text(str(item.get("content", "")))
        if content:
            # Giới hạn độ dài mỗi dòng để summary thực sự nhỏ hơn lịch sử gốc.
            if len(content) > 320:
                content = content[:317].rstrip() + "..."
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Student TODO: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # Khởi tạo bộ nhớ riêng nếu đây là lần đầu thread được sử dụng.
        state = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})
        summary = str(state.get("summary", ""))
        # Chỉ nén khi summary cộng lịch sử hiện tại vượt ngưỡng cấu hình.
        if estimate_tokens(summary) + sum(estimate_tokens(str(m.get("content", ""))) for m in messages) <= self.threshold_tokens:
            return
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return
        # Tách tin nhắn cũ cần nén khỏi keep tin gần nhất cần giữ nguyên.
        old = messages[:-keep] if keep else messages[:]
        recent = messages[-keep:] if keep else []
        prior = [{"role": "system", "content": summary}] if summary else []
        # Gộp summary cũ với phần lịch sử cũ để không mất nội dung đã nén trước đó.
        new_summary = summarize_messages(prior + old, max_items=6)
        state["summary"] = new_summary
        state["messages"] = recent
        state["compactions"] = int(state.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        # Trả bản sao danh sách để bên gọi không sửa trực tiếp state nội bộ.
        state = self.state.get(thread_id)
        if state is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {"messages": list(state["messages"]), "summary": str(state["summary"]), "compactions": int(state["compactions"])}

    def compaction_count(self, thread_id: str) -> int:
        # Thread chưa có state thì số lần compact mặc định bằng 0.
        return int(self.state.get(thread_id, {}).get("compactions", 0))
