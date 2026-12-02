from __future__ import annotations

import json
import argparse
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens
from vi_text import normalize_text


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc và kiểm tra sơ bộ danh sách hội thoại benchmark từ JSON."""
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Benchmark data phải là JSON array: {path}")
    for index, conversation in enumerate(payload):
        if not isinstance(conversation, dict) or not isinstance(conversation.get("turns", []), list):
            raise ValueError(f"Hội thoại thứ {index + 1} không có cấu trúc hợp lệ trong {path}")
    return payload


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm 1 khi đủ fact, 0.5 khi có một phần, 0 khi không có fact nào."""
    if not expected:
        return 0.0
    normalized_answer = normalize_text(answer).casefold()
    matched = sum(
        1 for fact in expected
        if normalize_text(str(fact)).casefold() in normalized_answer
    )
    if matched == len(expected):
        return 1.0
    return 0.5 if matched else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic chất lượng offline: 5 điểm khi recall đủ, 2.5 một phần, 0 nếu trượt."""
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Student TODO: evaluate one agent over many conversations.

    Pseudocode:
    1. Feed all turns to the agent.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Ask recall questions in a fresh thread.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = {str(item.get("user_id", "default")) for item in conversations}
    initial_memory = sum(agent.memory_file_size(user_id) for user_id in users)
    thread_ids: set[str] = set()
    expected_scores: list[float] = []
    quality_scores: list[float] = []
    agent_tokens_only = 0

    # Nạp toàn bộ hội thoại gốc. Mỗi record có thread riêng để user_id dùng
    # chung vẫn không làm rò rỉ short-term memory giữa các cuộc hội thoại.
    for conversation in conversations:
        user_id = str(conversation.get("user_id", "default"))
        conversation_id = str(conversation.get("id", len(thread_ids)))
        training_thread = f"benchmark:{agent_name}:{conversation_id}:training"
        thread_ids.add(training_thread)
        for message in conversation.get("turns", []):
            message = str(message)
            result = agent.reply(user_id, training_thread, message)
            answer = str(result.get("response", ""))
            # Agent tokens only = token của nội dung trao đổi, không tính context.
            agent_tokens_only += estimate_tokens(message) + estimate_tokens(answer)

        # Mỗi recall question có thread mới; Advanced chỉ trả lời được nhờ User.md.
        for question_index, recall in enumerate(conversation.get("recall_questions", [])):
            question = str(recall.get("question", ""))
            expected = [str(value) for value in recall.get("expected_contains", [])]
            recall_thread = f"benchmark:{agent_name}:{conversation_id}:recall:{question_index}"
            thread_ids.add(recall_thread)
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            agent_tokens_only += estimate_tokens(question) + estimate_tokens(answer)
            expected_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    prompt_tokens = sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids)
    compactions = sum(agent.compaction_count(thread_id) for thread_id in thread_ids)
    final_memory = sum(agent.memory_file_size(user_id) for user_id in users)
    recall_score = sum(expected_scores) / len(expected_scores) if expected_scores else 0.0
    quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens,
        recall_score=recall_score,
        response_quality=quality,
        memory_growth_bytes=max(0, final_memory - initial_memory),
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng các kết quả thành bảng Markdown có đủ sáu chỉ số bắt buộc."""
    headers = (
        "Agent", "Agent tokens only", "Prompt tokens processed",
        "Cross-session recall", "Response quality", "Memory growth (bytes)", "Compactions",
    )
    data = [
        (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}/5",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        for row in rows
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in data)) if data else len(headers[i]) for i in range(len(headers))]
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    separator = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    rows_text = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in data]
    return "\n".join([header_line, separator, *rows_text])


def main() -> None:
    """Student TODO: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `data/conversations.json`
    - Long-context stress benchmark from `data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    parser = argparse.ArgumentParser(description="So sánh Baseline và Advanced agents.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Gọi LLM thật; cần cấu hình LLM_PROVIDER và credentials trong .env.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    config = load_config(root)
    if args.live and not config.live_mode:
        raise SystemExit(
            "Live mode chưa được bật. Hãy đặt LLM_PROVIDER và thông tin xác thực phù hợp trong .env."
        )
    suites = (
        ("Standard Benchmark", config.data_dir / "conversations.json"),
        ("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json"),
    )
    for title, path in suites:
        conversations = load_conversations(path)
        # Mỗi suite/agent dùng state_dir mới để kết quả không phụ thuộc lần chạy trước.
        with tempfile.TemporaryDirectory(prefix="memory-benchmark-") as temp_dir:
            temp_root = Path(temp_dir)
            rows = []
            for agent_name, agent_type in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                agent_config = replace(
                    config,
                    state_dir=temp_root / agent_name.lower(),
                    live_mode=args.live,
                )
                agent_config.state_dir.mkdir(parents=True, exist_ok=True)
                agent = agent_type(config=agent_config, force_offline=not args.live)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, agent_config))
        print(f"\n## {title}\n")
        print(format_rows(rows))


if __name__ == "__main__":
    main()
