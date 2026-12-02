from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Tạo cấu hình test cô lập, compact nhanh và không phụ thuộc API key."""
    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user-1").startswith("# User Profile")

    path = store.write_text("user-1", "# User Profile\nTên: An\n")
    assert path.is_file()
    assert store.read_text("user-1") == "# User Profile\nTên: An\n"
    assert store.file_size("user-1") == path.stat().st_size

    assert store.edit_text("user-1", "Tên: An", "Tên: Bình")
    assert "Tên: Bình" in store.read_text("user-1")
    assert not store.edit_text("user-1", "không tồn tại", "thay thế")


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=30, keep_messages=2)
    for index in range(8):
        manager.append("thread-1", "user", f"Tin nhắn dài số {index}: " + "nội dung kiểm tra " * 12)

    context = manager.context("thread-1")
    assert manager.compaction_count("thread-1") > 0
    assert context["summary"]
    assert len(context["messages"]) <= 2
    assert manager.compaction_count("thread-2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config=config, force_offline=True)
    baseline = BaselineAgent(config=config, force_offline=True)

    advanced.reply("user-1", "training", "Mình tên là Minh Anh.")
    advanced.reply("user-1", "training", "Đồ uống yêu thích của mình là trà đào.")
    baseline.reply("user-1", "training", "Mình tên là Minh Anh.")
    baseline.reply("user-1", "training", "Đồ uống yêu thích của mình là trà đào.")

    question = "Mình tên gì và đồ uống yêu thích là gì?"
    advanced_answer = advanced.reply("user-1", "new-thread-advanced", question)["response"]
    baseline_answer = baseline.reply("user-1", "new-thread-baseline", question)["response"]

    assert "Minh Anh" in advanced_answer
    assert "trà đào" in advanced_answer
    assert "Minh Anh" not in baseline_answer
    assert "trà đào" not in baseline_answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config=config, force_offline=True)
    baseline = BaselineAgent(config=config, force_offline=True)
    user_id = "long-thread-user"

    for index in range(18):
        message = f"Chủ đề {index}: " + ("đây là phần nội dung dài để đo kích thước prompt. " * 12)
        advanced.reply(user_id, "advanced-long", message)
        baseline.reply(user_id, "baseline-long", message)

    assert advanced.compaction_count("advanced-long") > 0
    assert advanced.prompt_token_usage("advanced-long") < baseline.prompt_token_usage("baseline-long")


def test_profile_correction_and_noise(tmp_path: Path) -> None:
    agent = AdvancedAgent(config=make_config(tmp_path), force_offline=True)
    agent.reply("user-2", "thread-a", "Mình tên là An. Hiện mình ở Huế và đang làm MLOps engineer.")
    agent.reply(
        "user-2",
        "thread-a",
        "Mình chuyển đến Đà Nẵng. Hà Nội chỉ là nơi đi họp, còn product manager chỉ là câu đùa.",
    )

    facts = agent.profile_store.facts("user-2")
    assert facts.get("location") == "Đà Nẵng"
    assert facts.get("profession") == "MLOps engineer"
    assert facts.get("name") == "An"

