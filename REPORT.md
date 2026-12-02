# Báo cáo Day 18: Memory Systems for AI Agent

## Thông tin sinh viên

- **Họ và tên:** Nguyễn Văn Cường
- **MSSV:** 2A202603750

## Cách chạy

Chạy benchmark offline từ thư mục gốc:

```bash
python src/benchmark.py
```

Chạy benchmark live sau khi cấu hình `LLM_PROVIDER` và thông tin xác thực tương ứng trong `.env`:

```bash
python src/benchmark.py --live
```

Chạy kiểm thử:

```bash
pytest src/test_agents.py -v
```

## Thiết kế hệ thống

- **BaselineAgent** giữ hội thoại trong từng `thread_id`. Khi benchmark hỏi recall bằng thread mới, agent không có hồ sơ cũ để tra cứu. Baseline không ghi `User.md` và không compact.
- **AdvancedAgent** trích xuất fact ổn định từ tin nhắn, lưu theo từng người dùng trong `User.md`, và giữ lịch sử theo thread bằng `CompactMemoryManager`. Khi vượt ngưỡng, các tin cũ được đưa vào summary; các tin nhắn gần nhất vẫn được giữ nguyên. Câu hỏi recall ở thread mới có thể tra hồ sơ dài hạn.
- **Live mode** gọi model qua LangChain. `InMemorySaver` của LangGraph giữ trạng thái hội thoại trong bộ nhớ của tiến trình; Advanced đưa hồ sơ và summary vào ngữ cảnh model.
- **Agent tokens only** trong benchmark là ước lượng token từ nội dung user và câu trả lời, cộng trên các lượt trong hội thoại và recall.
- **Heuristic response quality** được tính bằng `5 × recall_points`: đủ fact = 5 điểm, có một phần = 2.5 điểm, không có fact = 0 điểm. Đây là chỉ số heuristic dựa trên `expected_contains`, không phải đánh giá ngữ nghĩa độc lập.

## Kết quả benchmark live

### Standard Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 9,250 | 53,215 | 0.11 | 0.54/5 | 0 | 0 |
| Advanced | 7,136 | 74,811 | 0.21 | 1.07/5 | 112 | 7 |

### Long-Context Stress Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 6,429 | 55,878 | 0.00 | 0.00/5 | 0 | 0 |
| Advanced | 4,977 | 72,208 | 0.67 | 3.33/5 | 320 | 28 |

## Phân tích trade-off

### Recall và chất lượng phản hồi

Advanced đạt recall cao hơn Baseline ở cả hai bộ dữ liệu. Ở Standard Benchmark, điểm tăng từ 0.11 lên 0.21; ở stress benchmark, từ 0.00 lên 0.67. `User.md` cho phép Advanced truy xuất fact đã lưu khi chuyển sang thread mới, trong khi Baseline chỉ có lịch sử của thread hiện tại. Chênh lệch lớn hơn ở stress benchmark cho thấy persistent memory có ích khi hội thoại dài và recall hỏi lại sau đó.

Theo công thức heuristic đang dùng, response quality tăng tương ứng từ 0.54 lên 1.07 ở Standard và từ 0.00 lên 3.33 ở stress benchmark. Vì điểm này được suy ra trực tiếp từ recall, nó không phải phép đo riêng về độ tự nhiên hay tính hữu ích của câu trả lời.

### Chi phí token

Advanced dùng ít **Agent tokens only** hơn Baseline trong cả hai bộ dữ liệu: 7,136 so với 9,250 ở Standard và 4,977 so với 6,429 ở stress benchmark. Tuy nhiên, **Prompt tokens processed** của Advanced lại cao hơn: 74,811 so với 53,215 ở Standard và 72,208 so với 55,878 ở stress benchmark.

Advanced mang thêm `User.md` và summary vào prompt. Ở live mode, LangGraph checkpointer cũng giữ lịch sử các lượt trước; summary được thêm vào ngữ cảnh nhưng chưa thay thế phần lịch sử cũ trong checkpointer. Vì vậy compact tạo ra 7 lần và 28 lần compaction nhưng chưa làm tổng prompt tokens giảm trong kết quả này. Đây là giới hạn thể hiện trực tiếp qua số liệu, đặc biệt ở stress benchmark.

Agent tokens only thấp hơn ở Advanced chủ yếu phản ánh câu trả lời live ngắn hơn trong lần chạy này; chỉ số không tính context được gửi tới model. Vì benchmark live có tính ngẫu nhiên theo phản hồi model, kết quả có thể thay đổi giữa các lần chạy.

### Tăng trưởng và rủi ro của hồ sơ

`User.md` tăng 112 bytes ở Standard và 320 bytes ở stress benchmark. File nhỏ giúp giữ fact qua thread, nhưng cập nhật liên tục có thể làm hồ sơ phình lên. Trích xuất sai có thể lưu nhầm fact, còn đính chính không được xử lý đúng có thể để lại thông tin cũ hoặc ghi đè thông tin đúng. Cần giới hạn fact được lưu, kiểm tra confidence và xử lý xung đột rõ ràng khi mở rộng hệ thống.

### Kết luận

Trong lần benchmark live này, Advanced cải thiện recall rõ nhất ở hội thoại dài và trả lời với ít agent tokens hơn. Đổi lại, nó dùng nhiều prompt tokens hơn Baseline. Số compaction hiện tại chưa đồng nghĩa với giảm prompt trong live mode vì lịch sử đầy đủ vẫn được checkpointer giữ lại; đây là điểm cần khắc phục nếu mục tiêu tiếp theo là giảm chi phí prompt ở stress benchmark.
