SIMPLE_MODEL = "gemini-3.5-flash-lite"
COMPLEX_MODEL = "gemini-3.8-flash"

COMPLEX_KEYWORDS = (
    "so sánh",
    "phân tích",
    "kiến trúc",
    "tối ưu",
    "chứng minh",
    "viết code",
    "debug",
    "refactor",
    "thiết kế hệ thống",
    "trade-off",
    "compare",
    "analyze",
    "architecture",
    "optimize",
)

# Phân loại độ khó của prompt và chọn mô hình phù hợp
def route_prompt(prompt: str) -> dict:
    text = prompt.strip().lower()
    reasons = []

    # Kiểm tra độ dài của prompt để xác định độ khó
    if len(text) >= 180:
        reasons.append("long_prompt")

    # Có chứa các từ khóa phức tạp
    matched_keywords = [kw for kw in COMPLEX_KEYWORDS if kw in text]
    if matched_keywords:
        reasons.append(f"keywords:{','.join(matched_keywords[:2])}")

    # Có chứa nhiều câu hỏi hoặc code
    if "```" in text or text.count("?") >= 2:
        reasons.append("multi_part_or_code")

    if reasons:
        return {
            "difficulty": "complex",
            "model": COMPLEX_MODEL,
            "reason": "; ".join(reasons),
        }

    return {
        "difficulty": "simple",
        "model": SIMPLE_MODEL,
        "reason": "short_simple_query",
    }