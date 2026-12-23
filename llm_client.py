import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv() # 

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Hàm gọi API để tạo câu trả lời từ mô hình LLM
def generate_answer(prompt: str, model: str = "gemini-3.5-flash-lite") -> dict:
    start_time = time.perf_counter()

    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2) # thời gian mô hình phản hồi tính bằng mili giây
    usage = response.usage_metadata

    return {
        "answer": response.text or "",
        "model": model,
        "latency_ms": latency_ms,
        "input_tokens": usage.prompt_token_count if usage else 0,
        "output_tokens": usage.candidates_token_count if usage else 0,
    }

# Hàm gọi API để tạo embedding
def get_embedding(text: str, model: str = "gemini-embedding-001") -> list[float]:
    response = client.models.embed_content(
        model=model,
        contents=text,
    )
    return response.embeddings[0].values

# Chuyển sang model dự phòng nếu mô hình chính gặp lỗi
def generate_with_fallback(
    prompt: str,
    primary_model: str,
    fallback_model: str = "gemini-3.5-flash-lite",
) -> dict:
    try:
        result = generate_answer(prompt, model=primary_model)
        result["fallback_used"] = False
        return result
    except Exception:
        if primary_model == fallback_model:
            raise
        result = generate_answer(prompt, model=fallback_model)
        result["fallback_used"] = True
        return result