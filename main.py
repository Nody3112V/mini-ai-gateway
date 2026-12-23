import time
from urllib import request
from fastapi import FastAPI
from httpx2 import request
from pydantic import BaseModel, Field
from websockets import route
from llm_client import generate_with_fallback, get_embedding
from cache import lookup_cache
from storage import init_db, estimate_cost_usd, log_request, get_stats, save_cache_entry
from router import route_prompt

app = FastAPI(title= "Mini AI Gateway")
init_db()

# Quy định dữ liệu đầu vào của người dùng
class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Câu hỏi gửi tới AI")

# Quy định dữ liệu đầu ra 
class AskResponse(BaseModel):
    answer: str
    model: str
    cache_hit: bool
    similarity: float | None = None
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    routing_reason: str
    fallback_used: bool

# Kiểm tra trạng thái của app
@app.get("/health")
def heath_check():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    start_time = time.perf_counter()
    query_embedding = get_embedding(request.prompt) # chuyển câu hỏi của người dùng thành vector embedding

    cached = lookup_cache(query_embedding) # tìm trong cache xem có câu trả lời nào tương đồng với câu hỏi của người dùng không

    # nếu tìm thấy câu trả lời trong cache, trả về câu trả lời đó mà không gọi API của mô hình LLM
    if cached is not None:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        log_request(
            prompt=request.prompt,
            model=cached["model"],
            cache_hit=True,
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
        )
        return {
            "answer": cached["answer"],
            "model": cached["model"],
            "cache_hit": True,
            "similarity": cached["similarity"],
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "routing_reason": "cache_hit",
            "fallback_used": False,
        }

    # Nếu không tìm thấy trong cache, phân loại độ khó của prompt và chọn mô hình phù hợp để gọi API
    route = route_prompt(request.prompt)
    result = generate_with_fallback(request.prompt, primary_model=route["model"])

    # Tính chi phí dựa trên số lượng token đầu vào và đầu ra của mô hình
    cost = estimate_cost_usd(
        model=result["model"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
    )

    # Lưu câu hỏi, embedding, câu trả lời và mô hình vào cache để sử dụng cho các lần truy vấn sau
    save_cache_entry(
        prompt=request.prompt,
        embedding=query_embedding,
        answer=result["answer"],
        model=result["model"],
    )

    # Ghi lại thông tin truy vấn vào bảng request_logs
    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    log_request(
        prompt=request.prompt,
        model=result["model"],
        cache_hit=False,
        latency_ms=total_latency_ms,
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        estimated_cost_usd=cost,
    )
    return {
        "answer": result["answer"],
        "model": result["model"],
        "cache_hit": False,
        "similarity": None,
        "latency_ms": total_latency_ms,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "estimated_cost_usd": cost,
        "routing_reason": route["reason"],
        "fallback_used": result["fallback_used"],
    }


@app.get("/stats")
def stats():
    return get_stats()