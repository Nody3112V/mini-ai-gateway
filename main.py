from fastapi import FastAPI
from pydantic import BaseModel, Field
from llm_client import generate_answer
from storage import init_db, estimate_cost_usd, log_request, get_stats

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
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float

# Kiểm tra trạng thái của app
@app.get("/health")
def heath_check():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    result = generate_answer(request.prompt)
    cost = estimate_cost_usd(
        model=result["model"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
    )
    log_request(
        prompt=request.prompt,
        model=result["model"],
        cache_hit=False,
        latency_ms=result["latency_ms"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        estimated_cost_usd=cost,
    )
    return {
        **result,
        "cache_hit": False,
        "estimated_cost_usd": cost,
    }


@app.get("/stats")
def stats():
    return get_stats()