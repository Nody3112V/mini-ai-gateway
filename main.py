from fastapi import FastAPI
from pydantic import BaseModel, Field
from llm_client import generate_answer

app = FastAPI(title= "Mini AI Gateway")

# Quy định dữ liệu đầu vào của người dùng
class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Câu hỏi gửi tới AI")

# Quy định dữ liệu đầu ra 
class AskResponse(BaseModel):
    answer: str
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int

# Kiểm tra trạng thái của app
@app.get("/health")
def heath_check():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    result = generate_answer(request.prompt)
    return result