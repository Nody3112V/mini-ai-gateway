import sqlite3
import json

# Bảng tính giá dựa trên số lượng token đầu vào và đầu ra của mô hình USD/mil_tokens
MODEL_PRICING_PER_1M = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
}

# Lưu toàn bộ dữ liệu vào 1 file
DB_PATH = "gateway.db"

# Kết nối đến cơ sở dữ liệu SQLite
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# Khởi tạo cơ sở dữ liệu và các bảng cần thiết
def init_db() -> None:
    with get_connection() as conn:
        # tạo bảng lưu thông tin câu hỏi của người dùng
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                model TEXT NOT NULL,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # tạo bảng lưu thông tin cache semantic
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                answer TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


# tính số tiền dựa trên số lượng token đầu vào và đầu ra của mô hình
def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model, {"input": 0.30, "output": 2.50})
    cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
    return round(cost, 8)

# thêm dòng dữ liệu vào bảng request_logs
def log_request(
    prompt: str,
    model: str,
    cache_hit: bool,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    estimated_cost_usd: float,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO request_logs
                (prompt, model, cache_hit, latency_ms, input_tokens, output_tokens, estimated_cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (prompt, model, int(cache_hit), latency_ms, input_tokens, output_tokens, estimated_cost_usd),
        )

# thống kê dữ liệu từ bảng
def get_stats() -> dict:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(cache_hit), 0) AS cache_hits,
                COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                COALESCE(SUM(estimated_cost_usd), 0) AS total_cost_usd
            FROM request_logs
            """
        ).fetchone()

    total = row["total_requests"]
    hits = row["cache_hits"]
    return {
        "total_requests": total,
        "cache_hits": hits,
        "cache_hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        "avg_latency_ms": round(row["avg_latency_ms"], 2),
        "total_cost_usd": round(row["total_cost_usd"], 8),
    }

# Hàm lưu một mục cache mới vào bảng semantic_cache
def save_cache_entry(prompt: str, embedding: list[float], answer: str, model: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO semantic_cache (prompt, embedding_json, answer, model)
            VALUES (?, ?, ?, ?)
            """,
            (prompt, json.dumps(embedding), answer, model),
        )

# Hàm lấy tất cả các mục cache từ bảng semantic_cache
def get_all_cache_entries() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT prompt, embedding_json, answer, model FROM semantic_cache"
        ).fetchall()

    return [
        {
            "prompt": row["prompt"],
            "embedding": json.loads(row["embedding_json"]),
            "answer": row["answer"],
            "model": row["model"],
        }
        for row in rows
    ]
