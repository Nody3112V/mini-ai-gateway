import numpy as np
from storage import get_all_cache_entries

# Ngưỡng quyết định 2 vector embedding có tương đồng không
DEFAULT_SIMILARITY_THRESHOLD = 0.88

# Tính độ tương đồng cosine giữa hai vector
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)

    norm_a = np.linalg.norm(a) # tính giá trị của vector a
    norm_b = np.linalg.norm(b) # tính giá trị của vector b
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))

# Tìm trong cache câu có độ tương đồng cao với embedding của câu hỏi người dùng
def lookup_cache(
    query_embedding: list[float],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict | None:
    entries = get_all_cache_entries()
    best_match = None
    best_score = -1.0

    for entry in entries:
        score = cosine_similarity(query_embedding, entry["embedding"])
        if score > best_score:
            best_score = score
            best_match = entry

    if best_match is not None and best_score >= threshold:
        return {
            "answer": best_match["answer"],
            "model": best_match["model"],
            "matched_prompt": best_match["prompt"],
            "similarity": round(best_score, 4),
        }

    return None