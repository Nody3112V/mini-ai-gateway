from fastapi import FastAPI

app = FastAPI(title= "Mini AI Gateway")

@app.get("/health")
def heath_check():
    return {"status": "ok"}