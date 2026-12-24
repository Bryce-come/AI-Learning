"""离线演示服务。默认只用固定响应，外部运行时必须显式注入。"""
from typing import Callable
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=256)

def local_client(client: httpx.Client, model: str):
    def generate(text: str):
        response = client.post("/api/chat", json={
            "model": model, "stream": False,
            "messages": [{"role": "user", "content": text}]}, timeout=5.)
        response.raise_for_status()
        return response.json()["message"]["content"]
    return generate

def create_app(generate: Callable[[str], str] | None):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"alive": True}

    @app.get("/ready")
    def ready():
        if generate is None:
            raise HTTPException(503, "generator_not_configured")
        return {"configured": True}

    @app.post("/ask")
    def ask(body: Request):
        if generate is None:
            raise HTTPException(503, "generator_not_configured")
        try:
            reply = generate(body.text)
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError
        except (httpx.TimeoutException, TimeoutError):
            reason = "timeout"
        except (httpx.HTTPError, ConnectionError):
            reason = "upstream_error"
        except (KeyError, ValueError, TypeError):
            reason = "bad_response"
        else:
            return {"ok": True, "reply": reply}
        return JSONResponse(status_code=504 if reason=="timeout" else 502,
                            content={"ok": False, "reply": None, "error": reason})
    return app

app = create_app(lambda _: "离线示例，未连接模型")
