"""Live dashboard: a small FastAPI app that streams the pipeline over a WebSocket."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from src.pipeline import Pipeline

STATIC = Path(__file__).parent / "static"
HEARTBEAT_SECONDS = 15


def create_app(config: dict, pipeline: Pipeline | None = None, run_pipeline: bool = True) -> FastAPI:
    """
    Args:
        config: The parsed config.yaml.
        pipeline: Use an existing pipeline instead of building one (tests).
        run_pipeline: Start consuming the source when the app starts.
    """
    pipeline = pipeline or Pipeline(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(pipeline.run()) if run_pipeline else None
        yield
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    app = FastAPI(title="Anomaly Engine", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.webhook_received = 0

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        """Full snapshot: recent readings, alerts, thresholds and counters."""
        return pipeline.snapshot()

    @app.get("/api/alerts")
    async def alerts():
        return list(pipeline.dispatcher.alerts)

    @app.post("/api/webhook-demo")
    async def webhook_demo(request: Request):
        """Stand-in alert receiver so the default config works out of the box."""
        try:
            await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="Body must be JSON")
        app.state.webhook_received += 1
        return {"ok": True, "received": app.state.webhook_received}

    @app.websocket("/ws")
    async def stream(websocket: WebSocket):
        await websocket.accept()
        queue = pipeline.subscribe()
        try:
            # Stop if the pipeline dropped this client for falling behind; the page reconnects.
            while pipeline.is_subscribed(queue):
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    message = {"type": "status", **pipeline.stats()}   # also notices closed sockets
                await websocket.send_json(message)
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            pipeline.unsubscribe(queue)

    return app
