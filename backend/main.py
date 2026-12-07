"""
MindCare AI — FastAPI Application Entry Point
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import auth, chat, data, dashboard, profile, screening
from backend.config import get_settings
from backend.database.database import Base, engine
from backend.database.migrate import run_migrations

settings = get_settings()


# ─── Startup / Shutdown ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create all tables on startup (idempotent — skips existing tables), then add
    # any columns introduced after a table was first created (idempotent).
    Base.metadata.create_all(bind=engine)
    run_migrations(engine)
    yield
    # Nothing to clean up for SQLite


# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MindCare AI",
    description="Backend API for the MindCare AI Mental Health Support Chatbot",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── API Routers ─────────────────────────────────────────────────────────────
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(screening.router)
app.include_router(dashboard.router)
app.include_router(data.router)
app.include_router(profile.router)

# ─── Serve Frontend ───────────────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    # Serve static assets (images, etc.)
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    _NO_CACHE_HEADERS = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    }

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "mindcare-frontend.html"), headers=_NO_CACHE_HEADERS)

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str, request: Request):
        """Serve the SPA for any non-API route."""
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        # Serve static files if they exist
        static_file = FRONTEND_DIR / full_path
        if static_file.is_file():
            return FileResponse(str(static_file), headers=_NO_CACHE_HEADERS)
        return FileResponse(str(FRONTEND_DIR / "mindcare-frontend.html"), headers=_NO_CACHE_HEADERS)


# ─── Global error handler ─────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    # Never expose internal stack traces to clients
    if settings.debug:
        import traceback
        print(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )
