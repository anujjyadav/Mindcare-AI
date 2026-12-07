"""
MindCare AI — Application Configuration
Reads settings from the .env file via pydantic-settings.
Phase 2 additions: ML model configuration, risk thresholds.
Phase 3 additions: LLM (Gemini) configuration, streaming, context window.
"""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── Database ─────────────────────────────────────────────────────────────
    database_url: str = "sqlite:///./mindcare.db"

    # ─── JWT / Security ───────────────────────────────────────────────────────
    secret_key: str = "change_this_to_a_long_random_secret_key"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 43200  # 30 days

    # ─── CORS ─────────────────────────────────────────────────────────────────
    allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # ─── App ──────────────────────────────────────────────────────────────────
    app_env: str = "development"
    debug: bool = True

    # ─── ML / Emotion Model ───────────────────────────────────────────────────
    production_emotion_model: str = "tfidf_svm"
    models_dir: str = "saved_models"
    max_input_length: int = 1000

    # ─── Risk Assessment Thresholds ───────────────────────────────────────────
    risk_moderate_threshold: float = 0.30
    risk_high_threshold: float = 0.55
    risk_critical_threshold: float = 0.75

    # ─── LLM / Gemini (Phase 3) ───────────────────────────────────────────────
    # API key for Google Gemini. Set in .env — never commit the real key.
    # Get your key at: https://aistudio.google.com/app/apikey
    gemini_api_key: str = ""

    # Gemini model identifier.
    # Recommended: gemini-3.5-flash (fast, smart, active on v1beta)
    # Automatic fallbacks: gemini-4-hydrogen, gemini-3.5-flash-lite, gemini-3.1-flash-lite
    # SDK: google-genai >= 2.33.0  (pip install -U google-genai)
    gemini_model_name: str = "gemini-3.5-flash"

    # Number of previous messages (user + assistant pairs) to include as
    # context when calling the LLM. Each pair ≈ 2 history entries.
    # Set to 0 to send only the current message (no memory).
    max_context_messages: int = 10

    # ─── Computed helpers ────────────────────────────────────────────────────
    @property
    def origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)

    @property
    def llm_available(self) -> bool:
        """True when a Gemini API key is configured."""
        return bool(self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
