import asyncio
import contextlib
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.v1.content import router as content_router
from backend.app.api.v1.errors import install_error_handlers
from backend.app.api.v1.library import router as library_router
from backend.app.api.v1.recitation import (
    get_recitation_service,
    get_sweep_interval_seconds,
    shutdown_recitation_service,
    sweep_periodically,
)
from backend.app.api.v1.recitation import router as recitation_router
from backend.app.api.v1.storage import (
    get_cleanup_interval_seconds,
    get_user_storage,
    purge_periodically,
)
from backend.app.api.v1.storage import router as storage_router
from backend.app.api.v1.study import router as study_router
from backend.app.core.config import get_settings
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_library import get_recitation_library
from ml.tracking.vocabulary import ProviderKind

settings = get_settings()


SWEEP_TASK_NAME = "recitation-session-sweep"
RETENTION_TASK_NAME = "storage-retention-cleanup"


def _announce_provider(provider: object) -> None:
    """Say plainly at startup which recogniser is live, so TEST MODE is never silent."""
    log = logging.getLogger("uvicorn.error")
    info = getattr(provider, "info", None)
    if info is None:
        log.warning(
            "Recognition: NONE configured. Start will answer 'no recognition provider'. "
            "Use scripts/start-backend.ps1 for real speech recognition."
        )
    elif info.kind is ProviderKind.SCRIPTED:
        log.warning(
            "Recognition: TEST MODE (scripted, not speech recognition), because "
            "RECITATION_PROVIDER=scripted. For real recognition clear it "
            "(Remove-Item Env:RECITATION_PROVIDER) or use scripts/start-backend.ps1."
        )
    else:
        log.info(
            "Recognition: REAL speech recognition, provider %s (%s), version %s.",
            info.provider_id,
            info.kind.value,
            info.version,
        )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # A7: validate provider selection at startup. A bad selection (unknown
    # provider, or the scripted provider outside development/test) raises here
    # and the server does not start; there is no fallback provider.
    service = get_recitation_service()
    _announce_provider(service.provider)
    # D-057: check the local recitation shards in the background (about 30 s once).
    if os.environ.get("RECITATION_LIBRARY_WARMUP") == "1":
        counts = {
            s.surah_number: s.ayah_count for s in get_quran_content_service().list_surahs().surahs
        }
        threading.Thread(
            target=get_recitation_library().warm_up, args=(counts,), daemon=True
        ).start()
    # A10: expire abandoned sessions on a timer so their resources are released.
    sweeper = asyncio.create_task(
        sweep_periodically(service, get_sweep_interval_seconds()), name=SWEEP_TASK_NAME
    )
    # A11 (D-038): delete saved data inactive for 90 days. No database needed to start.
    retention = asyncio.create_task(
        purge_periodically(get_user_storage(), get_cleanup_interval_seconds()),
        name=RETENTION_TASK_NAME,
    )
    try:
        yield
    finally:
        for task in (sweeper, retention):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        shutdown_recitation_service()  # in-memory sessions end with the process (A6)


app = FastAPI(title=settings["app"]["name"], version="0.1.0", lifespan=lifespan)
install_error_handlers(app)
app.include_router(content_router)
app.include_router(recitation_router)
app.include_router(storage_router)
app.include_router(library_router)
app.include_router(study_router)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "noor-al-mushaf"}
