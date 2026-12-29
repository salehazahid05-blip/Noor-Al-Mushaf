"""Database engine for A11 storage. Created lazily: the app starts without a database.

The URL (with its password) comes from ``database.url`` / ``DATABASE_URL`` and is
never logged; SQLAlchemy echo is off and errors are reported by type name only.
"""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings


def make_engine(url: str, connect_timeout_s: int = 3) -> Engine:
    if url.startswith("sqlite:"):
        from sqlalchemy import event

        from backend.app.db.models import Base

        engine = create_engine(url, hide_parameters=True, connect_args={"timeout": 8})

        @event.listens_for(engine, "connect")
        def configure(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.create_function("octet_length", 1, len, deterministic=True)

        Base.metadata.create_all(engine)
        return engine
    return create_engine(
        url,
        echo=False,
        hide_parameters=True,  # bound values never appear in exception text
        pool_pre_ping=True,
        connect_args={"connect_timeout": connect_timeout_s},
    )


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    timeout = int(settings.get("storage", {}).get("connect_timeout_seconds", 3))
    return make_engine(settings["database"]["url"], timeout)
