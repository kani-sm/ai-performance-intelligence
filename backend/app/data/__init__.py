"""Canonical data models, database session utilities, and domain schemas.

Importing ``app.data`` registers all ORM models on ``Base.metadata`` so metadata
inspection stays accurate without auto-creating database tables.
"""

from app.data import models  # noqa: F401
