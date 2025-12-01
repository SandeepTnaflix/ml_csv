"""
TNA Intelligence Core - API Layer
=================================

FastAPI-based REST API for the TNA Intelligence Core.
"""

from api.main import app, create_app

__all__ = ["app", "create_app"]
