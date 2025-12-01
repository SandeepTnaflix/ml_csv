"""Top-level package for the TNA Intelligence Core stack."""

from importlib import metadata


def get_version() -> str:
    """Return the installed package version or a development fallback."""
    try:
        return metadata.version('tna-intelligence-core')
    except metadata.PackageNotFoundError:
        return '0.1.0-dev'


__all__ = ['get_version']
