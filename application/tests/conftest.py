import pytest

from application.paths import EOMT_DIR


def eomt_available() -> bool:
    try:
        import timm  # noqa: F401
    except ImportError:
        return False
    return (EOMT_DIR / "models" / "eomt.py").exists()


needs_eomt = pytest.mark.skipif(not eomt_available(), reason="needs timm and the EoMT repository (EOMT_DIR)")
