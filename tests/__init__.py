"""Unit and safety tests."""


def legacy_settings(*args, **kwargs):
    """Preserve the original 45-degree staged approach scenarios as regression tests."""
    from dataclasses import replace
    from core.config_loader import load_settings
    base = load_settings(*args, **kwargs)
    return replace(base, inspection=None, vision=replace(base.vision, camera_pitch_deg=45.0))
