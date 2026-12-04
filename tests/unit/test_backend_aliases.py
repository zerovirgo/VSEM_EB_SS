"""Unit tests for backend detection aliases and Colab notebook compatibility."""

from __future__ import annotations

import vsem_eb_ss
import vsem_eb_ss.core
import vsem_eb_ss.core.backend as backend_mod


def test_backend_aliases_exposed_across_namespaces() -> None:
    """Verify both canonical and notebook convenience backend symbols exist and agree."""
    for ns in (vsem_eb_ss, vsem_eb_ss.core, backend_mod):
        assert hasattr(ns, "select_backend")
        assert hasattr(ns, "detect_backend")
        assert hasattr(ns, "get_backend_info")
        assert hasattr(ns, "get_device_info")
        assert ns.detect_backend is ns.select_backend
        assert ns.get_device_info is ns.get_backend_info

    active = vsem_eb_ss.detect_backend("auto")
    info = vsem_eb_ss.get_device_info("auto")
    assert active in ("cpu", "cuda", "cudasim")
    assert info.active_backend == active
    assert info == vsem_eb_ss.get_backend_info("auto")
