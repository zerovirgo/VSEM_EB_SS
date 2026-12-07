"""Visualization and 3D/2D export package for VSEM_EB_SS.

Re-exports:
- Interactive Plotly WebGL 3D scene builder (:mod:`vsem_eb_ss.viz.scene3d`)
- 3D CAD/VTK/WebGL exporters (:mod:`vsem_eb_ss.viz.exporters`)
- Calibrated 2D SEM/EBI micrograph viewer & lossless TIFF/PNG export (:mod:`vsem_eb_ss.viz.image2d`)
"""

from __future__ import annotations

from vsem_eb_ss.viz.exporters import (
    SUPPORTED_EXPORT_FORMATS,
    export_geometry_meshes,
    export_geometry_per_volume,
    export_glb,
    export_html,
    export_obj,
    export_scene,
    export_stl,
    export_trajectories_vtp,
    export_vtp,
    write_vtp_polydata,
)
from vsem_eb_ss.viz.g10e_viewer import (
    G10eViewerBuilder,
    build_g10e_viewer_html,
    export_g10e_project_dir,
    serialize_g10e_case,
    serialize_sem_condition,
)
from vsem_eb_ss.viz.image2d import (
    LUT_COLORMAPS,
    ScaleBarSpec,
    compute_scale_bar,
    export_sem_png,
    export_sem_tiff16,
    format_sem_metadata,
    plot_multichannel_sem,
    plot_sem_image,
    save_figure,
    save_png,
    save_tiff16,
)
from vsem_eb_ss.viz.scene3d import (
    CATEGORY_COLORS,
    MATERIAL_COLORS,
    ROLE_STYLE,
    SPECIES_COLORS,
    Scene3DBuilder,
    build_3d_scene,
    build_scene3d,
    decimate_trajectory,
    export_scene_html,
    render_scene_html,
    resolve_volume_style,
)

__all__ = [
    "CATEGORY_COLORS",
    "G10eViewerBuilder",
    "LUT_COLORMAPS",
    "MATERIAL_COLORS",
    "ROLE_STYLE",
    "SPECIES_COLORS",
    "SUPPORTED_EXPORT_FORMATS",
    "ScaleBarSpec",
    "Scene3DBuilder",
    "build_3d_scene",
    "build_g10e_viewer_html",
    "build_scene3d",
    "compute_scale_bar",
    "decimate_trajectory",
    "export_g10e_project_dir",
    "export_geometry_meshes",
    "export_geometry_per_volume",
    "export_glb",
    "export_html",
    "export_obj",
    "export_scene",
    "export_scene_html",
    "export_sem_png",
    "export_sem_tiff16",
    "export_stl",
    "export_trajectories_vtp",
    "export_vtp",
    "format_sem_metadata",
    "plot_multichannel_sem",
    "plot_sem_image",
    "render_scene_html",
    "resolve_volume_style",
    "save_figure",
    "save_png",
    "save_tiff16",
    "serialize_g10e_case",
    "serialize_sem_condition",
    "write_vtp_polydata",
]
