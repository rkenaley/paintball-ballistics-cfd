"""Batch renderer for Wave 2 & Wave 3 TRUE 1:1 dual-plane cinema H.264 MP4 movies."""
from pathlib import Path
from campaign_config import VIDEOS_DIR
from render_vortex_movie import run_and_render_cinema_vortex_movie

JOBS = [
    ("w3_gpu_perp_015", "01_transverse_spin_lock_o015.mp4"),
    ("w3_gpu_par_040", "02_longitudinal_helix_o040.mp4"),
    ("w2_gpu_composite_movie", "03_composite_paintballoid_ar103_seam.mp4"),
]

if __name__ == "__main__":
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    for case_name, mp4_name in JOBS:
        out_p = VIDEOS_DIR / mp4_name
        print(f"[RENDER] {case_name} -> {out_p}", flush=True)
        run_and_render_cinema_vortex_movie(
            case_name=case_name,
            out_mp4=out_p,
            fps=30,
            render_only=True,
        )
    print("[ALL WAVE 2/3 MOVIES DONE]", flush=True)
