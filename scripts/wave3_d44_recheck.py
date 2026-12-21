"""De-confound Wave 3 GPU points perp_015 and par_040 onto the uniform 448x224x224, D=44, t*=200 grid."""
import json
from pathlib import Path
from campaign_config import REPORT_DIR
from gpu_lbm_solver import run_gpu_lbm_case

W3_GPU_STATUS = REPORT_DIR / "wave3_gpu_status.json"


def main():
    st = json.loads(W3_GPU_STATUS.read_text(encoding="utf-8"))
    runs = [
        ("perp_015", "w3_gpu_perp_015_d44", (0.0, 0.0, -0.15)),
        ("par_040",  "w3_gpu_par_040_d44",  (0.40, 0.0, 0.0)),
    ]
    for key, cname, om in runs:
        if st.get(key, {}).get("D_vox") == 44.0 and st.get(key, {}).get("t_star_end", 0) >= 199.0:
            print(f"[SKIP] {key} already on D=44, t*=200", flush=True)
            continue
        res = run_gpu_lbm_case(
            case_name=cname,
            Re=101450.0,
            nx=448,
            ny=224,
            nz=224,
            D_vox=44.0,
            U_lb=0.085,
            t_star_max=200.0,
            t_star_avg_start=40.0,
            omega_star=om,
            precision="fp32",
            save_snapshots=True,
            force_rerun=False,
        )
        # Preserve original D=38 record under audit archive key before replacing active key
        if st.get(key, {}).get("D_vox") == 38.0:
            st[f"{key}_d38_orig"] = st[key]
        st[key] = res
        W3_GPU_STATUS.write_text(json.dumps(st, indent=2), encoding="utf-8")
        print(f"[W3 D44 RECHECK OK] {key} -> Cd={res['Cd_mean']:.4f}, Cy={res['Cy_mean']:+.4f}, LF={res['low_freq_frac']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
