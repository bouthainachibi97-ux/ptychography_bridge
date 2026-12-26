import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2
from scipy.ndimage import gaussian_filter, shift

try:
    from skimage.registration import phase_cross_correlation
    from skimage.transform import iradon, radon
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def make_synthetic_3d_phase(size: int = 64, seed: int = 42) -> np.ndarray:
    """بناء حجم طوري ثلاثي الأبعاد افتراضي (طبقات + نوى طورية) كجسر اختبار."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size].astype(np.float64)

    vol = np.zeros((size, size, size), dtype=np.float64)
    # طبقتان أفقيتان تحاكيان بنية طبقية / 2D-layered testbed
    for z0, amp in [(size * 0.36, 0.45), (size * 0.64, 0.35)]:
        vol += amp * np.exp(-0.5 * ((zz - z0) / 2.2) ** 2)

    # نوى محلية في 3D لاختبار أثر الوتد المفقود (missing wedge)
    blobs = [
        (0.45, 0.42, 0.50, 5.0, 0.85),
        (0.58, 0.60, 0.48, 4.5, -0.55),
        (0.50, 0.52, 0.62, 4.0, 0.65),
    ]
    for rz, ry, rx, rad, val in blobs:
        r2 = (xx - size * rx) ** 2 + (yy - size * ry) ** 2 + (zz - size * rz) ** 2
        vol += val * np.exp(-0.5 * r2 / (rad ** 2))

    vol += rng.normal(0.0, 0.015, size=vol.shape)
    return gaussian_filter(vol, sigma=0.7)


def make_probe(probe_size: int = 24, defocus_sigma: float = 4.5, phase_gain: float = 0.35) -> np.ndarray:
    yy, xx = np.mgrid[0:probe_size, 0:probe_size].astype(np.float64)
    c = (probe_size - 1) / 2.0
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    amp = np.exp(-0.5 * r2 / (defocus_sigma ** 2))
    phase = phase_gain * r2 / (defocus_sigma ** 2)
    probe = amp * np.exp(1j * phase)
    norm = np.sqrt(np.sum(np.abs(probe) ** 2))
    return probe / max(norm, 1e-12)


def simulate_poisson_diffraction(
    obj: np.ndarray,
    probe: np.ndarray,
    positions,
    photons: float,
    readout_sigma: float,
    rng: np.random.Generator,
):
    ph, pw = probe.shape
    amps = []
    for y, x in positions:
        patch = obj[y : y + ph, x : x + pw]
        exit_wave = patch * probe
        intensity = np.abs(fft2(exit_wave)) ** 2
        scale = photons / max(np.sum(intensity), 1e-12)
        noisy_counts = rng.poisson(intensity * scale).astype(np.float64)
        if readout_sigma > 0:
            noisy_counts = np.maximum(0.0, noisy_counts + rng.normal(0.0, readout_sigma, size=noisy_counts.shape))
        amps.append(np.sqrt(noisy_counts / scale))
    return amps


def epie_2d(
    amps,
    positions,
    obj_shape,
    probe_init: np.ndarray,
    iterations: int = 35,
    alpha: float = 0.8,
    probe_update_start_iter: int = 5,
    beta_probe: float = 0.15,
):
    obj = np.ones(obj_shape, dtype=np.complex128)
    probe = probe_init.copy().astype(np.complex128)
    ph, pw = probe.shape
    eps = 1e-12
    fourier_errors = []

    for it in range(iterations):
        sq_err_num = 0.0
        sq_err_den = 0.0
        for (y, x), target_amp in zip(positions, amps):
            patch = obj[y : y + ph, x : x + pw]
            psi = patch * probe
            Psi = fft2(psi)
            mag = np.abs(Psi)

            sq_err_num += np.sum((mag - target_amp) ** 2)
            sq_err_den += np.sum(target_amp ** 2) + eps

            Psi_c = target_amp * np.exp(1j * np.angle(Psi))
            psi_c = ifft2(Psi_c)
            dpsi = psi_c - psi

            p_max = np.max(np.abs(probe) ** 2) + eps
            obj[y : y + ph, x : x + pw] = patch + alpha * (np.conj(probe) / p_max) * dpsi

            if it >= probe_update_start_iter:
                o_max = np.max(np.abs(patch) ** 2) + eps
                probe = probe + beta_probe * (np.conj(patch) / o_max) * dpsi

        fourier_errors.append(float(np.sqrt(sq_err_num / sq_err_den)))

    return obj, probe, fourier_errors


def align_phase_to_reference(rec: np.ndarray, ref_phase: np.ndarray) -> np.ndarray:
    """إزالة الانزياح العام للطور (global phase offset) مع الحفاظ على التدرج النسبي."""
    rec_phase = np.angle(rec)
    diff = np.angle(np.exp(1j * (rec_phase - ref_phase)))
    offset = np.angle(np.mean(np.exp(1j * diff)))
    return np.angle(np.exp(1j * (rec_phase - offset)))


def sinogram_from_slice(slice_2d: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    if HAS_SKIMAGE:
        return radon(slice_2d, theta=angles_deg, circle=True)
    # بديل احتياطي بسيط في حال عدم توفر scikit-image
    from scipy.ndimage import rotate
    cols = []
    for deg in angles_deg:
        rot = rotate(slice_2d, angle=deg, reshape=False, order=1)
        cols.append(rot.sum(axis=0))
    return np.column_stack(cols)


def reconstruct_slice_from_sinogram(sino: np.ndarray, angles_deg: np.ndarray, size: int) -> np.ndarray:
    if HAS_SKIMAGE:
        return iradon(sino, theta=angles_deg, output_size=size, filter_name="ramp", circle=True)
    from scipy.ndimage import rotate
    rec = np.zeros((size, size), dtype=np.float64)
    n = len(angles_deg)
    for i, deg in enumerate(angles_deg):
        slab = np.repeat(sino[:, i : i + 1].T, size, axis=0)
        rec += rotate(slab, angle=-deg, reshape=False, order=1) / max(n, 1)
    return rec


def register_projections_2d(projs: np.ndarray) -> np.ndarray:
    """محاذاة فرعية للبكسل بين الإسقاطات المتجاورة لتقليل انزياح الزوايا."""
    if not HAS_SKIMAGE or len(projs) <= 1:
        return projs
    aligned = projs.copy()
    mid = len(projs) // 2
    for i in range(mid - 1, -1, -1):
        shift_vec, _, _ = phase_cross_correlation(aligned[i + 1], aligned[i], upsample_factor=10)
        aligned[i] = shift(aligned[i], shift=shift_vec, mode="nearest")
    for i in range(mid + 1, len(projs)):
        shift_vec, _, _ = phase_cross_correlation(aligned[i - 1], aligned[i], upsample_factor=10)
        aligned[i] = shift(aligned[i], shift=shift_vec, mode="nearest")
    return aligned


def build_tilt_projections_3d(vol_3d: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """توليد سلسلة إسقاطات (y, x) لكل زاوية إمالة عبر تطبيق Radon على كل مقطع z."""
    depth, height, width = vol_3d.shape
    n_angles = len(angles_deg)
    # نأخذ إسقاطاً واحداً مدمجاً لكل زاوية عبر تكديس مقاطع z كقناة عرضية مبسطة
    projs = np.zeros((n_angles, depth, width), dtype=np.float64)
    for y in range(height):
        sino = sinogram_from_slice(vol_3d[:, y, :], angles_deg)  # (depth, n_angles)
        for a_idx in range(n_angles):
            projs[a_idx, :, :] += sino[:, a_idx : a_idx + 1] / height
    return projs


def reconstruct_3d_from_projections(projs: np.ndarray, angles_deg: np.ndarray, size: int) -> np.ndarray:
    """إعادة بناء 3D مبسطة من سلسلة الإسقاطات عبر iradon لكل صف y."""
    vol_rec = np.zeros((size, size, size), dtype=np.float64)
    for y in range(size):
        sino_y = np.column_stack([projs[a_idx, y, :] for a_idx in range(len(angles_deg))])
        vol_rec[:, y, :] = reconstruct_slice_from_sinogram(sino_y, angles_deg, size)
    return vol_rec


def run_experiment(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    size = args.size
    probe_size = args.probe_size
    coords = np.arange(0, size - probe_size + 1, args.step)
    assert len(coords) > 0, "Check size, probe_size, and step."
    positions = [(y, x) for y in coords for x in coords]

    probe_true = make_probe(probe_size=probe_size, defocus_sigma=4.5, phase_gain=0.35)
    probe_guess = make_probe(probe_size=probe_size, defocus_sigma=5.0, phase_gain=0.25)

    scenarios = [
        ("wide_tilt", np.linspace(-60, 60, args.n_wide)),
        ("missing_wedge", np.linspace(-35, 35, args.n_wedge)),
    ]

    seeds = [int(s) for s in args.seeds.split(",")]
    metrics_summary = {}
    csv_rows = []
    last_fig_data = []

    for name, angles in scenarios:
        seed_proj_rmse = []
        seed_vol_rmse = []
        seed_oracle_rmse = []
        seed_fourier_final = []

        for seed in seeds:
            rng = np.random.default_rng(seed)
            vol_true = make_synthetic_3d_phase(size=size, seed=seed)

            true_projs = build_tilt_projections_3d(vol_true, angles)
            # تضييق النطاق الطوري لتمثيل عينة رقيقة/شبه خطية في هذا الجسر الأولي
            scale_factor = 0.65 / max(float(np.max(np.abs(true_projs))), 1e-6)
            true_projs_scaled = true_projs * scale_factor
            vol_true_scaled = vol_true * scale_factor

            epie_projs = []
            fourier_finals = []
            for proj in true_projs_scaled:
                obj_complex = np.exp(1j * proj)
                amps = simulate_poisson_diffraction(
                    obj_complex, probe_true, positions, args.photons, args.readout_sigma, rng
                )
                rec_obj, _, f_errs = epie_2d(
                    amps,
                    positions,
                    (size, size),
                    probe_guess,
                    iterations=args.iterations,
                    probe_update_start_iter=args.probe_start_iter,
                )
                aligned_phase = align_phase_to_reference(rec_obj, proj)
                epie_projs.append(aligned_phase)
                fourier_finals.append(f_errs[-1])

            epie_projs = register_projections_2d(np.asarray(epie_projs))

            vol_oracle = reconstruct_3d_from_projections(true_projs_scaled, angles, size)
            vol_epie = reconstruct_3d_from_projections(epie_projs, angles, size)

            # معايرة خطية بسيطة لتقليل أثر التدريج قبل حساب RMSE
            slope, intercept = np.polyfit(vol_epie.ravel(), vol_oracle.ravel(), 1)
            vol_epie_cal = slope * vol_epie + intercept

            proj_rmse = float(np.sqrt(np.mean((epie_projs - true_projs_scaled) ** 2)))
            oracle_rmse = float(np.sqrt(np.mean((vol_oracle - vol_true_scaled) ** 2)))
            vol_rmse = float(np.sqrt(np.mean((vol_epie_cal - vol_true_scaled) ** 2)))

            seed_proj_rmse.append(proj_rmse)
            seed_oracle_rmse.append(oracle_rmse)
            seed_vol_rmse.append(vol_rmse)
            seed_fourier_final.append(float(np.mean(fourier_finals)))

            if seed == seeds[0]:
                last_fig_data.append((name, angles, vol_true_scaled, vol_oracle, vol_epie_cal, vol_rmse, oracle_rmse))

        stats = {
            "n_tilts": int(len(angles)),
            "proj_phase_rmse_mean": float(np.mean(seed_proj_rmse)),
            "proj_phase_rmse_std": float(np.std(seed_proj_rmse)),
            "oracle_3d_rmse_mean": float(np.mean(seed_oracle_rmse)),
            "oracle_3d_rmse_std": float(np.std(seed_oracle_rmse)),
            "epie_3d_rmse_mean": float(np.mean(seed_vol_rmse)),
            "epie_3d_rmse_std": float(np.std(seed_vol_rmse)),
            "fourier_rmse_mean": float(np.mean(seed_fourier_final)),
        }
        metrics_summary[name] = stats
        csv_rows.append([
            name,
            stats["n_tilts"],
            f"{stats['proj_phase_rmse_mean']:.5f}",
            f"{stats['proj_phase_rmse_std']:.5f}",
            f"{stats['oracle_3d_rmse_mean']:.5f}",
            f"{stats['epie_3d_rmse_mean']:.5f}",
            f"{stats['epie_3d_rmse_std']:.5f}",
            f"{stats['fourier_rmse_mean']:.5f}",
        ])

    # حفظ CSV و JSON
    csv_path = out_dir / "tilt_ptychography_bridge_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario",
            "n_tilts",
            "proj_phase_rmse_mean",
            "proj_phase_rmse_std",
            "oracle_3d_rmse_mean",
            "epie_3d_rmse_mean",
            "epie_3d_rmse_std",
            "fourier_rmse_mean",
        ])
        writer.writerows(csv_rows)

    json_path = out_dir / "tilt_ptychography_bridge_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "has_skimage": HAS_SKIMAGE,
                "results": metrics_summary,
            },
            f,
            indent=2,
        )

    # رسم المقارنة
    fig, axes = plt.subplots(len(last_fig_data), 3, figsize=(13, 8.2), constrained_layout=True)
    mid = size // 2
    for row_idx, (name, angles, vol_true, vol_oracle, vol_epie, vol_rmse, oracle_rmse) in enumerate(last_fig_data):
        vmin = float(np.percentile(vol_true[mid], 2))
        vmax = float(np.percentile(vol_true[mid], 98))

        im0 = axes[row_idx, 0].imshow(vol_true[mid], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[row_idx, 0].set_title(f"{name} ({len(angles)} tilts)\nTrue 3D Slice (y={mid})", parse_math=False)
        fig.colorbar(im0, ax=axes[row_idx, 0], fraction=0.046, pad=0.04)

        im1 = axes[row_idx, 1].imshow(vol_oracle[mid], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[row_idx, 1].set_title(f"Oracle FBP\nRMSE={oracle_rmse:.3f} rad", parse_math=False)
        fig.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046, pad=0.04)

        im2 = axes[row_idx, 2].imshow(vol_epie[mid], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[row_idx, 2].set_title(f"ePIE + FBP (aligned)\nRMSE={vol_rmse:.3f} rad", parse_math=False)
        fig.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)

        for ax in axes[row_idx]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig_path = out_dir / "tilt_ptychography_bridge.png"
    plt.savefig(fig_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved results to {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D ePIE to 3D tilt-series bridge prototype.")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--probe-size", type=int, default=24)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--photons", type=float, default=5e4)
    parser.add_argument("--readout-sigma", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--probe-start-iter", type=int, default=5)
    parser.add_argument("--n-wide", type=int, default=25)
    parser.add_argument("--n-wedge", type=int, default=15)
    parser.add_argument("--seeds", type=str, default="42,123,2026")
    parser.add_argument("--out-dir", type=str, default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
