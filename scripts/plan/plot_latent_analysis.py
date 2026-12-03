"""Plot latent-analysis artifacts for a single-case evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

TOPK_COLOR = '#e8b26d'
TOPK_MEAN_COLOR = '#f6d2a2'


def add_covariance_ellipse(
    ax,
    mean_2d: np.ndarray,
    cov_2d: np.ndarray,
    *,
    n_std: float,
    color: str,
    linestyle: str,
    label: str | None = None,
):
    cov_2d = 0.5 * (cov_2d + cov_2d.T)
    eigvals, eigvecs = np.linalg.eigh(cov_2d)
    eigvals = np.clip(eigvals, 1e-8, None)

    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width = 2.0 * n_std * np.sqrt(eigvals[0])
    height = 2.0 * n_std * np.sqrt(eigvals[1])

    ellipse = Ellipse(
        xy=mean_2d,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        edgecolor=color,
        linestyle=linestyle,
        linewidth=2.0,
        alpha=0.9,
        label=label,
    )
    ax.add_patch(ellipse)

    return float(np.pi * (width / 2.0) * (height / 2.0))


def project_covariance_to_pca(pca: PCA, cov_latent: np.ndarray) -> np.ndarray:
    components = pca.components_  # (2, D)
    return components @ cov_latent @ components.T


def load_latent_analysis(input_dir: str | Path):
    input_dir = Path(input_dir)
    data = np.load(input_dir / 'single_case_data.npz')
    with (input_dir / 'single_case_summary.json').open() as f:
        summary = json.load(f)
    return input_dir, data, summary


def robust_panel_limits(
    cloud_2d: np.ndarray,
    fixed_points_2d: np.ndarray,
    *,
    low_q: float = 0.01,
    high_q: float = 0.99,
    pad_frac: float = 0.03,
) -> tuple[float, float, float, float]:
    x_low, x_high = np.quantile(cloud_2d[:, 0], [low_q, high_q])
    y_low, y_high = np.quantile(cloud_2d[:, 1], [low_q, high_q])

    if fixed_points_2d.size > 0:
        x_low = min(float(x_low), float(fixed_points_2d[:, 0].min()))
        x_high = max(float(x_high), float(fixed_points_2d[:, 0].max()))
        y_low = min(float(y_low), float(fixed_points_2d[:, 1].min()))
        y_high = max(float(y_high), float(fixed_points_2d[:, 1].max()))

    x_pad = pad_frac * max(x_high - x_low, 1e-6)
    y_pad = pad_frac * max(y_high - y_low, 1e-6)
    return (
        float(x_low - x_pad),
        float(x_high + x_pad),
        float(y_low - y_pad),
        float(y_high + y_pad),
    )


def plot_legacy(data, summary, output_path: Path):
    pred_cloud = (
        data['pred_all_final']
        if 'pred_all_final' in data.files
        else data['pred_topk_final']
    )
    z_t = data['z_t']  # (2, D)
    z_gt_final = (
        data['z_demo_final']
        if 'z_demo_final' in data.files
        else data['z_gt_final']
    )
    z_exec_final = (
        data['z_exec_final'] if 'z_exec_final' in data.files else None
    )
    target_t = data['target_t']  # (2,)

    fig, axes = plt.subplots(2, 1, figsize=(8, 10))
    axes = np.atleast_1d(axes)

    for row in range(pred_cloud.shape[0]):
        pred = pred_cloud[row]
        pred_flat = pred.reshape(-1, pred.shape[-1])
        z_cloud = pred_flat.mean(axis=0)

        pca_fit = np.concatenate(
            [pred_flat, z_t[row][None, :], z_gt_final[row][None, :]],
            axis=0,
        )
        pca = PCA(n_components=2)
        pca.fit(pca_fit)

        pred_2d = pca.transform(pred_flat)
        z_t_2d = pca.transform(z_t[row][None, :])[0]
        z_gt_2d = pca.transform(z_gt_final[row][None, :])[0]
        z_exec_2d = (
            pca.transform(z_exec_final[row][None, :])[0]
            if z_exec_final is not None
            else None
        )
        z_cloud_2d = pca.transform(z_cloud[None, :])[0]
        cov_latent = np.cov(pred_flat, rowvar=False)
        cov_2d = project_covariance_to_pca(pca, cov_latent)

        ax_cloud = axes[row]
        ax_cloud.scatter(
            pred_2d[:, 0],
            pred_2d[:, 1],
            s=18,
            alpha=0.45,
            label='Predicted 300x5'
            if 'pred_all_final' in data.files
            else 'Predicted 30x5',
        )
        ax_cloud.scatter(
            z_cloud_2d[0],
            z_cloud_2d[1],
            s=120,
            marker='X',
            label='pred_mean',
        )
        ax_cloud.scatter(
            z_t_2d[0],
            z_t_2d[1],
            s=80,
            marker='o',
            label='z_t',
        )
        ax_cloud.scatter(
            z_gt_2d[0],
            z_gt_2d[1],
            s=80,
            marker='*',
            label='z_goal',
        )
        if z_exec_2d is not None:
            ax_cloud.scatter(
                z_exec_2d[0],
                z_exec_2d[1],
                s=70,
                marker='P',
                label='z_exec',
            )
        area_1sigma = add_covariance_ellipse(
            ax_cloud,
            z_cloud_2d,
            cov_2d,
            n_std=1.0,
            color='tab:blue',
            linestyle='-',
            label='1σ ellipse',
        )
        add_covariance_ellipse(
            ax_cloud,
            z_cloud_2d,
            cov_2d,
            n_std=2.0,
            color='tab:blue',
            linestyle='--',
            label='2σ ellipse',
        )
        ax_cloud.set_title(
            f't={int(target_t[row])} cloud\n'
            f'cos={summary[row]["cos_align"]:.3f}, '
            f'dist={summary[row]["dist_gt"]:.3f}, '
            f'area1σ={area_1sigma:.2f}'
        )
        ax_cloud.legend(loc='best')

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_intuitive(
    data,
    summary,
    output_path: Path,
    *,
    show_second_exec: bool = False,
    share_limits: bool = False,
    topk_only: bool = False,
):
    pred_cloud = (
        data['pred_all_final']
        if 'pred_all_final' in data.files
        else data['pred_topk_final']
    )
    pred_topk_final = data['pred_topk_final']
    z_t = data['z_t']
    z_gt_final = (
        data['z_demo_final']
        if 'z_demo_final' in data.files
        else data['z_gt_final']
    )
    z_exec_final = (
        data['z_exec_final'] if 'z_exec_final' in data.files else None
    )
    target_t = data['target_t']

    fig, axes = plt.subplots(2, 1, figsize=(9, 10))
    axes = np.atleast_1d(axes)
    abs_limits = []

    pca_source = pred_topk_final if topk_only else pred_cloud
    shared_pca_fit = [
        pca_source[row].reshape(-1, pca_source.shape[-1])
        for row in range(pca_source.shape[0])
    ]
    shared_pca_fit.extend([z_t])
    shared_pca_fit.extend([z_gt_final])
    if z_exec_final is not None:
        shared_pca_fit.extend([z_exec_final])
    shared_pca_fit = np.concatenate(shared_pca_fit, axis=0)
    shared_pca = PCA(n_components=2)
    shared_pca.fit(shared_pca_fit)

    for row in range(pred_cloud.shape[0]):
        pred = pred_cloud[row]
        pred_flat = pred.reshape(-1, pred.shape[-1])
        pred_topk = pred_topk_final[row]
        pred_topk_flat = pred_topk.reshape(-1, pred_topk.shape[-1])
        z_cloud_topk = pred_topk_flat.mean(axis=0)
        z_t_label = 'z_0' if row == 0 else 'z_25'
        z_t_mean_topk_label = 'z_0_mean_topk' if row == 0 else 'z_25_mean_topk'

        pred_2d = shared_pca.transform(pred_flat)
        pred_topk_2d = shared_pca.transform(pred_topk_flat)
        z_t_2d = shared_pca.transform(z_t[row][None, :])[0]
        z_gt_2d = shared_pca.transform(z_gt_final[row][None, :])[0]
        z_exec_2d = (
            shared_pca.transform(z_exec_final[row][None, :])[0]
            if z_exec_final is not None
            else None
        )
        z_cloud_topk_2d = shared_pca.transform(z_cloud_topk[None, :])[0]
        cov_latent = np.cov(pred_topk_flat, rowvar=False)
        cov_2d = project_covariance_to_pca(shared_pca, cov_latent)

        ax_disp = axes[row]
        if not topk_only:
            ax_disp.scatter(
                pred_2d[:, 0],
                pred_2d[:, 1],
                s=16,
                alpha=0.22,
                color='tab:blue',
                label='Predicted 300x5'
                if 'pred_all_final' in data.files
                else 'Predicted 30x5',
            )
        ax_disp.scatter(
            pred_topk_2d[:, 0],
            pred_topk_2d[:, 1],
            s=22,
            alpha=0.6,
            color=TOPK_COLOR,
            label='Top-k 30x5',
        )
        area_1sigma = add_covariance_ellipse(
            ax_disp,
            z_cloud_topk_2d,
            cov_2d,
            n_std=1.0,
            color=TOPK_COLOR,
            linestyle='-',
            label='Top-k 1σ ellipse',
        )
        add_covariance_ellipse(
            ax_disp,
            z_cloud_topk_2d,
            cov_2d,
            n_std=2.0,
            color=TOPK_COLOR,
            linestyle='--',
            label='Top-k 2σ ellipse',
        )
        ax_disp.scatter(
            z_t_2d[0],
            z_t_2d[1],
            s=110,
            color='tab:green',
            marker='o',
            label=z_t_label,
        )
        ax_disp.scatter(
            z_cloud_topk_2d[0],
            z_cloud_topk_2d[1],
            s=120,
            color=TOPK_MEAN_COLOR,
            marker='D',
            label=z_t_mean_topk_label,
        )
        ax_disp.scatter(
            z_gt_2d[0],
            z_gt_2d[1],
            s=140,
            color='tab:red',
            marker='*',
            label='z_goal',
        )
        show_exec = z_exec_2d is not None and (row == 0 or show_second_exec)
        if show_exec:
            ax_disp.scatter(
                z_exec_2d[0],
                z_exec_2d[1],
                s=100,
                color='tab:purple',
                marker='P',
                label='z_exec',
            )
        ax_disp.annotate(
            '',
            xy=(z_cloud_topk_2d[0], z_cloud_topk_2d[1]),
            xytext=(z_t_2d[0], z_t_2d[1]),
            arrowprops=dict(arrowstyle='->', color=TOPK_COLOR, lw=2),
        )
        ax_disp.annotate(
            '',
            xy=(z_gt_2d[0], z_gt_2d[1]),
            xytext=(z_t_2d[0], z_t_2d[1]),
            arrowprops=dict(arrowstyle='->', color='tab:red', lw=2),
        )
        if show_exec:
            ax_disp.annotate(
                '',
                xy=(z_exec_2d[0], z_exec_2d[1]),
                xytext=(z_t_2d[0], z_t_2d[1]),
                arrowprops=dict(arrowstyle='->', color='tab:purple', lw=1.8),
            )
        ax_disp.axhline(0.0, color='0.85', lw=1)
        ax_disp.axvline(0.0, color='0.85', lw=1)
        ax_disp.set_aspect('auto')
        ax_disp.set_title(
            f't={int(target_t[row])} absolute PCA view\n'
            f'area1σ={area_1sigma:.2f}'
        )
        ax_disp.set_xlabel('Shared PCA axis 1')
        ax_disp.set_ylabel('Shared PCA axis 2')
        ax_disp.legend(loc='best')
        fixed_points = np.concatenate(
            [
                z_cloud_topk_2d[None, :],
                z_gt_2d[None, :],
                z_exec_2d[None, :] if show_exec else np.empty((0, 2)),
                z_t_2d[None, :],
            ],
            axis=0,
        )
        abs_limits.append(
            robust_panel_limits(
                pred_topk_2d if topk_only else pred_2d, fixed_points
            )
        )

    effective_share_limits = share_limits or topk_only

    if effective_share_limits:
        x_min = min(v[0] for v in abs_limits)
        x_max = max(v[1] for v in abs_limits)
        y_min = min(v[2] for v in abs_limits)
        y_max = max(v[3] for v in abs_limits)
        for row in range(axes.shape[0]):
            axes[row].set_xlim(x_min, x_max)
            axes[row].set_ylim(y_min, y_max)
    else:
        for row, (x_min, x_max, y_min, y_max) in enumerate(abs_limits):
            axes[row].set_xlim(x_min, x_max)
            axes[row].set_ylim(y_min, y_max)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_latent_analysis(
    input_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    style: str = 'intuitive',
    show_second_exec: bool = False,
    share_limits: bool = False,
    topk_only: bool = False,
):
    input_dir = Path(input_dir)
    output_path = (
        Path(output_path)
        if output_path is not None
        else input_dir / 'single_case_compare.png'
    )
    _, data, summary = load_latent_analysis(input_dir)
    if style == 'legacy':
        plot_legacy(data, summary, output_path)
    else:
        plot_intuitive(
            data,
            summary,
            output_path,
            show_second_exec=show_second_exec,
            share_limits=share_limits,
            topk_only=topk_only,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--output_path', type=Path, default=None)
    parser.add_argument(
        '--style',
        choices=['intuitive', 'legacy'],
        default='intuitive',
    )
    parser.add_argument(
        '--show_second_exec',
        action='store_true',
        help='Show z_exec and its arrow on the second panel as well.',
    )
    parser.add_argument(
        '--share_limits',
        action='store_true',
        help='Use one shared axis scale across both panels instead of per-panel autoscaling.',
    )
    parser.add_argument(
        '--topk_only',
        action='store_true',
        help='Show only the top-k 30x5 cloud, its mean, and its ellipse.',
    )
    args = parser.parse_args()
    plot_latent_analysis(
        args.input_dir,
        args.output_path,
        style=args.style,
        show_second_exec=args.show_second_exec,
        share_limits=args.share_limits,
        topk_only=args.topk_only,
    )


if __name__ == '__main__':
    main()
