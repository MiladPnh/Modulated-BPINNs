"""Figures 3-9 and Table 2 of the paper from a trained CoDe-BPINN."""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches                                      # noqa: E402
import matplotlib.pyplot as plt                                           # noqa: E402
import matplotlib.transforms as transforms                                # noqa: E402
import numpy as np                                                        # noqa: E402
import seaborn as sns                                                     # noqa: E402
import torch                                                              # noqa: E402
from matplotlib.colors import LogNorm                                     # noqa: E402
from matplotlib.lines import Line2D                                       # noqa: E402
from matplotlib.ticker import MultipleLocator                             # noqa: E402
from scipy.stats import chi2                                              # noqa: E402

from . import fdm                                                         # noqa: E402
from .config import (AREA, LENGTH, MIDDLE_LAYER, PARAM_NAMES, X_INTERFACE_1, X_INTERFACE_2,   # noqa: E402
                     darcy_flux, load_config, relpath)
from .data import Scaling, load_breakthrough                              # noqa: E402
from .models import load_trained, noise_floor                             # noqa: E402

ELL_NSTD = float(np.sqrt(chi2.ppf(0.95, 2)))       # 95 % region of a 2-D Gaussian (2.45 sd)
# plot style of the paper
STYLE = {**sns.axes_style("whitegrid", {"axes.grid": True, "grid.linestyle": "--", "axes.edgecolor": ".1"}),
         **sns.plotting_context("paper", font_scale=2.5), "font.family": "serif", "font.serif": ["Times New Roman"]}
STYLE_LARGE = {"font.size": 20, "axes.linewidth": 2.0}


def style(large=True):
    return plt.rc_context({**STYLE, **(STYLE_LARGE if large else {})})


def clabel_clear(ax, cs, **kw):
    """Contour labels without those that would overlap an earlier one."""
    texts, r, boxes, keep = ax.clabel(cs, inline=False, **kw), ax.figure.canvas.get_renderer(), [], []
    for t in texts:
        bb = t.get_window_extent(r).expanded(1.15, 1.3)
        if not any(bb.overlaps(b) for b in boxes):
            boxes.append(bb)
            keep.append(t.get_position())
    while cs.labelTexts:
        cs.pop_label()
    if keep:
        ax.clabel(cs, inline=True, manual=keep, **kw)


def _display_points(artists):
    pts = [np.empty((0, 2))]
    for a in artists:
        if isinstance(a, Line2D):
            xy = a.get_xydata()
            if a.get_linestyle() not in ("None", "", " ") and len(xy) > 1:
                s = np.linspace(0, len(xy) - 1, 20 * len(xy))
                xy = np.stack([np.interp(s, np.arange(len(xy)), xy[:, j]) for j in (0, 1)], 1)
            pts.append(a.get_transform().transform(xy))
        else:
            paths = a.get_paths() if hasattr(a, "get_paths") else [a.get_path()]
            for p in paths:
                pts += [poly for poly in a.get_transform().transform_path(p).to_polygons(closed_only=False)]
    return np.vstack(pts)


def legend_clear(ax, artists, locs, handles=None, labels=None, grow=0, **kw):
    """Place the legend where it covers the fewest data points."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    r = ax.figure.canvas.get_renderer()
    for k in range(grow + 1):
        pts, best = _display_points(artists), None
        for loc in locs:
            n = ax.legend(handles, labels, loc=loc, **kw).get_window_extent(r).count_contains(pts)
            if best is None or n < best[0]:
                best = (n, loc)
        if best[0] == 0 or k == grow:
            break
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.15 * (y1 - y0))
    return ax.legend(handles, labels, loc=best[1], **kw)


def save(fig, ctx, name):
    for ext in ("png", "pdf"):
        fig.savefig(ctx["out"] / f"{name}.{ext}", dpi=ctx["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf", flush=True)


@torch.no_grad()
def solver_samples(ctx, xt, lam, n, noise=False):
    return torch.stack([ctx["solver"].sample(xt, lam, noise) for _ in range(n)]).cpu().numpy()


def xt_tensor(x, t, ctx):
    return torch.tensor(np.stack([np.ravel(x) / LENGTH, np.ravel(t) / ctx["T_MAX"]], 1), dtype=torch.float32,
                        device=ctx["dev"])


def lam_tensor(eps, q, C0, ctx):
    return torch.tensor(ctx["scaling"].normalize([eps, q, C0])[None], dtype=torch.float32, device=ctx["dev"])


def corr(cov):
    s = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / (s[..., :, None] * s[..., None, :])


def fig_breakthrough_curves(ctx, nums):
    m = ctx["df"]
    fig, axes = plt.subplots(1, 3, figsize=(22, 6), sharey=True)
    t_eval = np.linspace(0, 450, 200)
    res = {}

    def plot_single_curve(ax, df_exp, color, label_text):
        eps, q, C0 = (float(df_exp[c].iloc[0]) for c in ("porosity", "q_darcy", "C0"))
        t_obs, obs = df_exp.t_min.to_numpy(float), df_exp.C_over_C0.to_numpy(float)
        t_all = np.concatenate([t_eval, t_obs])
        xt = xt_tensor(np.full_like(t_all, LENGTH), t_all, ctx)
        lam = lam_tensor(eps, q, C0, ctx)
        mus = solver_samples(ctx, xt, lam, ctx["n_w"])
        sig = solver_samples(ctx, xt, lam, ctx["n_w"], noise=True)
        mean = mus.mean(0)
        sig2 = (sig ** 2).mean(0) + ctx["floor"] ** 2
        sd_tot = np.sqrt(mus.var(0) + sig2)
        n = len(t_eval)
        ax.plot(t_obs, obs, 'o', color=color, markersize=6, alpha=0.9, markeredgecolor='k', markeredgewidth=0.8)
        ax.plot(t_eval, mean[:n], '-', color=color, linewidth=2.5, label=label_text)
        ax.fill_between(t_eval, mean[:n] - 1.96 * sd_tot[:n], mean[:n] + 1.96 * sd_tot[:n], color=color, alpha=0.35)
        lo, hi = mean[n:] - 1.96 * sd_tot[n:], mean[n:] + 1.96 * sd_tot[n:]
        k = int(df_exp.experiment_id.iloc[0])
        res[k] = dict(rmse_net_vs_data=float(np.sqrt(np.mean((mean[n:] - obs) ** 2))),
                      coverage95_total=float(np.mean((obs >= lo) & (obs <= hi))),
                      sd_epistemic_outlet_max=float(np.sqrt(mus.var(0)[:n].max())),
                      sd_noise_outlet_median=float(np.median(np.sqrt(sig2[:n]))),
                      sd_noise_outlet_max=float(np.sqrt(sig2[:n]).max()))

    def sel(Q, por, c0):
        return m[np.isclose(m.Q_mL_min, Q) & np.isclose(m.porosity, por) & np.isclose(m.C0, c0)]

    c0_values = [100.0, 150.0, 200.0, 250.0, 300.0]
    colors = plt.cm.berlin(np.linspace(0., 1., len(c0_values)))
    for i, c0 in enumerate(c0_values):
        df_exp = sel(0.4, 0.371, c0)
        if not df_exp.empty:
            plot_single_curve(axes[0], df_exp, colors[i], f'$C_0 = {int(c0)}$')
    axes[0].set_title(r"(a) Varying Concentration ($C_0$)" + "\n" + r"{$q=1.99$ mm/min, $\varepsilon_{\Omega_2}=0.371$}",
                      fontsize=20)
    axes[0].set_xlabel(r"Time $t$ [min]", fontsize=20)
    axes[0].set_ylabel(r"$\hat{C}$", fontsize=20)
    axes[0].legend(loc='lower right', fontsize=16, frameon=True, title=r"$C_0$ [mg/L]")
    axes[0].grid(True, linestyle=':', alpha=0.6)

    q_values = [0.4, 1.0, 2.5]
    colors = plt.cm.berlin(np.linspace(0., 1., len(q_values)))
    for i, Q in enumerate(q_values):
        df_exp = sel(Q, 0.371, 100.0)
        if not df_exp.empty:
            plot_single_curve(axes[1], df_exp, colors[i], f'$q = {1000 * Q / AREA:.2f}$')
    axes[1].set_title(r"(b) Varying Darcy Flux ($q$)" + "\n" + r"{$C_0=100$ mg/L, $\varepsilon_{\Omega_2}=0.371$}",
                      fontsize=20)
    axes[1].set_xlabel(r"Time $t$ [min]", fontsize=20)
    axes[1].legend(loc='lower right', fontsize=16, frameon=True, title=r"$q$ [mm/min]")
    axes[1].grid(True, linestyle=':', alpha=0.6)

    poro_values = [0.371, 0.399, 0.424]
    colors = plt.cm.berlin(np.linspace(0., 1., len(poro_values)))
    for i, poro in enumerate(poro_values):
        df_exp = sel(0.4, poro, 100.0)
        if not df_exp.empty:
            plot_single_curve(axes[2], df_exp, colors[i], r'$\varepsilon_{\Omega_2}' + f' = {poro:.3f}$')
    axes[2].set_title(r"(c) Varying Porosity ($\varepsilon_{\Omega_2}$)" + "\n" + r"{$q=1.99$ mm/min, $C_0=100$ mg/L}",
                      fontsize=20)
    axes[2].set_xlabel(r"Time $t$ [min]", fontsize=20)
    axes[2].legend(loc='lower right', fontsize=16, frameon=True, title=r"Porosity [-]")
    axes[2].grid(True, linestyle=':', alpha=0.6)
    lo, hi = axes[0].get_ylim()
    if hi - lo < 2.5:
        axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    plt.tight_layout()
    save(fig, ctx, "breakthrough_curves")
    nums["fig3_breakthrough_curves"] = dict(
        band="mean +- 1.96 total sd (epistemic + learned noise + noise floor), measured times",
        exps={str(k): res[k] for k in sorted(res)})


def fig_verification(ctx, nums, exp_id, name, pool):
    m, T_MAX = ctx["df"], ctx["T_MAX"]
    d = m[m.experiment_id == exp_id]
    porosity, q_darcy, C0 = (float(d[c].iloc[0]) for c in ("porosity", "q_darcy", "C0"))
    t_obs, obs = d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float)
    lam = lam_tensor(porosity, q_darcy, C0, ctx)
    th = ctx["pnet"].sample(lam, ctx["n_fdm"])

    t_fdm = np.linspace(0, T_MAX // 1, 500)
    t0 = time.time()
    ens = np.array(pool.map(fdm.field, [(porosity, q_darcy, C0, p, t_fdm, ctx["nx"]) for p in th]))   # [N, t, x]
    ok = np.isfinite(ens).all(axis=(1, 2))
    print(f"  exp {exp_id}: FDM ensemble {ok.sum()}/{len(ok)} solved in {time.time() - t0:.0f} s", flush=True)
    ens = ens[ok]
    c_fdm_mean, c_fdm_std = ens.mean(0), ens.std(0)

    T_grid, X_grid = np.meshgrid(t_fdm, ctx["xg"], indexing='ij')
    mu = solver_samples(ctx, xt_tensor(X_grid, T_grid, ctx), lam, ctx["n_w"])
    c_pinn_mean = mu.mean(0).reshape(T_grid.shape)
    c_pinn_std = mu.std(0, ddof=1).reshape(T_grid.shape)                   # sigma_S: epistemic
    xt_obs = xt_tensor(np.full_like(t_obs, LENGTH), t_obs, ctx)
    mu_obs = solver_samples(ctx, xt_obs, lam, ctx["n_w"])
    # total predictive sd at the outlet (as in Fig. 3): weights + predicted noise; the noise is fitted only at x = L
    sg = solver_samples(ctx, xt_tensor(np.full_like(t_fdm, LENGTH), t_fdm, ctx), lam, ctx["n_w"], noise=True)
    btc_total_s = np.sqrt(mu.var(0).reshape(T_grid.shape)[:, -1] + (sg ** 2).mean(0) + ctx["floor"] ** 2)

    error_field = c_pinn_mean - c_fdm_mean
    rel_l2 = np.linalg.norm(error_field) / np.linalg.norm(c_fdm_mean)
    win = t_fdm <= t_obs.max()
    rel_l2_win = np.linalg.norm(error_field[win]) / np.linalg.norm(c_fdm_mean[win])

    fig, axes = plt.subplots(2, 3, figsize=(30, 12), gridspec_kw={'width_ratios': [1, 1, 1.]})
    ax1 = axes[0, 0]
    pcm1 = ax1.pcolormesh(T_grid, X_grid, c_pinn_mean, cmap='berlin', vmin=0, vmax=1.0, shading='auto', rasterized=True)
    ax1.set_title(r"a) $\mathbb{E} [\hat{C}_{\mathcal{S}} (x,t)]$", fontsize=24)
    ax1.set_ylabel(r"$x$ (mm)", fontsize=20)
    ax1.set_xticks([])
    fig.colorbar(pcm1, ax=ax1, label=r'$\hat{C}$', extend='max')

    ax2 = axes[0, 1]
    pcm2 = ax2.pcolormesh(T_grid, X_grid, c_fdm_mean, cmap='berlin', vmin=0, vmax=1.0, shading='auto', rasterized=True)
    ax2.set_title(r"b) $\mathbb{E}[\hat{C}_{FDM} (x,t)]$", fontsize=24)
    fig.colorbar(pcm2, ax=ax2, label=r'$\hat{C}$', extend='max')
    ax2.set_xticks([])
    ax2.set_yticks([])
    for ax in (ax1, ax2):
        ax.text(T_MAX * 0.05, X_INTERFACE_1 / 2, r"$\Omega_1$ (AD)", color='white', fontweight='bold', fontsize=18)
        ax.text(T_MAX * 0.05, X_INTERFACE_1 + MIDDLE_LAYER / 2, r"$\Omega_2$ (ADR)", color='white', fontweight='bold',
                fontsize=18)
        ax.text(T_MAX * 0.05, X_INTERFACE_2 + 5, r"$\Omega_3$ (AD)", color='white', fontweight='bold', fontsize=18)

    ax3 = axes[0, 2]
    max_abs_err = np.max(np.abs(error_field))
    pcm3 = ax3.pcolormesh(T_grid, X_grid, error_field, cmap='bwr', vmin=-max_abs_err, vmax=max_abs_err, shading='auto',
                          rasterized=True)
    contour3 = ax3.contour(T_grid, X_grid, error_field, levels=20, colors='black', linewidths=2.)
    clabel_clear(ax3, contour3, fontsize=18, fmt='%.2f')
    ax3.set_title(r"c) $\mathbb{E} [\hat{{C}}_{{\mathcal{{S}}}} (x,t)] - \mathbb{E} [\hat{{C}}_{{FDM}} (x,t)]$" +
                  f'\n$Rel. L^2_{{\\hat{{C}}(\\mathbf{{x}})}}$: ' + f'{rel_l2:.3f}', fontsize=24)
    cbar3 = fig.colorbar(pcm3, ax=ax3, extend='max')
    cbar3.set_label('Point Wise Error', fontsize=20)
    ax3.set_xticks([])
    ax3.set_yticks([])

    ax4 = axes[1, 0]
    btc_pinn_m, btc_pinn_s = c_pinn_mean[:, -1], btc_total_s
    btc_fdm_m = c_fdm_mean[:, -1]
    btc_fdm_lo, btc_fdm_hi = np.percentile(ens[:, :, -1], [2.5, 97.5], axis=0)
    btc_rel_l2 = np.linalg.norm(btc_pinn_m - btc_fdm_m) / np.linalg.norm(btc_fdm_m)
    ax4.plot(t_fdm, btc_fdm_m, 'k--', linewidth=2.5, label=r'$\mathbb{E} [\hat{{C}}_{{FDM}} (x=L,t)]$')
    ax4.fill_between(t_fdm, btc_fdm_lo, btc_fdm_hi, color='grey', alpha=0.5, label=r'95% CI ($\sigma_\theta$)')
    ax4.plot(t_fdm, btc_pinn_m, 'm-', linewidth=2.5, label=r'$\mathbb{E} [\hat{C}_{\mathcal{S}}(x=L,t)]$')
    ax4.fill_between(t_fdm, btc_pinn_m - 1.96 * btc_pinn_s, btc_pinn_m + 1.96 * btc_pinn_s, color='cyan', alpha=0.5,
                     label=r'95% CI ($\sigma_{total}^{\mathcal{S}}$)')
    ax4.plot(t_obs, obs, 'o', color='white', markersize=7, markeredgecolor='k', markeredgewidth=1.2, label='Measured')
    ax4.set_title(r"d) Outlet BTC" + r"  |  " + f'$Rel. L^2_{{\\hat{{C}}(x)}}$: ' + f'{btc_rel_l2:.3f}', fontsize=24)
    ax4.set_xlabel(r"$t$ (min)", fontsize=20)
    ax4.set_ylabel(r"$\hat{C}$", fontsize=20)
    ax4.grid(True, linestyle=':', alpha=0.8)
    legend_clear(ax4, ax4.lines + ax4.collections, ['lower right', 'upper left', 'center right'], fontsize=18)

    d_pinn, d_fdm = c_pinn_std, c_fdm_std
    # separate colour scales: sigma_S is about ten times smaller than sigma_theta
    vmax_e, vmax_f = float(np.percentile(d_pinn, 99.5)), float(np.percentile(d_fdm, 100))
    ax5 = axes[1, 1]
    cp5 = ax5.pcolormesh(T_grid, X_grid, np.clip(d_pinn, 0.0, vmax_e), cmap='gist_heat', vmin=0.0,
                         vmax=vmax_e, shading='gouraud', rasterized=True)
    ax5.set_title(r"e) Solver ($\mathcal{S}$) Uncertainty", fontsize=24)
    ax5.set_xlabel(r"$t$ (min)", fontsize=20)
    ax5.set_ylabel(r"$x$ (mm)", fontsize=20)
    ax5.set_yticks([])
    cbar5 = fig.colorbar(cp5, ax=ax5, label=r'$\sigma_\mathcal{S}$', extend='max')
    ax6 = axes[1, 2]
    cp6 = ax6.pcolormesh(T_grid, X_grid, np.clip(d_fdm, 0.0, vmax_f), cmap='gist_heat', vmin=0.0,
                         vmax=vmax_f, shading='gouraud', rasterized=True)
    ax6.set_title(r"f) FDM Parametric Uncertainty", fontsize=24)
    ax6.set_xlabel(r"$t$ (min)", fontsize=20)
    ax6.set_yticks([])
    cbar6 = fig.colorbar(cp6, ax=ax6, label=r'$\sigma_{\theta}$', extend='max')
    for cb, vm in ((cbar5, vmax_e), (cbar6, vmax_f)):
        cb.set_ticks([0, vm / 2, vm])
        cb.set_ticklabels([f"{t:.3f}" for t in (0, vm / 2, vm)])
        cb.ax.tick_params(labelsize=20)
    for ax in [ax1, ax2, ax3, ax5, ax6]:
        ax.axhline(X_INTERFACE_1, color='white', linestyle='--', alpha=0.8)
        ax.axhline(X_INTERFACE_2, color='white', linestyle='--', alpha=0.8)
    save(fig, ctx, name)

    net_obs = mu_obs.mean(0)
    fdm_obs = np.interp(t_obs, t_fdm, btc_fdm_m)
    lo_s = np.interp(t_obs, t_fdm, btc_pinn_m - 1.96 * btc_pinn_s)
    hi_s = np.interp(t_obs, t_fdm, btc_pinn_m + 1.96 * btc_pinn_s)
    lo_t, hi_t = np.interp(t_obs, t_fdm, btc_fdm_lo), np.interp(t_obs, t_fdm, btc_fdm_hi)
    nums[f"{name}"] = dict(
        lam=[porosity, q_darcy, C0], n_fdm=int(len(ok)), n_fdm_solved=int(ok.sum()), n_weight_samples=ctx["n_w"],
        t_range_min=[0.0, float(t_fdm[-1])],
        field_relL2_net_vs_fdm=float(rel_l2), field_relL2_net_vs_fdm_data_window=float(rel_l2_win),
        data_window_t_max=float(t_obs.max()), outlet_relL2_net_vs_fdm=float(btc_rel_l2),
        field_max_abs_diff=float(max_abs_err),
        sigma_S_max=float(d_pinn.max()), sigma_S_p99_5=float(np.percentile(d_pinn, 99.5)),
        sigma_theta_max=float(d_fdm.max()), outlet_sigma_S_max=float(c_pinn_std[:, -1].max()),
        outlet_sigma_total_max=float(btc_pinn_s.max()),
        outlet_sigma_theta_max=float(ens[:, :, -1].std(0).max()),
        rmse_net_vs_data=float(np.sqrt(np.mean((net_obs - obs) ** 2))),
        rmse_fdm_mean_vs_data=float(np.sqrt(np.mean((fdm_obs - obs) ** 2))),
        coverage_data_in_total_band=float(np.mean((obs >= lo_s) & (obs <= hi_s))),
        coverage_data_in_theta_band=float(np.mean((obs >= lo_t) & (obs <= hi_t))),
        theta_median=dict(zip(PARAM_NAMES, np.median(th, 0).tolist())))


def draw_confidence_ellipse(ax, mean, cov, n_std=2.0, facecolor='none', **kwargs):
    pearson = np.clip(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), -0.99, 0.99)
    ellipse = patches.Ellipse((0, 0), width=np.sqrt(1 + pearson) * 2, height=np.sqrt(1 - pearson) * 2,
                              facecolor=facecolor, **kwargs)
    transf = (transforms.Affine2D().rotate_deg(45).scale(np.sqrt(cov[0, 0]) * n_std, np.sqrt(cov[1, 1]) * n_std)
              .translate(mean[0], mean[1]))
    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)


def fig_multivariate(ctx, eps_n, c0_n, name):
    n_points = 100
    q_norm = np.linspace(0, 1, n_points)
    inputs = torch.tensor(np.stack([np.full(n_points, eps_n), q_norm, np.full(n_points, c0_n)], 1), dtype=torch.float32,
                          device=ctx["dev"])
    mus_np, cov_np = ctx["pnet"].moments(inputs)
    corr_np = corr(cov_np)
    sc = ctx["scaling"]
    q_axis = sc.p_min[1] + sc.p_range[1] * q_norm

    fig = plt.figure(figsize=(26, 8))
    ax1 = fig.add_subplot(1, 3, 1)
    avg_corr = np.mean(corr_np, axis=0)
    im = ax1.imshow(avg_corr, cmap='coolwarm', vmin=-1, vmax=1)
    labels = [r'$a_{Ls}$', r'$a_{Lc}$', r'$\alpha$', r'$\beta$']
    ax1.set_xticks(np.arange(4))
    ax1.set_yticks(np.arange(4))
    ax1.set_xticklabels(labels, fontsize=26)
    ax1.set_yticklabels(labels, fontsize=26)
    ax1.set_title('Learned Correlation Matrix', fontsize=20, fontweight='bold', pad=15)
    for i in range(4):
        for j in range(4):
            ax1.text(j, i, f"{avg_corr[i, j]:.2f}", ha="center", va="center", color="k", fontsize=24)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=18)

    ax2 = fig.add_subplot(1, 3, 2)
    mu_alpha, mu_beta = mus_np[:, 2], mus_np[:, 3]
    ax2.plot(mu_alpha, mu_beta, 'k-', linewidth=2.5, label='Mean Trend')
    ax2.annotate('', xy=(mu_alpha[-1], mu_beta[-1]), xytext=(mu_alpha[-5], mu_beta[-5]),
                 arrowprops=dict(facecolor='black', shrink=0.05))
    indices = [0, 50, 99]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    mid = '95% CI @ Med Flow (not tested)' if name == "multivariate_baseline" else '95% CI @ Med Flow'
    labels_q = ['95% CI @ Low Flow', mid, '95% CI @ High Flow']
    for idx, color, lab in zip(indices, colors, labels_q):
        sub_cov = cov_np[idx][np.ix_([2, 3], [2, 3])]
        mean_vec = [mu_alpha[idx], mu_beta[idx]]
        draw_confidence_ellipse(ax2, mean_vec, sub_cov, n_std=ELL_NSTD, edgecolor=color, linewidth=2.5, linestyle='--',
                                label=lab)
        ax2.plot(mean_vec[0], mean_vec[1], 'o', color=color, markersize=12)
    ax2.set_xlabel(r'$\ln \alpha$', fontsize=22)
    ax2.set_ylabel(r'$\ln \beta$', fontsize=22)
    ax2.set_title(r'Joint Parameter Manifold ($\alpha$-$\beta$)', fontsize=20, fontweight='bold', pad=15)
    ax2.grid(True, linestyle=':', alpha=0.6)

    ax3 = fig.add_subplot(1, 3, 3)
    mu_b = mus_np[:, 3]
    sigma_b = np.sqrt(cov_np[:, 3, 3])
    ax3.plot(q_axis, mu_b, 'b-', linewidth=4, label=r'$\ln \bar{\beta}$')
    ax3.fill_between(q_axis, mu_b - 2 * sigma_b, mu_b + 2 * sigma_b, color='blue', alpha=0.15, label='95% CI')
    ax3.set_xlabel('q', fontsize=22)
    ax3.set_ylabel(r'$\ln \bar{\beta}$', fontsize=22, color='blue')
    ax3.tick_params(axis='y', labelcolor='blue')
    ax3.set_title(r'Constitutive Law: $\beta(q)$ Uncertainty', fontsize=20, fontweight='bold', pad=15)
    ax3_twin = ax3.twinx()
    ax3_twin.plot(q_axis, sigma_b, 'r:', linewidth=2.5, label=r'Uncertainty Magnitude ($\sigma$)')
    ax3_twin.set_ylabel(r'$\sigma$', color='red', fontsize=22)
    ax3_twin.tick_params(axis='y', labelcolor='red')
    ax3_twin.set_ylim(0, max(1.0, 1.1 * sigma_b.max()))
    ax3.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    corners = ['upper left', 'upper right', 'lower left', 'lower right']
    legend_clear(ax2, ax2.lines + ax2.patches, corners, grow=4, fontsize=16, framealpha=0.75)
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    legend_clear(ax3, ax3.lines + ax3.collections + ax3_twin.lines, corners[1::-1] + corners[2:], lines1 + lines2,
                 labels1 + labels2, grow=4, fontsize=18)
    save(fig, ctx, name)

    ab = mus_np[:, 2] + mus_np[:, 3]
    var_ab = cov_np[:, 2, 2] + cov_np[:, 3, 3] + 2 * cov_np[:, 2, 3]
    return dict(eps=float(sc.p_min[0] + eps_n * sc.p_range[0]), C0=float(sc.p_min[2] + c0_n * sc.p_range[2]),
                q_range=[float(q_axis[0]), float(q_axis[-1])],
                corr_lntheta_mean_over_q_sweep=avg_corr.round(4).tolist(),
                rho_ln_alpha_ln_beta_q_sweep=[float(corr_np[:, 2, 3].min()), float(corr_np[:, 2, 3].max())],
                ellipse_n_std=ELL_NSTD,
                ellipse_points=[dict(q=float(q_axis[i]), ln_alpha=float(mu_alpha[i]), ln_beta=float(mu_beta[i]),
                                     sd_ln_alpha=float(np.sqrt(cov_np[i, 2, 2])), sd_ln_beta=float(np.sqrt(cov_np[i, 3, 3])),
                                     rho=float(corr_np[i, 2, 3])) for i in indices],
                ln_beta_at_q_min_max=[float(mu_b[0]), float(mu_b[-1])],
                sigma_ln_beta_range=[float(sigma_b.min()), float(sigma_b.max())],
                alpha_beta_median_at_q_min=float(np.exp(ab[0])),
                alpha_beta_mean_at_q_min=float(np.exp(ab[0] + var_ab[0] / 2)))


def fig_sensitivity(ctx, nums, design):
    t_vals = np.linspace(0, ctx["T_MAX"], 200)
    x_vals = np.linspace(0, LENGTH, 200)
    T_grid, X_grid = np.meshgrid(t_vals, x_vals, indexing='ij')
    xt = xt_tensor(X_grid, T_grid, ctx)
    params_batch = lam_tensor(*design, ctx).repeat(len(xt), 1).requires_grad_(True)
    grads = torch.zeros_like(params_batch)
    for _ in range(ctx["n_w"]):
        c = ctx["solver"].sample(xt, params_batch)
        grads += torch.autograd.grad(c.sum(), params_batch)[0] / ctx["n_w"]
    grads = grads.cpu().numpy()
    sens_maps = [grads[:, i].reshape(T_grid.shape) for i in range(3)]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6), sharey=True)
    titles = [r"Sensitivity to Porosity: $\frac{\partial \hat{C}}{\partial \varepsilon_{\Omega_2}}$",
              r"Sensitivity to Darcy Flux: $\frac{\partial \hat{C}}{\partial q}$",
              r"Sensitivity to Inlet Concentration: $\frac{\partial \hat{C}}{\partial C_0}$"]
    limit = np.max(np.abs(sens_maps))
    for i, ax in enumerate(axes):
        data = sens_maps[i]
        pcm = ax.pcolormesh(T_grid, X_grid, data, cmap='berlin', vmin=0, vmax=limit, shading='auto', rasterized=True)
        contour = ax.contour(T_grid, X_grid, data, levels=5, colors='white', linewidths=1., alpha=0.7)
        clabel_clear(ax, contour, fontsize=20, fmt='%.2f')
        ax.axhline(X_INTERFACE_1, color='gray', linestyle='--', alpha=0.9)
        ax.axhline(X_INTERFACE_2, color='gray', linestyle='--', alpha=0.9)
        ax.set_title(titles[i], fontsize=22, fontweight='bold', pad=15)
        ax.set_xlabel("Time (min)", fontsize=18)
        if i == 0:
            ax.set_ylabel("x (mm)", fontsize=18)
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label('Gradient Magnitude', fontsize=14)
    plt.tight_layout()
    save(fig, ctx, "sensitivity_maps")
    nums["fig9_sensitivity_maps"] = dict(
        lam=list(design), wrt="scaled lambda (min-max over the nine experiments)", n_weight_samples=ctx["n_w"],
        **{f"d_C_d_{k}": dict(min=float(s.min()), max=float(s.max()), frac_negative=float(np.mean(s < -1e-3)))
           for k, s in zip(("eps", "q", "C0"), sens_maps)})


def fig_parameter_maps(ctx, nums, C0_fixed=100.0):
    sc = ctx["scaling"]
    n_grid = 50
    eps_norm_vals = np.linspace(0, 1, n_grid)
    q_norm_vals = np.linspace(0, 1, n_grid)
    q_grid, eps_grid = np.meshgrid(q_norm_vals, eps_norm_vals, indexing='ij')
    c0_norm_val = (C0_fixed - sc.p_min[2]) / sc.p_range[2]
    inputs = torch.tensor(np.stack([eps_grid.ravel(), q_grid.ravel(), np.full(q_grid.size, c0_norm_val)], 1),
                          dtype=torch.float32, device=ctx["dev"])
    mus, _ = ctx["pnet"].moments(inputs)
    phys_vals = np.exp(mus)
    beta_pred = phys_vals[:, 3].reshape(n_grid, n_grid)
    a_Lc_pred = phys_vals[:, 1].reshape(n_grid, n_grid)
    q_axis_phys = q_norm_vals * sc.p_range[1] + sc.p_min[1]
    eps_axis_phys = eps_norm_vals * sc.p_range[0] + sc.p_min[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    im1 = ax1.pcolormesh(q_axis_phys, eps_axis_phys, beta_pred.T, cmap='berlin', shading='auto', rasterized=True,
                         norm=LogNorm(vmin=beta_pred.min(), vmax=beta_pred.max()))
    levels = [v for v in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) if beta_pred.min() < v < beta_pred.max()]
    contour1 = ax1.contour(q_axis_phys, eps_axis_phys, beta_pred.T, levels=levels, colors='white', linewidths=0.8)
    clabel_clear(ax1, contour1, fontsize=18, fmt=lambda v: f"{v:g}")
    ax1.set_title('a)', fontsize=34, fontfamily='Calibri', pad=18)
    ax1.set_xlabel(r'Darcy Flux $q$ [mm/min]', fontsize=18)
    ax1.set_ylabel(r'Middle Layer Porosity $\varepsilon_{\Omega_2}$ [-]', fontsize=18)
    cbar1 = fig.colorbar(im1, ax=ax1)
    cbar1.set_label(r'Max. Sorption $\beta$ [mg/g]', fontsize=18)
    ticks = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 3) if beta_pred.min() <= v <= beta_pred.max()]
    cbar1.set_ticks(ticks)
    cbar1.set_ticklabels([f"{v:g}" for v in ticks])
    im2 = ax2.pcolormesh(q_axis_phys, eps_axis_phys, a_Lc_pred.T, cmap='berlin', shading='auto', rasterized=True)
    contour2 = ax2.contour(q_axis_phys, eps_axis_phys, a_Lc_pred.T, levels=8, colors='white', linewidths=0.8)
    clabel_clear(ax2, contour2, fontsize=18, fmt='%.1f')
    ax2.set_title('b)', fontsize=34, fontfamily='Calibri', pad=18)
    ax2.set_xlabel(r'Darcy Flux $q$ [mm/min]', fontsize=18)
    ax2.set_yticks([])
    cbar2 = fig.colorbar(im2, ax=ax2)
    cbar2.set_label(r'Clay Dispersivity $a_{Lc}$ [mm]', fontsize=18)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, ctx, "parameter_maps")

    def corner(z):
        return dict(q_min_eps_min=float(z[0, 0]), q_max_eps_min=float(z[-1, 0]),
                    q_min_eps_max=float(z[0, -1]), q_max_eps_max=float(z[-1, -1]))

    nums["fig8_parameter_maps"] = dict(C0=C0_fixed, quantity="exp(mean ln theta) = posterior median",
                                       beta_range=[float(beta_pred.min()), float(beta_pred.max())],
                                       beta_corners=corner(beta_pred),
                                       a_Lc_range=[float(a_Lc_pred.min()), float(a_Lc_pred.max())],
                                       a_Lc_corners=corner(a_Lc_pred))


def table2(ctx, nums):
    exps = ctx["df"].groupby("experiment_id").first().reset_index().sort_values("experiment_id")
    lam = torch.tensor(ctx["scaling"].normalize(exps[["porosity", "q_darcy", "C0"]].to_numpy(float)),
                       dtype=torch.float32, device=ctx["dev"])
    mu, cov = ctx["pnet"].moments(lam)
    var = np.diagonal(cov, axis1=1, axis2=2)
    mean, sd = np.exp(mu + var / 2), np.exp(mu + var / 2) * np.sqrt(np.expm1(var))     # log-normal moments
    rows, tab = [], {}
    for i, r in enumerate(exps.itertuples()):
        k = int(r.experiment_id)
        rows.append(f"    {k} & {r.q_darcy:.3f} & {int(r.C0)} & {r.porosity:.3f} &\n"
                    f"    ${mean[i, 0]:.3f} \\pm {sd[i, 0]:.3f}$ &\n"
                    f"    ${mean[i, 1]:.3f} \\pm {sd[i, 1]:.3f}$ &\n"
                    f"    $({mean[i, 2] * 1e4:.3f} \\pm {sd[i, 2] * 1e4:.3f})\\times10^{{-4}}$ &\n"
                    f"    ${mean[i, 3]:.3f} \\pm {sd[i, 3]:.3f}$ \\\\\n")
        tab[str(k)] = dict(q=float(r.q_darcy), C0=float(r.C0), eps=float(r.porosity),
                           mean=dict(zip(PARAM_NAMES, mean[i].tolist())), sd=dict(zip(PARAM_NAMES, sd[i].tolist())),
                           median=dict(zip(PARAM_NAMES, np.exp(mu[i]).tolist())))
    (ctx["out"] / "table2_rows.tex").write_text("\n".join(rows))
    print("  wrote table2_rows.tex", flush=True)
    nums["table2"] = dict(stat="mean +- sd of exp(ln theta), ln theta ~ N(mu, L L^T) (exact log-normal moments)",
                          exps=tab)
    R = corr(cov)
    nums["correlations"] = dict(
        corr_lntheta_exp1=R[0].round(4).tolist(), corr_lntheta_mean_over_9_exps=R.mean(0).round(4).tolist(),
        rho_ln_alpha_ln_beta_exp1=float(R[0, 2, 3]), rho_ln_alpha_ln_beta_mean_9=float(R[:, 2, 3].mean()),
        rho_ln_aLs_ln_aLc_exp1=float(R[0, 0, 1]), rho_ln_aLs_ln_aLc_mean_9=float(R[:, 0, 1].mean()),
        rho_ln_alpha_ln_beta_per_exp={str(int(k)): float(v) for k, v in zip(exps.experiment_id, R[:, 2, 3])},
        order=list(PARAM_NAMES))
    qs = np.array([1.99, 4.97, 12.43])
    lam_q = torch.tensor(ctx["scaling"].normalize(np.stack([np.full(3, 0.371), qs, np.full(3, 100.0)], 1)),
                         dtype=torch.float32, device=ctx["dev"])
    mq, cq = ctx["pnet"].moments(lam_q)
    sq = np.sqrt(cq[:, 3, 3])
    nums["beta_of_q"] = dict(eps=0.371, C0=100.0, q=qs.tolist(), beta_median=np.exp(mq[:, 3]).tolist(),
                             beta_95=[np.exp(mq[:, 3] - 1.96 * sq).tolist(), np.exp(mq[:, 3] + 1.96 * sq).tolist()],
                             ln_beta_mean=mq[:, 3].tolist(), ln_beta_sd=sq.tolist())


def make_figures(cfg, run_dir: Path, out: Path, device: str) -> dict:
    fc = cfg.figures
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(fc.seed)
    np.random.seed(fc.seed)
    t0 = time.time()
    solver, pnet, meta = load_trained(run_dir, device)
    df = load_breakthrough(cfg.data_dir)
    sc = Scaling.from_data(df)
    ctx = dict(df=df, solver=solver, pnet=pnet, dev=device, scaling=sc, T_MAX=sc.t_max, n_w=fc.n_weight,
               n_fdm=fc.n_fdm, floor=noise_floor(meta), out=out, dpi=fc.dpi, nx=cfg.fdm.nx,
               xg=fdm.grid(cfg.fdm.nx)[0])
    nums = dict(run_dir=relpath(run_dir), device=device, seed=fc.seed, n_fdm=fc.n_fdm, n_weight_samples=fc.n_weight,
                T_MAX=sc.t_max, lam_min=sc.p_min.tolist(), lam_range=sc.p_range.tolist(),
                lam_order=["porosity", "q", "C0"], noise_floor=ctx["floor"])
    print(f"figures of {run_dir} -> {out}", flush=True)
    table2(ctx, nums)
    with style(large=False):
        fig_breakthrough_curves(ctx, nums)
    with Pool(min(fc.processes, 8)) as pool, style():
        fig_verification(ctx, nums, 1, "verification_exp1", pool)
        fig_verification(ctx, nums, 9, "verification_exp9", pool)
    with style():
        nums["fig6_multivariate_baseline"] = fig_multivariate(ctx, 0.0, 0.0, "multivariate_baseline")
        nums["fig7_multivariate_extrapolation"] = fig_multivariate(ctx, 1.0, 1.0, "multivariate_extrapolation")
        fig_sensitivity(ctx, nums, [0.371, float(darcy_flux(0.4)), 100.0])
        fig_parameter_maps(ctx, nums)
    nums["seconds"] = time.time() - t0
    with open(out / "numbers.json", "w", encoding="utf-8") as fh:
        json.dump(nums, fh, indent=1)
    c = nums["correlations"]
    print(f"rho(ln alpha, ln beta): exp1 {c['rho_ln_alpha_ln_beta_exp1']:.3f}, mean of 9 {c['rho_ln_alpha_ln_beta_mean_9']:.3f}")
    b = nums["beta_of_q"]
    print("beta median at q = 1.99/4.97/12.43 mm/min: " + ", ".join(f"{v:.2f}" for v in b["beta_median"]))
    for k in ("verification_exp1", "verification_exp9"):
        v = nums[k]
        print(f"{k}: field relL2 {v['field_relL2_net_vs_fdm']:.3f} (data window "
              f"{v['field_relL2_net_vs_fdm_data_window']:.3f}), outlet relL2 {v['outlet_relL2_net_vs_fdm']:.3f}")
    print(f"done in {nums['seconds']:.0f} s", flush=True)
    return nums


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--run-dir", default=None, help="trained run (default: the config's checkpoint)")
    parser.add_argument("--out", default=None, help="output directory (default: RUN_DIR/figures)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.checkpoint
    make_figures(cfg, run_dir, Path(args.out) if args.out else run_dir / "figures", args.device)


if __name__ == "__main__":
    main()
