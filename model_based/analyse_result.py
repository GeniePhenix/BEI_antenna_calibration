"""Analyse de l'erreur d'estimation du vecteur de calibration g.

Usage dans le notebook :
    from analyse_result import analyse_result
    res = analyse_result(best_g, best_loss, g_true,
                         coord_ant_x, coord_ant_y)
"""
import numpy as np
import matplotlib.pyplot as plt


def _to_numpy(x):
    """Convertit tenseur torch (éventuellement sur GPU) ou array en numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def compute_errors(g_est, g_true):
    """Erreurs résiduelles après alignement de la phase globale.

    La mesure étant une puissance |Y|^2, la phase globale de g n'est pas
    observable : on l'aligne avant de calculer l'erreur.

    Returns
    -------
    dict avec g_est_al, err_amp_dB, err_phase_deg, sigma_amp, sigma_phase,
    nmse_dB
    """
    g_est = _to_numpy(g_est).astype(np.complex128)
    g_true = _to_numpy(g_true).astype(np.complex128)

    alpha = np.angle(np.sum(np.conj(g_est) * g_true))
    g_est_al = g_est * np.exp(1j * alpha)

    g_cal = g_true / g_est_al                       # même définition que REV
    err_amp_dB = 20 * np.log10(np.abs(g_cal))
    err_phase_deg = np.rad2deg(np.angle(g_cal))
    err_phase_deg = err_phase_deg - err_phase_deg.mean()

    nmse_dB = 10 * np.log10(
        np.sum(np.abs(g_true - g_est_al) ** 2) / np.sum(np.abs(g_true) ** 2)
    )
    return dict(
        g_est_al=g_est_al,
        err_amp_dB=err_amp_dB,
        err_phase_deg=err_phase_deg,
        sigma_amp=float(np.std(err_amp_dB)),
        sigma_phase=float(np.std(err_phase_deg)),
        nmse_dB=float(nmse_dB),
    )


def analyse_result(best_g, best_loss, g_true,
                   coord_ant_x=None, coord_ant_y=None,
                   plot=True, verbose=True, full=False):
    """Sélectionne le meilleur start, calcule les erreurs et trace les figures.

    Parameters
    ----------
    best_g : (N_start, M) complexe, estimations de chaque multi-start
    best_loss : (N_start,) loss finale de chaque start
    g_true : (M,) complexe, référence
    coord_ant_x, coord_ant_y : coordonnées des éléments (carte spatiale),
        optionnelles
    plot : bool, trace les figures
    full : bool, False -> 3 graphes (erreur amplitude, erreur phase,
        plan complexe) ; True -> figure complète 2x3 + carte spatiale
    verbose : bool, affiche le résumé

    Returns
    -------
    dict (voir compute_errors) + idx_best, best_loss_value
    """
    best_g = _to_numpy(best_g)
    best_loss = _to_numpy(best_loss)
    g_true = _to_numpy(g_true)

    idx_best = int(np.argmin(best_loss))
    res = compute_errors(best_g[idx_best], g_true)
    res["idx_best"] = idx_best
    res["best_loss_value"] = float(best_loss[idx_best])

    if verbose:
        print(f"Meilleur start       : {idx_best} (loss = {best_loss[idx_best]:.3e})")
        print(f"sigma amplitude      : {res['sigma_amp']:.4f} dB")
        print(f"sigma phase          : {res['sigma_phase']:.4f} deg")
        print(f"Erreur max amp/phase : {np.abs(res['err_amp_dB']).max():.4f} dB / "
              f"{np.abs(res['err_phase_deg']).max():.4f} deg")
        print(f"NMSE sur g           : {res['nmse_dB']:.2f} dB")

    if plot:
        if full:
            _plot_main(res, g_true, best_loss)
            if coord_ant_x is not None and coord_ant_y is not None:
                _plot_spatial(res, coord_ant_x, coord_ant_y)
        else:
            _plot_compact(res, g_true)
    return res


def _plot_compact(res, g_true):
    """3 graphes : erreur amplitude, erreur phase, plan complexe."""
    g_est_al = res["g_est_al"]
    el = np.arange(len(g_true))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    ax[0].bar(el, res["err_amp_dB"], color="tab:blue")
    ax[0].set(title=f"Erreur amplitude résiduelle (σ = {res['sigma_amp']:.3f} dB)",
              xlabel="Élément", ylabel="dB")
    ax[0].grid(alpha=0.3)

    ax[1].bar(el, res["err_phase_deg"], color="tab:orange")
    ax[1].set(title=f"Erreur phase résiduelle (σ = {res['sigma_phase']:.3f}°)",
              xlabel="Élément", ylabel="deg")
    ax[1].grid(alpha=0.3)

    ax[2].scatter(g_true.real, g_true.imag, label="Référence", s=25)
    ax[2].scatter(g_est_al.real, g_est_al.imag, marker="x", label="Estimé", s=25)
    for gt, ge in zip(g_true, g_est_al):
        ax[2].plot([gt.real, ge.real], [gt.imag, ge.imag], "k-", lw=0.4, alpha=0.5)
    ax[2].set(title="Plan complexe", xlabel="Re", ylabel="Im", aspect="equal")
    ax[2].legend(); ax[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def _plot_main(res, g_true, best_loss):
    g_est_al = res["g_est_al"]
    M = len(g_true)
    el = np.arange(M)

    fig, ax = plt.subplots(2, 3, figsize=(16, 8))

    ax[0, 0].plot(el, 20 * np.log10(np.abs(g_true)), "o-", label="Référence", ms=4)
    ax[0, 0].plot(el, 20 * np.log10(np.abs(g_est_al)), "x--", label="Estimé", ms=5)
    ax[0, 0].set(title="Amplitude par élément", xlabel="Élément", ylabel="dB")
    ax[0, 0].legend(); ax[0, 0].grid(alpha=0.3)

    ax[0, 1].plot(el, np.rad2deg(np.angle(g_true)), "o-", label="Référence", ms=4)
    ax[0, 1].plot(el, np.rad2deg(np.angle(g_est_al)), "x--", label="Estimé", ms=5)
    ax[0, 1].set(title="Phase par élément (phase globale alignée)",
                 xlabel="Élément", ylabel="deg")
    ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3)

    ax[0, 2].scatter(g_true.real, g_true.imag, label="Référence", s=25)
    ax[0, 2].scatter(g_est_al.real, g_est_al.imag, marker="x", label="Estimé", s=25)
    for gt, ge in zip(g_true, g_est_al):
        ax[0, 2].plot([gt.real, ge.real], [gt.imag, ge.imag], "k-", lw=0.4, alpha=0.5)
    ax[0, 2].set(title="Plan complexe", xlabel="Re", ylabel="Im", aspect="equal")
    ax[0, 2].legend(); ax[0, 2].grid(alpha=0.3)

    ax[1, 0].bar(el, res["err_amp_dB"], color="tab:blue")
    ax[1, 0].set(title=f"Erreur amplitude résiduelle (σ = {res['sigma_amp']:.3f} dB)",
                 xlabel="Élément", ylabel="dB")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].bar(el, res["err_phase_deg"], color="tab:orange")
    ax[1, 1].set(title=f"Erreur phase résiduelle (σ = {res['sigma_phase']:.3f}°)",
                 xlabel="Élément", ylabel="deg")
    ax[1, 1].grid(alpha=0.3)

    ax[1, 2].semilogy(np.sort(best_loss), "o-", ms=3)
    ax[1, 2].set(title="Loss finale par start (triée)", xlabel="Rang", ylabel="Loss")
    ax[1, 2].grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.show()


def _plot_spatial(res, coord_ant_x, coord_ant_y):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, err, ttl, unit in zip(
        ax,
        [res["err_amp_dB"], res["err_phase_deg"]],
        ["Erreur amplitude", "Erreur phase"],
        ["dB", "deg"],
    ):
        vmax = max(np.abs(err).max(), 1e-12)
        sc = a.scatter(coord_ant_x, coord_ant_y, c=err, cmap="coolwarm",
                       vmin=-vmax, vmax=vmax, s=300)
        a.set(title=ttl, xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
        plt.colorbar(sc, ax=a, label=unit)
    plt.tight_layout()
    plt.show()