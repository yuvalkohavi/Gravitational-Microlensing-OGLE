import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from itertools import product
import corner


### Constants ###

files = {"1331": "phot_1331.dat", "1305": "phot_1305.dat"}
bootstrap_runs = 3000
rng = np.random.default_rng(42)

ogle = {
    "1331": {"u0": (0.366, 0.003), "tE": (10.968, 0.143)},
    "1305": {"T0": (2458718.478, 0.044), "u0": (0.270, 0.021),
             "tE": (17.233, 0.931), "fbl": (0.558, 0.054)}
}


### Load Data ###

def load_data(filename):
    time, mag, sigma_m = np.loadtxt(filename, usecols=(0, 1, 2), unpack=True)

    valid = np.isfinite(time) & np.isfinite(mag) & np.isfinite(sigma_m) & (sigma_m > 0)
    time, mag, sigma_m = time[valid], mag[valid], sigma_m[valid]

    order = np.argsort(time)
    return time[order], mag[order], sigma_m[order]


### The Model ###

def model_delta_m(time, params, two_params):
    if two_params:
        u0, tau = params
        T0, fbl = 0.0, 1.0
    else:
        T0, u0, tau, fbl = params

    u = np.hypot(u0, (time - T0) / tau)
    A = (u**2 + 2) / (u * np.sqrt(u**2 + 4))
    delta_m = -2.5 * np.log10(1 + fbl * (A - 1))
    return delta_m


### Baseline Magnitude ###

def find_m_base(mag, sigma_m, delta_m):
    weights = 1 / sigma_m**2
    return np.average(mag - delta_m, weights=weights)


### Residuals ###

def residuals(params, time, mag, sigma_m, two_params):
    delta_m = model_delta_m(time, params, two_params)
    m_base = find_m_base(mag, sigma_m, delta_m)
    m_model = m_base + delta_m
    return (mag - m_model) / sigma_m


### Parabola Initial Guess ###

def initial_guess(time, mag, sigma_m, two_params):
    peak_idx = np.argmin(mag)
    peak_time = time[peak_idx]

    distance = np.abs(time - peak_time)
    far = distance >= np.percentile(distance, 80)
    m_base_guess = np.median(mag[far])

    A = 10**(0.4 * (m_base_guess - mag))
    sigma_A = np.log(10) / 2.5 * A * sigma_m

    # Fit up to 15 measurements on each side of the peak.
    left = max(0, peak_idx - 15)
    right = min(len(time), peak_idx + 16)
    x = time[left:right] - peak_time
    a, b, c = np.polyfit(x, A[left:right], 2, w=1 / sigma_A[left:right])

    T0 = peak_time - b / (2 * a)
    A_peak = c - b**2 / (4 * a)

    fbl = 1.0 if two_params else 0.5
    A_source = 1 + (A_peak - 1) / fbl

    u0 = np.sqrt(2 * (A_source / np.sqrt(A_source**2 - 1) - 1))
    tau = np.sqrt(-4 * fbl / (a * u0**3 * (u0**2 + 4)**1.5))

    u0 = np.clip(u0, 0.03, 2.5)
    tau = np.clip(tau, 1, 180)

    if two_params:
        return [u0, tau]
    return [T0, u0, tau, fbl]


### Least Squares ###

def fit_model(time, mag, sigma_m, two_params, start):
    if two_params:
        bounds = ([0.03, 1], [2.5, 180])
    else:
        bounds = ([-20, 0.03, 1, 0.03], [20, 2.5, 180, 1])

    args = (time, mag, sigma_m, two_params)
    return least_squares(residuals, start, bounds=bounds, args=args, max_nfev=500)


### Grid Search ###

def grid_search(time, mag, sigma_m, two_params, first_points=9, max_iterations=2000, refinements=26):
    if two_params:
        limits = np.array([[0.03, 2.5], [1, 180]])
    else:
        limits = np.array([[-20, 20], [0.03, 2.5], [1, 180], [0.03, 1]])

    lower, upper = limits.T
    weights = 1 / sigma_m**2
    evaluations = 0

    def calculate_chi2(grid_points):
        nonlocal evaluations
        chi2_values = np.full(len(grid_points), np.inf)

        within_bounds = (grid_points >= lower) & (grid_points <= upper)
        valid = np.all(np.isfinite(grid_points) & within_bounds, axis=1)
        valid_idx = np.flatnonzero(valid)

        # Evaluate 100 parameter sets at once to limit memory use.
        for i in range(0, len(valid_idx), 100):
            idx = valid_idx[i:i + 100]
            batch = grid_points[idx]
            params = [p[:, None] for p in batch.T]

            delta_m = model_delta_m(time, params, two_params)
            m_base = np.average(mag - delta_m, weights=weights, axis=1)
            r = (mag - m_base[:, None] - delta_m) / sigma_m
            chi2_values[idx] = np.sum(r**2, axis=1)
            evaluations += len(idx)

        return chi2_values

    # Coarse grid.
    grid_axes = [np.linspace(low, high, first_points) for low, high in limits]
    grid_points = np.array(list(product(*grid_axes)))
    chi2_values = calculate_chi2(grid_points)
    best_idx = np.argmin(chi2_values)
    best_params = grid_points[best_idx].copy()
    best_chi2 = chi2_values[best_idx]

    # Logarithmic steps for positive parameters, linear steps for T0.
    log_axes = np.ones(len(lower), dtype=bool)
    if not two_params:
        log_axes[0] = False

    center = best_params.copy()
    center[log_axes] = np.log(center[log_axes])

    if two_params:
        step = np.log(upper / lower) / 16
    else:
        step = np.array([2.5, 0.25, 0.25, 0.25])

    def from_log_grid(points):
        params = points.copy()
        params[:, log_axes] = np.exp(params[:, log_axes])
        return params

    offsets = np.array(list(product((-1, 0, 1), repeat=len(lower))))
    offsets = offsets[np.any(offsets != 0, axis=1)]
    halvings = 0

    for iteration in range(max_iterations):
        grid_points = center + offsets * step
        chi2_values = calculate_chi2(from_log_grid(grid_points))
        best_idx = np.argmin(chi2_values)

        if chi2_values[best_idx] < best_chi2 - 1e-10:
            previous_center = center.copy()
            center = grid_points[best_idx]
            best_params = from_log_grid(center[None, :])[0]
            best_chi2 = chi2_values[best_idx]

            # Continue in the same direction if chi-squared keeps decreasing.
            direction = center - previous_center
            grid_points = previous_center + np.array([2, 4, 8, 16])[:, None] * direction
            chi2_values = calculate_chi2(from_log_grid(grid_points))
            best_idx = np.argmin(chi2_values)

            if chi2_values[best_idx] < best_chi2 - 1e-10:
                center = grid_points[best_idx]
                best_params = from_log_grid(center[None, :])[0]
                best_chi2 = chi2_values[best_idx]
        else:
            step /= 2
            halvings += 1

            if halvings >= refinements:
                grid_search.last_info = {"evaluations": evaluations, "iterations": iteration + 1,
                                         "refinements": halvings}
                return best_params, float(best_chi2)

    raise RuntimeError("Grid search reached max_iterations before convergence.")


### Bootstrap ###

def bootstrap(time, mag, sigma_m, best_params, two_params):
    samples = []
    baselines = []
    N = len(time)

    for _ in range(bootstrap_runs):
        idx = rng.choice(N, size=N, replace=True)
        t_boot = time[idx]
        m_boot = mag[idx]
        sigma_boot = sigma_m[idx]

        fit = fit_model(t_boot, m_boot, sigma_boot, two_params, start=best_params)

        if fit.success:
            samples.append(fit.x)
            delta_m = model_delta_m(t_boot, fit.x, two_params)
            m_base = find_m_base(m_boot, sigma_boot, delta_m)
            baselines.append(m_base)

    return np.array(samples), np.array(baselines)


### Compare to OGLE ###

def show_comparison(event, params, samples, T_ref, two_params):
    if two_params:
        names = [("u0", "u₀"), ("tE", "τ")]
    else:
        names = [("T0", "T₀"), ("u0", "u₀"), ("tE", "τ"), ("fbl", "f_bl")]

    for i, (name, symbol) in enumerate(names):
        value = params[i]
        if name == "T0":
            value += T_ref

        sigma = np.std(samples[:, i], ddof=1)
        ogle_value, ogle_error = ogle[event][name]
        n_sigma = abs(value - ogle_value) / np.hypot(sigma, ogle_error)

        print(f"{symbol:4} = {value:.4f} ± {sigma:.4f}    Nσ = {n_sigma:.2f}")


### Grid Search Results ###

def show_grid_results(grid_params, grid_chi2, chi2_red, T_ref, two_params, N):
    names = ["u₀", "τ"] if two_params else ["T₀", "u₀", "τ", "f_bl"]
    print("\nGrid Search:")

    for i, name in enumerate(names):
        value = grid_params[i]
        if name == "T₀":
            value += T_ref
        print(f"  {name:5} = {value:.4f}")

    dof = N - len(grid_params) - 1
    grid_chi2_red = grid_chi2 / dof
    print(f"  χ²_red = {grid_chi2_red:.3f}  (Least Squares: {chi2_red:.3f})")


### Light Curves and Bootstrap Histograms ###

def make_plots(time, mag, sigma_m, params, samples, m_base, two_params, event):
    T0 = 0.0 if two_params else params[0]
    tau = params[1] if two_params else params[2]
    near = np.abs(time - T0) <= 3 * tau

    full_time = np.linspace(time.min(), time.max(), 2000)
    zoom_time = np.linspace(T0 - 3 * tau, T0 + 3 * tau, 600)
    full_model = m_base + model_delta_m(full_time, params, two_params)
    zoom_model = m_base + model_delta_m(zoom_time, params, two_params)

    m_model = m_base + model_delta_m(time, params, two_params)
    r = (mag - m_model) / sigma_m

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].scatter(time - T0, mag, s=4)
    axes[0].plot(full_time - T0, full_model, color="red")
    axes[0].invert_yaxis()

    axes[1].errorbar(time[near] - T0, mag[near], yerr=sigma_m[near], fmt=".", ms=3)
    axes[1].plot(zoom_time - T0, zoom_model, color="red")
    axes[1].invert_yaxis()

    axes[2].scatter(time[near] - T0, r[near], s=10)
    axes[2].axhline(0, color="red", linestyle="--")

    titles = ["Full Light Curve", "Event Fit", "Normalized Residuals"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("Days from peak")

    axes[0].set_ylabel("Magnitude")
    axes[1].set_ylabel("Magnitude")
    axes[2].set_ylabel("Residual / Error")

    fig.suptitle(f"OGLE-2019-BLG-{event}")
    fig.tight_layout()
    fig.savefig(f"lightcurve_{event}.png")
    plt.show()

    labels = ["u₀", "τ"] if two_params else ["T₀ offset", "u₀", "τ", "f_bl"]
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4))

    for i, label in enumerate(labels):
        axes[i].hist(samples[:, i], bins=25, edgecolor="black")
        axes[i].axvline(params[i], color="red", linestyle="--")
        axes[i].set_title(f"Bootstrap: {label}")
        axes[i].set_xlabel("Fitted Value")

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, color="#E4E9ED", linewidth=0.5, alpha=0.65)

    fig.tight_layout()
    fig.savefig(f"bootstrap_{event}.png")
    plt.show()


### Corner Plot ###

def make_corner_plot(samples, best_params, two_params, event):
    if two_params:
        symbols = [r"u_0", r"\tau"]
    else:
        symbols = [r"T_0 - T_{\mathrm{ref}}", r"u_0", r"\tau", r"f_{\mathrm{bl}}"]

    labels = [rf"${symbol}$" for symbol in symbols]
    n_params = samples.shape[1]

    plot_limits = []
    for values in samples.T:
        low, high = np.min(values), np.max(values)
        margin = 0.15 * (high - low)
        plot_limits.append((low - margin, high + margin))

    size = 6.4 if two_params else 10.4
    fig = plt.figure(figsize=(size, size))

    hist_style = {"color": "black", "linewidth": 1.1, "zorder": 3}
    contour_style = {"colors": "black", "linewidths": 1.0, "zorder": 3}
    fill_style = {"colors": ["none", "#B8B8B8", "#858585", "#303030"], "zorder": 1}
    levels = [0.393, 0.865, 0.989]

    corner.corner(samples, fig=fig, labels=labels, label_kwargs={"fontsize": 12},
                  range=plot_limits, bins=28, smooth=1.0, smooth1d=1.0,
                  plot_datapoints=False, plot_density=False, fill_contours=True,
                  no_fill_contours=False, show_titles=False, quantiles=[],
                  levels=levels, color="black", hist_kwargs=hist_style,
                  contour_kwargs=contour_style, contourf_kwargs=fill_style,
                  max_n_ticks=4, use_math_text=True)

    axes = np.asarray(fig.axes).reshape(n_params, n_params)

    for i in range(n_params):
        for j in range(i + 1):
            ax = axes[i, j]
            ax.set_facecolor("#f2f2f2")

            # Keep the grid below the contours and median.
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color="#888888", linestyle="--", linewidth=0.85, alpha=0.9)

            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
                spine.set_color("0.4")

            ax.tick_params(direction="in", length=4, width=0.8, colors="0.25", labelsize=10)

        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        ax = axes[i, i]
        title = rf"${symbols[i]} = {q50:.4f}^{{+{q84 - q50:.4f}}}_{{-{q50 - q16:.4f}}}$"
        ax.set_title(title, fontsize=12, pad=10)
        ax.axvline(q50, color="#D62728", linestyle="--", linewidth=1.5, zorder=4)

    fig.suptitle(f"OGLE-2019-BLG-{event}", fontsize=15, y=0.98)

    left = 0.16 if two_params else 0.10
    bottom = 0.14 if two_params else 0.10
    top = 0.86 if two_params else 0.92
    fig.subplots_adjust(left=left, bottom=bottom, right=0.97, top=top, wspace=0.10, hspace=0.12)

    fig.savefig(f"corner_{event}.pdf", bbox_inches="tight")
    fig.savefig(f"corner_{event}.png", dpi=300, bbox_inches="tight")

    plt.show()
    return fig


### Blending Comparison ###

def compare_blending(time, mag, sigma_m, blended):
    # Refit the event with fbl fixed at 1.
    def no_blend_residuals(params):
        return residuals(np.append(params, 1.0), time, mag, sigma_m, False)

    bounds = ([-20, 0.03, 1], [20, 2.5, 180])
    fit_no_blend = least_squares(no_blend_residuals, blended[:3], bounds=bounds, max_nfev=500)
    no_blend = np.append(fit_no_blend.x, 1.0)

    delta_m_blend = model_delta_m(time, blended, False)
    delta_m_no_blend = model_delta_m(time, no_blend, False)
    m_base_blend = find_m_base(mag, sigma_m, delta_m_blend)
    m_base_no_blend = find_m_base(mag, sigma_m, delta_m_no_blend)

    r_blend = residuals(blended, time, mag, sigma_m, False)
    r_no_blend = fit_no_blend.fun
    chi2_blend = np.sum(r_blend**2)
    chi2_no_blend = np.sum(r_no_blend**2)

    u0_blend = blended[1]
    u0_no_blend = no_blend[1]
    A_blend = (u0_blend**2 + 2) / (u0_blend * np.sqrt(u0_blend**2 + 4))
    A_no_blend = (u0_no_blend**2 + 2) / (u0_no_blend * np.sqrt(u0_no_blend**2 + 4))

    N = len(time)
    chi2_red_blend = chi2_blend / (N - 5)
    chi2_red_no_blend = chi2_no_blend / (N - 4)
    u0_change = (u0_no_blend / u0_blend - 1) * 100
    tau_change = (no_blend[2] / blended[2] - 1) * 100
    delta_chi2 = chi2_no_blend - chi2_blend

    print("\n--- Blending Comparison: OGLE-2019-BLG-1305 ---")
    print(f"{'Parameter':<15} {'With blending':>16} {'Without blending':>18}")
    print(f"{'u0':<15} {u0_blend:>16.4f} {u0_no_blend:>18.4f}")
    print(f"{'tE (days)':<15} {blended[2]:>16.4f} {no_blend[2]:>18.4f}")
    print(f"{'Amax (source)':<15} {A_blend:>16.4f} {A_no_blend:>18.4f}")
    print(f"{'chi2_red':<15} {chi2_red_blend:>16.3f} {chi2_red_no_blend:>18.3f}")

    print(f"\nu0 change: {u0_change:+.1f}%")
    print(f"tE change: {tau_change:+.1f}%")
    print(f"Delta chi2: {delta_chi2:.2f}")

    T0 = blended[0]
    width = 3 * blended[2]
    near = np.abs(time - T0) <= width
    x = np.linspace(-width, width, 800)
    t = x + T0

    model_blend = m_base_blend + model_delta_m(t, blended, False)
    model_no_blend = m_base_no_blend + model_delta_m(t, no_blend, False)

    style = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
             "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8}

    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
        axes[0].errorbar(time[near] - T0, mag[near], yerr=sigma_m[near], fmt=".",
                         color="gray", alpha=0.5, ms=2.5, elinewidth=0.5)
        axes[0].plot(x, model_blend, color="#17649A", label=r"$f_{\rm bl}$ fitted")
        axes[0].plot(x, model_no_blend, color="#D67B19", linestyle="--", label=r"$f_{\rm bl}=1$")
        axes[0].invert_yaxis()
        axes[0].set_title("Light-curve comparison")
        axes[0].set_ylabel(r"$I$ (mag)")
        axes[0].legend(loc="upper left", frameon=False)

        axes[1].scatter(time[near] - T0, r_blend[near], s=9, color="#17649A", alpha=0.75, linewidths=0)
        axes[1].scatter(time[near] - T0, r_no_blend[near], s=14, edgecolors="#D67B19",
                        facecolors="none", marker="^", linewidths=0.6)
        axes[1].axhline(0, color="0.3", linestyle="--", linewidth=0.8)
        axes[1].set_title("Normalized residuals")
        axes[1].set_ylabel("Normalized residual")

        for ax in axes:
            ax.set_xlabel(r"$t-T_0$ (d)")
            ax.set_xticks([-30, 0, 30])

        fig.savefig("blending.pdf")
        plt.show()


### Run Both Events ###

for event, two_params in [("1331", True), ("1305", False)]:
    time, mag, sigma_m = load_data(files[event])
    N = len(time)

    T_ref = time[np.argmin(mag)]
    time = time - T_ref

    start = initial_guess(time, mag, sigma_m, two_params)
    fit = fit_model(time, mag, sigma_m, two_params, start=start)

    grid_params, grid_chi2 = grid_search(time, mag, sigma_m, two_params)
    grid_chi2_red = grid_chi2 / (N - len(grid_params) - 1)

    print(f"Grid Search parameters: {np.round(grid_params, 4)}")
    print(f"Grid Search χ²_red = {grid_chi2_red:.3f}")

    if not fit.success:
        print("WARNING: Fit did not fully converge")

    best_params = fit.x
    delta_m = model_delta_m(time, best_params, two_params)
    m_base = find_m_base(mag, sigma_m, delta_m)

    dof = N - len(best_params) - 1
    chi2_red = np.sum(fit.fun**2) / dof
    samples, baselines = bootstrap(time, mag, sigma_m, best_params, two_params)

    print(f"\n{'=' * 60}")
    print(f"OGLE-2019-BLG-{event}")
    print(f"Measurements: {N}")
    print(f"m_base = {m_base:.5f} ± {np.std(baselines, ddof=1):.5f}")
    print(f"χ²_red = {chi2_red:.3f}")

    show_comparison(event, best_params, samples, T_ref, two_params)
    show_grid_results(grid_params, grid_chi2, chi2_red, T_ref, two_params, N)
    make_plots(time, mag, sigma_m, best_params, samples, m_base, two_params, event)
    make_corner_plot(samples, best_params, two_params, event)

    if event == "1305":
        compare_blending(time, mag, sigma_m, best_params)
