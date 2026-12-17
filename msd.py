import numpy as np
import matplotlib.pyplot as plt

# ================= USER SETTINGS =================
xyz_file = "LJ_MC3D_VMD-coordinates.xyz"

# Captions (same spirit as your RDF plot)
T = 2.54
rho = 0.636
N_expected = 108

# If your coordinates are in ~[-0.5, 0.5], they are likely reduced-centered:
coords_are_reduced_centered = True

# Time step between frames (set your real value; if unknown leave 1.0)
dt = 1.0

# Use lags only up to this fraction of trajectory length (long lags are noisy)
max_lag_fraction = 0.5

# Auto linear-fit scan settings (fractions of the MSD curve used)
fit_min_frac = 0.2      # start scanning windows at 20% of max lag
fit_max_frac = 0.9      # stop scanning at 90%
min_fit_points = 25     # minimum points in a fit window
# =================================================


def read_xyz_frames(filename):
    """Read multi-frame XYZ: N, comment line, then N lines: symbol x y z."""
    frames = []
    with open(filename, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if line == "":
                continue

            n = int(line)
            comment = f.readline()
            if not comment:
                break

            pos = np.empty((n, 3), dtype=float)
            for i in range(n):
                parts = f.readline().split()
                if len(parts) < 4:
                    raise ValueError(f"Bad XYZ atom line in frame {len(frames)} at atom {i}: {parts}")
                pos[i, 0] = float(parts[1])
                pos[i, 1] = float(parts[2])
                pos[i, 2] = float(parts[3])

            frames.append(pos)
    return frames


def unwrap_trajectory(frames, L):
    """
    Unwrap positions across frames using minimum-image displacements (cubic PBC).
    frames: list of (N,3) wrapped positions (box centered at 0 is fine).
    returns: (nframes, N, 3) unwrapped positions
    """
    nframes = len(frames)
    N = frames[0].shape[0]
    unwrapped = np.empty((nframes, N, 3), dtype=float)

    unwrapped[0] = frames[0].copy()
    prev = frames[0]

    for t in range(1, nframes):
        curr = frames[t]
        dr = curr - prev
        dr -= L * np.rint(dr / L)   # minimum image step
        unwrapped[t] = unwrapped[t - 1] + dr
        prev = curr

    return unwrapped


def compute_msd(unwrapped, dt, max_lag):
    """
    MSD(tau) averaged over particles and time origins.
    Returns times (max_lag,), msd (max_lag,)
    """
    nframes = unwrapped.shape[0]
    msd = np.empty(max_lag, dtype=float)
    times = dt * np.arange(1, max_lag + 1)

    for lag in range(1, max_lag + 1):
        disp = unwrapped[lag:] - unwrapped[:-lag]     # (nframes-lag, N, 3)
        msd[lag - 1] = np.mean(np.sum(disp * disp, axis=2))

    return times, msd


def linear_fit_r2(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    yhat = slope * x + intercept
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 0 else np.inf)
    return slope, intercept, r2


def best_linear_window(times, msd, min_frac, max_frac, min_points):
    """
    Find the straightest region by scanning windows and maximizing R^2.
    Returns i0, i1, slope, intercept, r2
    """
    n = len(times)
    i_start = max(0, int(min_frac * n))
    i_stop = min(n, int(max_frac * n))

    best = None  # (r2, i0, i1, slope, intercept)
    for i0 in range(i_start, i_stop - min_points + 1):
        for i1 in range(i0 + min_points, i_stop + 1):
            slope, intercept, r2 = linear_fit_r2(times[i0:i1], msd[i0:i1])
            if not np.isfinite(r2):
                continue
            if (best is None) or (r2 > best[0]):
                best = (r2, i0, i1, slope, intercept)

    if best is None:
        raise RuntimeError("No valid linear window found. Adjust fit_min_frac/fit_max_frac/min_fit_points.")
    r2, i0, i1, slope, intercept = best
    return i0, i1, slope, intercept, r2


# -------- Main --------
frames = read_xyz_frames(xyz_file)
if len(frames) < 2:
    raise RuntimeError("Need at least 2 frames to compute MSD.")

N = frames[0].shape[0]
if N != N_expected:
    print(f"Warning: N in file = {N}, but N_expected = {N_expected}. Using N from file.")
    N_expected = N

# Box length from density (cubic box)
L = (N_expected / rho) ** (1.0 / 3.0)

# Scale reduced-centered coords to real coordinates
if coords_are_reduced_centered:
    frames = [p * L for p in frames]

# Unwrap and compute MSD
unwrapped = unwrap_trajectory(frames, L)
nframes = len(frames)

max_lag = int(max_lag_fraction * (nframes - 1))
max_lag = max(1, max_lag)

times, msd = compute_msd(unwrapped, dt=dt, max_lag=max_lag)

# Fit straight part and compute diffusion constant D (3D: MSD ~ 6 D t)
i0, i1, slope, intercept, r2 = best_linear_window(
    times, msd, fit_min_frac, fit_max_frac, min_fit_points
)
D = slope / 6.0

# -------- Plot (same legend/captions style) --------
plt.plot(times, msd, marker='o', linewidth=2, label="MSD(t)")

# Fit overlay
tfit = times[i0:i1]
plt.plot(tfit, slope * tfit + intercept, linewidth=2, label=f"fit (R$^2$={r2:.4f})")

# Dummy legend entries (same spirit as your RDF plot)
plt.plot([], [], ' ', label=f'T = {T}')
plt.plot([], [], ' ', label=f'rho = {rho}')
plt.plot([], [], ' ', label=f'N = {N_expected}')
plt.plot([], [], ' ', label=f'D = {D:.6g} (units$^2$/time)')

plt.xlabel("t", fontsize=20,color='purple' )
plt.ylabel("MSD(t)", fontsize=20,color='purple')
plt.title("MSD for a LJ fluid", fontsize=20, color='purple')
plt.grid(True)
plt.legend()
plt.tick_params(axis='both', which='major', labelsize=20, colors='purple')
plt.tight_layout()
plt.savefig("msd_xyz_pbc.pdf")
plt.show()

print(f"Frames: {nframes}, N: {N_expected}, Box length L: {L:.6g}")
print(f"Best fit window: t in [{times[i0]:.6g}, {times[i1-1]:.6g}] (indices {i0}:{i1})")
print(f"Slope = {slope:.6g}  =>  D = {D:.6g}  (R^2 = {r2:.6g})")

