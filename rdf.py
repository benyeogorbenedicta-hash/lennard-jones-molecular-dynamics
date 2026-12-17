import numpy as np
import matplotlib.pyplot as plt

# ================= USER SETTINGS =================
xyz_file = "LJ_MC3D_VMD-coordinates.xyz"

# If you know density rho and atom count N, compute box length:
rho = 0.636
N_expected = 108
L = (N_expected / rho) ** (1.0 / 3.0)   # cubic box length

# If your coordinates are reduced in roughly [-0.5, 0.5], set this True:
coords_are_reduced_centered = True

# RDF settings
nbins = 150
rmax = 0.5 * L
# =================================================


def read_xyz_frames(filename):
    """
    Reads a multi-frame XYZ:
      N
      comment
      element x y z   (repeated N times)
    Returns a list of (N,3) float arrays.
    """
    frames = []
    with open(filename, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if line == "":
                continue

            n = int(line)  # number of atoms
            comment = f.readline()  # comment line (can be blank)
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


def rdf_frame_pbc(positions, box_length, edges):
    """
    RDF histogram for ONE frame (unique pairs i<j) with cubic PBC (minimum image).
    Returns counts per bin (same length as edges-1).
    """
    n = positions.shape[0]
    hist = np.zeros(len(edges) - 1, dtype=float)

    for i in range(n - 1):
        rij = positions[i + 1:] - positions[i]
        rij -= box_length * np.rint(rij / box_length)  # minimum image
        r = np.linalg.norm(rij, axis=1)
        counts, _ = np.histogram(r, bins=edges)
        hist += counts

    return hist


# ---- Load frames ----
frames = read_xyz_frames(xyz_file)
if len(frames) == 0:
    raise RuntimeError("No frames read from XYZ.")

N = frames[0].shape[0]
if N != N_expected:
    print(f"Warning: N in file = {N}, but N_expected = {N_expected}. Using N from file.")
    N_expected = N
    L = (N_expected / rho) ** (1.0 / 3.0)  # recompute if you want

# ---- Optional scaling if coords are reduced-centered ----
if coords_are_reduced_centered:
    frames = [p * L for p in frames]

# ---- RDF accumulate over frames ----
edges = np.linspace(0.0, rmax, nbins + 1)
centers = 0.5 * (edges[:-1] + edges[1:])
shell_vol = (4.0 / 3.0) * np.pi * (edges[1:]**3 - edges[:-1]**3)

V = L**3
rho_used = N_expected / V

hist_total = np.zeros(nbins, dtype=float)
for p in frames:
    hist_total += rdf_frame_pbc(p, L, edges)

nframes = len(frames)

# Normalize:
# hist_total counts unique pairs per frame; average per frame then normalize:
hist_avg = hist_total / nframes
g = (2.0 * hist_avg) / (N_expected * rho_used * shell_vol)

# ---- Plot ----
plt.plot(centers, g, marker='o', linewidth=2, label="g(r)")
plt.plot([], [], ' ', label='T = 2.54')
plt.plot([], [], ' ', label=f'rho = {rho}')
plt.plot([], [], ' ', label=f'N = {N_expected}')
plt.plot([], [], ' ', label=f'frames = {nframes}')

plt.xlabel("r", fontsize=20, color='purple')
plt.ylabel("g(r)", fontsize=20, color='purple')
plt.title("RDF for a LJ fluid", fontsize=16, color='purple')
plt.tick_params(axis='both', which='major', labelsize=16, colors='purple')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("rdf_xyz_pbc.pdf")
plt.show()
