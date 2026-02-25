"""
Tidal environment metrics for quantifying satellite interactions.

This module computes various measures of the tidal environment of disk galaxies,
including:
- Tidal strength parameter Q_tidal
- Satellite pericentric passage history
- Disk-halo angular momentum misalignment
- Dark matter halo shape

References:
- Byrd & Valtonen (1990) ApJ 350, 89 - Tidal triggering
- Weinberg (1998) MNRAS 299, 499 - Halo response to satellites
- Vera-Ciro & Helmi (2013) ApJL 773, L4 - Halo shape and disk alignment
"""

import numpy as np


def compute_tidal_strength(M_host, satellites, R_host=None):
    """
    Compute the cumulative tidal strength parameter.

    Q_tidal = sum_i (M_sat_i / M_host) * (R_host / D_i)^3

    Parameters
    ----------
    M_host : float - host galaxy total mass (Msun)
    satellites : list of dict, each with:
        'mass' : float (Msun)
        'distance' : float (kpc) - 3D distance from host center
    R_host : float or None - characteristic radius of host (kpc)
              If None, set to 0.1 * distance to nearest satellite

    Returns
    -------
    Q_tidal : float - total tidal strength
    Q_individual : list of float - per-satellite contributions
    """
    if not satellites:
        return 0.0, []

    distances = np.array([s["distance"] for s in satellites])
    masses = np.array([s["mass"] for s in satellites])

    if R_host is None:
        R_host = np.min(distances) * 0.1

    Q_individual = (masses / M_host) * (R_host / distances) ** 3
    Q_tidal = np.sum(Q_individual)

    return float(Q_tidal), Q_individual.tolist()


def compute_tidal_index(M_host, satellites):
    """
    Compute the tidal index (Karachentsev 2005).

    Theta_i = log10(M_sat_i / D_i^3) + C
    Theta = max(Theta_i)

    Parameters
    ----------
    M_host : float (Msun)
    satellites : list of dict with 'mass' and 'distance'

    Returns
    -------
    theta_max : float - maximum tidal index
    theta_all : list of float - individual tidal indices
    dominant_idx : int - index of dominant perturber
    """
    if not satellites:
        return -np.inf, [], -1

    theta_all = []
    for s in satellites:
        theta = np.log10(s["mass"] / s["distance"] ** 3)
        theta_all.append(theta)

    theta_all = np.array(theta_all)
    dominant_idx = np.argmax(theta_all)

    return float(theta_all[dominant_idx]), theta_all.tolist(), int(dominant_idx)


def compute_disk_halo_misalignment(
    L_disk, pos_dm, vel_dm, mass_dm, center, bulk_vel, R_max=None
):
    """
    Compute the angle between disk angular momentum and halo angular momentum.

    Parameters
    ----------
    L_disk : (3,) array - disk angular momentum unit vector
    pos_dm : (N, 3) - DM particle positions
    vel_dm : (N, 3) - DM particle velocities
    mass_dm : (N,) - DM particle masses
    center : (3,) - halo center
    bulk_vel : (3,) - halo bulk velocity
    R_max : float or None - maximum radius for halo L computation

    Returns
    -------
    angle_deg : float - misalignment angle in degrees
    L_halo : (3,) array - halo angular momentum unit vector
    """
    pos_c = pos_dm - center
    vel_c = vel_dm - bulk_vel

    if R_max is not None:
        r = np.linalg.norm(pos_c, axis=1)
        mask = r < R_max
        pos_c = pos_c[mask]
        vel_c = vel_c[mask]
        mass_dm = mass_dm[mask]

    if len(mass_dm) < 100:
        return np.nan, np.zeros(3)

    # Compute halo angular momentum
    L_halo = np.zeros(3)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        L_halo[i] = np.sum(
            mass_dm * (pos_c[:, j] * vel_c[:, k] - pos_c[:, k] * vel_c[:, j])
        )

    L_halo_norm = np.linalg.norm(L_halo)
    if L_halo_norm > 0:
        L_halo = L_halo / L_halo_norm
    else:
        return np.nan, np.zeros(3)

    # Angle between disk and halo
    cos_angle = np.clip(np.dot(L_disk, L_halo), -1, 1)
    angle_deg = np.degrees(np.arccos(np.abs(cos_angle)))  # [0, 90] degrees

    return float(angle_deg), L_halo


def compute_halo_shape(pos_dm, mass_dm, center, R_max):
    """
    Compute dark matter halo shape from the moment of inertia tensor.

    Parameters
    ----------
    pos_dm : (N, 3) - DM positions
    mass_dm : (N,) - DM masses
    center : (3,) - halo center
    R_max : float - radius for shape computation (kpc)

    Returns
    -------
    axis_ratios : dict with 'b_over_a', 'c_over_a' (c < b < a)
    eigenvectors : (3, 3) - principal axis directions (columns)
    triaxiality : float - T = (a^2 - b^2) / (a^2 - c^2)
    """
    pos_c = pos_dm - center
    r = np.linalg.norm(pos_c, axis=1)
    mask = r < R_max

    if np.sum(mask) < 100:
        return {"b_over_a": np.nan, "c_over_a": np.nan}, np.eye(3), np.nan

    pos_sel = pos_c[mask]
    mass_sel = mass_dm[mask]

    # Iterative determination of shape (reduced inertia tensor)
    # Following Zemp et al. (2011)
    for iteration in range(5):
        # Compute inertia tensor
        I = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                I[i, j] = np.sum(mass_sel * pos_sel[:, i] * pos_sel[:, j])
        I /= np.sum(mass_sel)

        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(I)

        # Sort: largest eigenvalue first
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Axis lengths proportional to sqrt(eigenvalues)
        axes = np.sqrt(np.maximum(eigenvalues, 0))

        if axes[0] == 0:
            break

        # For iterative refinement: transform to ellipsoidal coordinates
        # and reselect within ellipsoidal radius
        if iteration < 4:
            q = axes / axes[0]  # Axis ratios
            q[q < 0.1] = 0.1  # Prevent singularity
            pos_ell = pos_c @ eigenvectors  # Rotate to principal axes
            r_ell = np.sqrt(
                (pos_ell[:, 0] / 1.0) ** 2
                + (pos_ell[:, 1] / max(q[1], 0.1)) ** 2
                + (pos_ell[:, 2] / max(q[2], 0.1)) ** 2
            )
            mask = r_ell < R_max / axes[0]
            if np.sum(mask) < 100:
                mask = r < R_max
            pos_sel = pos_c[mask]
            mass_sel = mass_dm[mask]

    if axes[0] > 0:
        b_over_a = axes[1] / axes[0]
        c_over_a = axes[2] / axes[0]
    else:
        b_over_a = 1.0
        c_over_a = 1.0

    # Triaxiality parameter
    if axes[0] ** 2 - axes[2] ** 2 > 0:
        triaxiality = (axes[0] ** 2 - axes[1] ** 2) / (axes[0] ** 2 - axes[2] ** 2)
    else:
        triaxiality = 0.0

    return (
        {"b_over_a": float(b_over_a), "c_over_a": float(c_over_a)},
        eigenvectors,
        float(triaxiality),
    )


def find_pericentric_passages(tree_data, host_id, min_sat_mass=1e9, lookback_gyr=4.0):
    """
    Find satellite pericentric passages from merger tree data.

    This is a simplified version that works with the SubLink tree output.
    In practice, we need to trace satellites backward in time and identify
    their closest approach to the host.

    Parameters
    ----------
    tree_data : dict - merger tree data from API
    host_id : int - subhalo ID of the host galaxy
    min_sat_mass : float - minimum satellite mass (Msun)
    lookback_gyr : float - how far back to look (Gyr)

    Returns
    -------
    passages : list of dict with:
        'sat_mass' : float (Msun)
        'peri_distance' : float (kpc)
        'time_since_peri' : float (Gyr)
        'sat_id' : int
        'snap' : int
    """
    # This would be implemented using actual merger tree traversal
    # For now, return placeholder structure
    return []


def compute_all_tidal_metrics(host_info, satellites, dm_particles=None, disk_L=None):
    """
    Compute all tidal environment metrics for a host galaxy.

    Parameters
    ----------
    host_info : dict with 'mass', 'stellar_mass', 'center', 'vel', 'R200'
    satellites : list of dicts with satellite properties
    dm_particles : dict with 'pos', 'vel', 'mass' or None
    disk_L : (3,) angular momentum vector or None

    Returns
    -------
    metrics : dict with all tidal environment quantities
    """
    metrics = {}

    # Tidal strength
    Q_tidal, Q_individual = compute_tidal_strength(
        host_info["mass"], satellites, R_host=host_info.get("R200")
    )
    metrics["Q_tidal"] = Q_tidal
    metrics["n_satellites"] = len(satellites)

    if satellites:
        metrics["Q_dominant"] = max(Q_individual)

        # Dominant perturber info
        theta_max, theta_all, dom_idx = compute_tidal_index(
            host_info["mass"], satellites
        )
        metrics["theta_max"] = theta_max
        metrics["dominant_sat_mass"] = satellites[dom_idx]["mass"]
        metrics["dominant_sat_distance"] = satellites[dom_idx]["distance"]

        # Nearest satellite
        distances = [s["distance"] for s in satellites]
        nearest_idx = np.argmin(distances)
        metrics["nearest_sat_distance"] = satellites[nearest_idx]["distance"]
        metrics["nearest_sat_mass"] = satellites[nearest_idx]["mass"]
    else:
        metrics["Q_dominant"] = 0.0
        metrics["theta_max"] = -np.inf
        metrics["dominant_sat_mass"] = 0.0
        metrics["dominant_sat_distance"] = np.inf
        metrics["nearest_sat_distance"] = np.inf
        metrics["nearest_sat_mass"] = 0.0

    # Disk-halo misalignment (if DM particles available)
    if dm_particles is not None and disk_L is not None:
        angle, L_halo = compute_disk_halo_misalignment(
            disk_L,
            dm_particles["pos"],
            dm_particles["vel"],
            dm_particles["mass"],
            host_info["center"],
            host_info["vel"],
            R_max=host_info.get("R200"),
        )
        metrics["disk_halo_angle_deg"] = angle
        metrics["L_halo"] = L_halo.tolist()

        # Halo shape
        axis_ratios, eigvecs, triax = compute_halo_shape(
            dm_particles["pos"],
            dm_particles["mass"],
            host_info["center"],
            host_info.get("R200", 200),
        )
        metrics["halo_b_over_a"] = axis_ratios["b_over_a"]
        metrics["halo_c_over_a"] = axis_ratios["c_over_a"]
        metrics["halo_triaxiality"] = triax

    return metrics
