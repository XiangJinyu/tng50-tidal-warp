"""
Warp measurement and fitting routines for disk galaxies.

This module implements the warp quantification methodology:
1. Define disk plane from inner stellar disk angular momentum
2. Transform to disk-centered coordinates
3. Measure vertical displacement as function of (R, phi)
4. Fit Fourier modes (primarily m=1) to extract warp parameters
5. Classify warp morphology (S-type, U-type, flat)

References:
- Briggs (1990) ApJ 352, 15 - "Rules" of warp behavior
- Garcia-Ruiz et al. (2002) A&A 387, 735 - HI warp observations
- Gomez et al. (2017) MNRAS 465, 3446 - Warp in simulations
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import binned_statistic_2d, binned_statistic
import warnings


def compute_angular_momentum(pos, vel, mass):
    """
    Compute total angular momentum vector.

    Parameters
    ----------
    pos : (N, 3) array - positions relative to center
    vel : (N, 3) array - velocities relative to bulk velocity
    mass : (N,) array - particle masses

    Returns
    -------
    L : (3,) array - angular momentum vector (normalized)
    """
    L = np.zeros(3)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        L[i] = np.sum(mass * (pos[:, j] * vel[:, k] - pos[:, k] * vel[:, j]))
    L_norm = np.linalg.norm(L)
    if L_norm > 0:
        return L / L_norm
    return np.array([0.0, 0.0, 1.0])


def rotation_matrix_to_z(vec):
    """
    Compute rotation matrix that aligns vec with z-axis.

    Parameters
    ----------
    vec : (3,) array - unit vector to align with z

    Returns
    -------
    R : (3, 3) rotation matrix
    """
    vec = vec / np.linalg.norm(vec)
    z = np.array([0.0, 0.0, 1.0])

    if np.allclose(vec, z):
        return np.eye(3)
    if np.allclose(vec, -z):
        return np.diag([1.0, -1.0, -1.0])

    v = np.cross(vec, z)
    s = np.linalg.norm(v)
    c = np.dot(vec, z)

    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    R = np.eye(3) + vx + np.dot(vx, vx) * (1 - c) / (s * s)
    return R


def transform_to_disk_frame(pos, vel, mass, center, bulk_vel, inner_radius_frac=0.3):
    """
    Transform particle positions/velocities to disk-centered frame.

    The disk plane is defined by the angular momentum of particles
    within the inner fraction of the disk.

    Parameters
    ----------
    pos : (N, 3) array - particle positions (physical kpc)
    vel : (N, 3) array - particle velocities (km/s)
    mass : (N,) array - particle masses (Msun)
    center : (3,) array - galaxy center position
    bulk_vel : (3,) array - galaxy bulk velocity
    inner_radius_frac : float - fraction of max radius for inner disk

    Returns
    -------
    pos_disk : (N, 3) - positions in disk frame
    vel_disk : (N, 3) - velocities in disk frame
    L_disk : (3,) - angular momentum direction (in original frame)
    R_cyl : (N,) - cylindrical radii
    phi : (N,) - azimuthal angles
    z_disk : (N,) - heights above disk plane
    """
    # Center positions and velocities
    pos_c = pos - center
    vel_c = vel - bulk_vel

    # Compute radii
    r = np.linalg.norm(pos_c, axis=1)

    # Define inner disk
    r_max = np.percentile(r, 95)  # Avoid outliers
    inner_mask = r < inner_radius_frac * r_max

    if np.sum(inner_mask) < 100:
        # Fall back to larger radius
        inner_mask = r < 0.5 * r_max

    # Compute angular momentum of inner disk
    L_disk = compute_angular_momentum(
        pos_c[inner_mask], vel_c[inner_mask], mass[inner_mask]
    )

    # Rotation matrix: align disk L with z-axis
    R = rotation_matrix_to_z(L_disk)

    # Apply rotation
    pos_disk = np.dot(pos_c, R.T)
    vel_disk = np.dot(vel_c, R.T)

    # Cylindrical coordinates
    R_cyl = np.sqrt(pos_disk[:, 0] ** 2 + pos_disk[:, 1] ** 2)
    phi = np.arctan2(pos_disk[:, 1], pos_disk[:, 0])  # [-pi, pi]
    z_disk = pos_disk[:, 2]

    return pos_disk, vel_disk, L_disk, R_cyl, phi, z_disk


def measure_warp_profile(
    R_cyl,
    phi,
    z,
    mass,
    n_radial_bins=20,
    n_azimuthal_bins=12,
    min_particles_per_bin=50,
    r_min_frac=0.0,
    r_max_frac=1.0,
    r_max_kpc=None,
):
    """
    Measure the warp profile by fitting m=1 Fourier mode to z(R, phi).

    Parameters
    ----------
    R_cyl : (N,) array - cylindrical radii (kpc)
    phi : (N,) array - azimuthal angles (rad)
    z : (N,) array - heights above disk midplane (kpc)
    mass : (N,) array - particle masses
    n_radial_bins : int
    n_azimuthal_bins : int
    min_particles_per_bin : int
    r_min_frac, r_max_frac : float - radial range as fraction of max R
    r_max_kpc : float or None - if set, use this as max radius (kpc)

    Returns
    -------
    warp_profile : dict with keys:
        'r_bins' : (n_r,) bin centers in kpc
        'A1' : (n_r,) amplitude of m=1 mode (kpc)
        'phi1' : (n_r,) phase of m=1 mode (rad)
        'A2' : (n_r,) amplitude of m=2 mode (kpc)
        'phi2' : (n_r,) phase of m=2 mode (rad)
        'z_mean' : (n_r,) mean z in each radial bin
        'z_rms' : (n_r,) rms z (disk thickness) in each bin
        'n_particles' : (n_r,) particle counts per radial bin
        'z_2d' : (n_r, n_phi) median z in 2D bins
    """
    # Determine radial range
    # Use 99.5th percentile to include outer disk where warps live
    r_995 = np.percentile(R_cyl, 99.5)
    r_50 = np.median(R_cyl)
    if r_max_kpc is not None:
        r_max = r_max_kpc
    else:
        r_max = r_995 * r_max_frac
    r_min = r_995 * r_min_frac

    # Create radial bins
    r_edges = np.linspace(r_min, r_max, n_radial_bins + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    # Azimuthal bins
    phi_edges = np.linspace(-np.pi, np.pi, n_azimuthal_bins + 1)
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])

    # Initialize output arrays
    A1 = np.full(n_radial_bins, np.nan)
    phi1 = np.full(n_radial_bins, np.nan)
    A2 = np.full(n_radial_bins, np.nan)
    phi2 = np.full(n_radial_bins, np.nan)
    z_mean = np.full(n_radial_bins, np.nan)
    z_rms = np.full(n_radial_bins, np.nan)
    n_particles = np.zeros(n_radial_bins, dtype=int)
    z_2d = np.full((n_radial_bins, n_azimuthal_bins), np.nan)

    for i in range(n_radial_bins):
        r_mask = (R_cyl >= r_edges[i]) & (R_cyl < r_edges[i + 1])
        n_in_bin = np.sum(r_mask)
        n_particles[i] = n_in_bin

        # Use adaptive threshold: allow fewer particles in outer bins
        # but require at least 20 for meaningful statistics
        adaptive_min = max(20, min(min_particles_per_bin, n_in_bin // 2))
        if n_in_bin < 20:
            continue

        z_bin = z[r_mask]
        phi_bin = phi[r_mask]
        mass_bin = mass[r_mask]

        # Mass-weighted mean z
        z_mean[i] = np.average(z_bin, weights=mass_bin)
        z_rms[i] = np.sqrt(np.average((z_bin - z_mean[i]) ** 2, weights=mass_bin))

        # 2D binning for visualization
        for j in range(n_azimuthal_bins):
            phi_mask = (phi_bin >= phi_edges[j]) & (phi_bin < phi_edges[j + 1])
            if np.sum(phi_mask) >= 5:
                z_2d[i, j] = np.median(z_bin[phi_mask])

        # Fourier decomposition: z(phi) = sum_m [A_m * sin(m*phi - phi_m)]
        # Equivalent to: z(phi) = sum_m [a_m * cos(m*phi) + b_m * sin(m*phi)]
        # where A_m = sqrt(a_m^2 + b_m^2), phi_m = arctan2(a_m, b_m)

        # m=1 mode (the warp mode)
        a1 = 2 * np.average(z_bin * np.cos(phi_bin), weights=mass_bin)
        b1 = 2 * np.average(z_bin * np.sin(phi_bin), weights=mass_bin)
        A1[i] = np.sqrt(a1**2 + b1**2)
        phi1[i] = np.arctan2(b1, a1)

        # m=2 mode (saddle/breathing mode)
        a2 = 2 * np.average(z_bin * np.cos(2 * phi_bin), weights=mass_bin)
        b2 = 2 * np.average(z_bin * np.sin(2 * phi_bin), weights=mass_bin)
        A2[i] = np.sqrt(a2**2 + b2**2)
        phi2[i] = np.arctan2(b2, a2)

    return {
        "r_bins": r_centers,
        "r_edges": r_edges,
        "A1": A1,
        "phi1": phi1,
        "A2": A2,
        "phi2": phi2,
        "z_mean": z_mean,
        "z_rms": z_rms,
        "n_particles": n_particles,
        "z_2d": z_2d,
        "phi_centers": phi_centers,
    }


def compute_warp_parameters(warp_profile, disk_scale_length=None):
    """
    Extract summary warp parameters from the profile.

    Parameters
    ----------
    warp_profile : dict from measure_warp_profile()
    disk_scale_length : float or None (kpc) - if provided, used for normalization

    Returns
    -------
    params : dict with:
        'A1_max' : maximum m=1 amplitude (kpc)
        'R_A1_max' : radius of max m=1 amplitude (kpc)
        'A1_outer' : mean m=1 amplitude in outer 30% of disk (kpc)
        'warp_onset_R' : radius where warp starts to grow (kpc)
        'line_of_nodes_twist' : total twist of line-of-nodes (rad)
        'warp_type' : 'S' or 'U' or 'flat' or 'complex'
        'A1_to_thickness_ratio' : warp amplitude / disk thickness
        'integrated_warp' : integral of A1(R) * R dR (kpc^2)
        'is_warped' : bool - whether galaxy is significantly warped
    """
    r = warp_profile["r_bins"]
    A1 = warp_profile["A1"]
    phi1 = warp_profile["phi1"]
    z_rms = warp_profile["z_rms"]
    n_part = warp_profile["n_particles"]

    # Mask bins with enough particles
    valid = (~np.isnan(A1)) & (n_part > 0)
    if np.sum(valid) < 3:
        return _empty_warp_params()

    r_v = r[valid]
    A1_v = A1[valid]
    phi1_v = phi1[valid]
    z_rms_v = z_rms[valid]

    # Maximum warp amplitude
    idx_max = np.argmax(A1_v)
    A1_max = A1_v[idx_max]
    R_A1_max = r_v[idx_max]

    # Outer disk warp
    r_outer_thresh = r_v[-1] * 0.7
    outer_mask = r_v >= r_outer_thresh
    if np.sum(outer_mask) > 0:
        A1_outer = np.mean(A1_v[outer_mask])
    else:
        A1_outer = A1_max

    # Warp onset radius (where A1 first exceeds 2*noise level)
    # Noise estimate: use inner disk A1 as baseline
    inner_mask = r_v < r_v[-1] * 0.3
    if np.sum(inner_mask) >= 2:
        A1_noise = np.mean(A1_v[inner_mask])
    else:
        A1_noise = np.min(A1_v)

    warp_threshold = max(2 * A1_noise, 0.1)  # At least 100 pc
    onset_mask = A1_v > warp_threshold
    if np.any(onset_mask):
        warp_onset_R = r_v[onset_mask][0]
    else:
        warp_onset_R = r_v[-1]  # No clear onset

    # Line-of-nodes twist
    # Unwrap phase to handle 2pi jumps
    phi1_unwrapped = np.unwrap(phi1_v)
    twist = np.abs(phi1_unwrapped[-1] - phi1_unwrapped[0])

    # Warp classification
    # S-type: A1 increases monotonically outward, phi1 roughly constant
    # U-type: z_mean is systematically offset (bowl-shape)
    # Determine by checking z_mean profile and A1 growth

    z_mean = warp_profile["z_mean"]
    z_mean_v = z_mean[valid]

    warp_type = classify_warp(r_v, A1_v, phi1_v, z_mean_v, z_rms_v)

    # Warp amplitude to thickness ratio
    if np.nanmean(z_rms_v) > 0:
        A1_to_thick = A1_max / np.nanmean(z_rms_v)
    else:
        A1_to_thick = 0.0

    # Integrated warp (moment of warp)
    dr = np.diff(r_v)
    if len(dr) > 0:
        integrated = np.sum(A1_v[:-1] * r_v[:-1] * dr)
    else:
        integrated = 0.0

    # Is the galaxy significantly warped?
    # Criterion: A1_max > 0.5 kpc AND A1_max > 3 * mean inner disk thickness
    mean_inner_thickness = (
        np.nanmean(z_rms_v[r_v < r_v[-1] * 0.5]) if np.any(r_v < r_v[-1] * 0.5) else 0.5
    )
    is_warped = (A1_max > 0.5) and (A1_max > 2 * mean_inner_thickness)

    return {
        "A1_max": float(A1_max),
        "R_A1_max": float(R_A1_max),
        "A1_outer": float(A1_outer),
        "warp_onset_R": float(warp_onset_R),
        "line_of_nodes_twist": float(twist),
        "warp_type": warp_type,
        "A1_to_thickness_ratio": float(A1_to_thick),
        "integrated_warp": float(integrated),
        "is_warped": bool(is_warped),
        "A1_noise_level": float(A1_noise),
    }


def classify_warp(r, A1, phi1, z_mean, z_rms):
    """
    Classify warp morphology.

    S-type: Classic integral-sign warp. Disk bends up on one side, down on other.
            A1 increases outward, phi1 approximately constant.
    U-type: Bowl/cup-shape. Disk bends in same direction on both sides.
            z_mean systematically offset outward.
    Flat: No significant warp. A1 consistently small.
    Complex: Doesn't fit simple categories.

    Returns
    -------
    str : 'S', 'U', 'flat', or 'complex'
    """
    # Threshold for significance
    mean_thickness = np.nanmean(z_rms)
    if mean_thickness <= 0:
        return "flat"

    max_A1 = np.nanmax(A1)

    # Flat criterion
    if max_A1 < 1.5 * mean_thickness:
        return "flat"

    # Check if A1 grows outward (S-type tendency)
    n = len(r)
    if n < 4:
        return "complex"

    half = n // 2
    inner_A1 = np.nanmean(A1[:half])
    outer_A1 = np.nanmean(A1[half:])

    # Check line-of-nodes stability
    phi1_unwrapped = np.unwrap(phi1)
    phi1_range = np.nanmax(phi1_unwrapped) - np.nanmin(phi1_unwrapped)

    # S-type: outer > inner, relatively stable line of nodes
    if outer_A1 > 2 * inner_A1 and phi1_range < np.pi:
        return "S"

    # U-type: check if z_mean has consistent sign outward
    outer_z_mean = z_mean[half:]
    valid_z = outer_z_mean[~np.isnan(outer_z_mean)]
    if len(valid_z) > 1:
        if np.all(valid_z > mean_thickness) or np.all(valid_z < -mean_thickness):
            return "U"

    # Check for S-type with twisting
    if outer_A1 > 2 * inner_A1:
        return "S"

    return "complex"


def _empty_warp_params():
    """Return empty warp parameters dict for unresolvable cases."""
    return {
        "A1_max": 0.0,
        "R_A1_max": 0.0,
        "A1_outer": 0.0,
        "warp_onset_R": 0.0,
        "line_of_nodes_twist": 0.0,
        "warp_type": "flat",
        "A1_to_thickness_ratio": 0.0,
        "integrated_warp": 0.0,
        "is_warped": False,
        "A1_noise_level": 0.0,
    }


def _select_disk_particles(R_cyl, z, mass, n_sigma=3.0, n_radial_bins=10):
    """
    Select disk particles by removing those too far from the midplane.

    Uses adaptive z-height cut: in each radial bin, compute the rms z-height
    and keep particles within n_sigma * z_rms. This accounts for the fact
    that warp itself displaces the midplane.

    Parameters
    ----------
    R_cyl : (N,) cylindrical radii
    z : (N,) heights above nominal disk plane
    mass : (N,) masses
    n_sigma : float - number of sigma for the cut
    n_radial_bins : int - number of radial bins for adaptive cut

    Returns
    -------
    mask : (N,) bool array
    """
    N = len(R_cyl)
    mask = np.ones(N, dtype=bool)

    r_max = np.percentile(R_cyl, 99.5)
    r_edges = np.linspace(0, r_max, n_radial_bins + 1)

    for i in range(n_radial_bins):
        in_bin = (R_cyl >= r_edges[i]) & (R_cyl < r_edges[i + 1])
        if np.sum(in_bin) < 20:
            continue

        z_bin = z[in_bin]

        # Iterative sigma clipping (2 iterations)
        z_med = np.median(z_bin)
        z_mad = np.median(np.abs(z_bin - z_med))
        z_sigma = 1.4826 * z_mad  # MAD to sigma

        if z_sigma < 0.01:  # Very thin, use absolute threshold
            z_sigma = 0.1

        # Second pass
        good = np.abs(z_bin - z_med) < 4 * z_sigma
        if np.sum(good) > 10:
            z_med2 = np.median(z_bin[good])
            z_mad2 = np.median(np.abs(z_bin[good] - z_med2))
            z_sigma2 = 1.4826 * z_mad2
            if z_sigma2 > 0.01:
                z_sigma = z_sigma2
                z_med = z_med2

        # Apply cut
        bad = in_bin & (np.abs(z - z_med) > n_sigma * z_sigma)
        mask[bad] = False

    return mask


def measure_warp_full(
    pos,
    vel,
    mass,
    center,
    bulk_vel,
    inner_radius_frac=0.3,
    n_radial_bins=20,
    n_azimuthal_bins=12,
    min_particles_per_bin=50,
    r_max_kpc=None,
):
    """
    Full warp measurement pipeline for a single galaxy.

    Combines coordinate transformation, profile measurement,
    and parameter extraction.

    Parameters
    ----------
    pos, vel, mass : particle data
    center, bulk_vel : galaxy center and velocity
    Other params: see individual function docs

    Returns
    -------
    warp_profile : dict - full radial warp profile
    warp_params : dict - summary parameters
    disk_info : dict - disk geometry info (L_disk, etc.)
    """
    # Transform to disk frame
    pos_disk, vel_disk, L_disk, R_cyl, phi, z_disk = transform_to_disk_frame(
        pos, vel, mass, center, bulk_vel, inner_radius_frac
    )

    # Apply disk selection: keep particles near the disk plane
    # Use iterative sigma-clipping based on local z-height
    # This removes halo/bulge contamination
    disk_mask = _select_disk_particles(R_cyl, z_disk, mass, n_sigma=3.0)

    R_cyl_d = R_cyl[disk_mask]
    phi_d = phi[disk_mask]
    z_disk_d = z_disk[disk_mask]
    mass_d = mass[disk_mask]

    # Measure warp profile
    warp_profile = measure_warp_profile(
        R_cyl_d,
        phi_d,
        z_disk_d,
        mass_d,
        n_radial_bins=n_radial_bins,
        n_azimuthal_bins=n_azimuthal_bins,
        min_particles_per_bin=min_particles_per_bin,
        r_max_kpc=r_max_kpc,
    )

    # Extract summary parameters
    warp_params = compute_warp_parameters(warp_profile)

    # Disk info
    disk_info = {
        "L_disk": L_disk.tolist(),
        "n_particles_total": len(mass),
        "n_particles_disk": int(np.sum(disk_mask)),
        "disk_fraction": float(np.sum(disk_mask) / len(mass)),
        "R_95": float(np.percentile(R_cyl_d, 95)),
        "z_rms_total": float(np.sqrt(np.average(z_disk_d**2, weights=mass_d))),
    }

    return warp_profile, warp_params, disk_info


# ---- Testing with synthetic data ----


def generate_synthetic_warped_disk(
    n_particles=100000,
    disk_scale_R=5.0,  # kpc
    disk_scale_z=0.3,  # kpc
    warp_amplitude=2.0,  # kpc
    warp_onset_R=8.0,  # kpc
    warp_phi0=0.0,  # rad
    warp_type="S",
    seed=42,
):
    """
    Generate synthetic warped disk for testing the measurement pipeline.

    Parameters
    ----------
    n_particles : int
    disk_scale_R : float - exponential disk scale length (kpc)
    disk_scale_z : float - disk scale height (kpc)
    warp_amplitude : float - max warp displacement (kpc)
    warp_onset_R : float - radius where warp starts (kpc)
    warp_phi0 : float - warp line of nodes angle
    warp_type : 'S' or 'U'
    seed : int

    Returns
    -------
    pos : (N, 3) array
    vel : (N, 3) array
    mass : (N,) array
    truth : dict with input parameters
    """
    rng = np.random.default_rng(seed)

    # Exponential disk with extended outer region
    # Sample R from exponential disk (main body) + uniform extension (outer disk)
    R_max = 6 * disk_scale_R  # ~30 kpc
    n_inner = int(0.7 * n_particles)
    n_outer = n_particles - n_inner

    # Inner disk: exponential profile
    R_inner = rng.exponential(disk_scale_R, n_inner * 3)
    R_inner = R_inner[R_inner < R_max][:n_inner]
    while len(R_inner) < n_inner:
        extra = rng.exponential(disk_scale_R, (n_inner - len(R_inner)) * 3)
        extra = extra[extra < R_max]
        R_inner = np.concatenate([R_inner, extra])
    R_inner = R_inner[:n_inner]

    # Outer disk: uniform between 2*R_d and R_max to ensure enough particles for warp
    R_outer = rng.uniform(2 * disk_scale_R, R_max, n_outer)

    R = np.concatenate([R_inner, R_outer])

    phi = rng.uniform(-np.pi, np.pi, n_particles)
    z0 = rng.standard_normal(n_particles) * disk_scale_z

    # Apply warp
    # Use a saturating model: A(R) = A_max * tanh((R - R_onset) / R_scale)
    # Reaches ~A_max at R_onset + 2*R_scale
    warp_scale = 2.0 * disk_scale_R  # ~10 kpc for default
    if warp_type == "S":
        # S-type: z_warp = A(R) * sin(phi - phi0)
        A_R = np.where(
            R > warp_onset_R,
            warp_amplitude * np.tanh((R - warp_onset_R) / warp_scale),
            0.0,
        )
        z_warp = A_R * np.sin(phi - warp_phi0)
    elif warp_type == "U":
        # U-type: z_warp = A(R) (same sign everywhere)
        A_R = np.where(
            R > warp_onset_R,
            warp_amplitude * np.tanh((R - warp_onset_R) / warp_scale),
            0.0,
        )
        z_warp = A_R  # All positive
    else:
        z_warp = 0.0

    z = z0 + z_warp

    # Convert to Cartesian
    x = R * np.cos(phi)
    y = R * np.sin(phi)

    pos = np.column_stack([x, y, z])

    # Simple circular velocities (V_c ~ 220 km/s)
    V_c = 220.0  # km/s
    vx = -V_c * np.sin(phi) + rng.normal(0, 20, n_particles)
    vy = V_c * np.cos(phi) + rng.normal(0, 20, n_particles)
    vz = rng.normal(0, 15, n_particles)
    vel = np.column_stack([vx, vy, vz])

    mass = np.ones(n_particles)

    truth = {
        "warp_amplitude": warp_amplitude,
        "warp_onset_R": warp_onset_R,
        "warp_phi0": warp_phi0,
        "warp_type": warp_type,
        "disk_scale_R": disk_scale_R,
        "disk_scale_z": disk_scale_z,
        "n_particles": n_particles,
    }

    return pos, vel, mass, truth


def validate_warp_measurement(verbose=True):
    """
    Run validation tests on synthetic data with known warp properties.

    Tests:
    1. S-type warp recovery
    2. U-type warp recovery
    3. Flat disk (no warp)
    4. Weak warp detection threshold
    5. Different orientations

    Returns
    -------
    results : dict with test outcomes
    """
    results = {}

    # Test 1: S-type warp
    if verbose:
        print("Test 1: S-type warp recovery...")
    pos, vel, mass, truth = generate_synthetic_warped_disk(
        n_particles=200000,
        warp_amplitude=2.0,
        warp_onset_R=8.0,
        warp_phi0=0.0,
        warp_type="S",
        seed=42,
    )
    center = np.zeros(3)
    bulk_vel = np.zeros(3)
    profile, params, info = measure_warp_full(pos, vel, mass, center, bulk_vel)

    results["S_type"] = {
        "input_amplitude": truth["warp_amplitude"],
        "measured_A1_max": params["A1_max"],
        "amplitude_error_frac": abs(params["A1_max"] - truth["warp_amplitude"])
        / truth["warp_amplitude"],
        "classified_type": params["warp_type"],
        "is_warped": params["is_warped"],
        "onset_R": params["warp_onset_R"],
    }
    if verbose:
        print(f"  Input amplitude: {truth['warp_amplitude']:.2f} kpc")
        print(f"  Measured A1_max: {params['A1_max']:.2f} kpc")
        print(f"  Type: {params['warp_type']} (expected: S)")
        print(f"  Is warped: {params['is_warped']}")

    # Test 2: Flat disk
    if verbose:
        print("\nTest 2: Flat disk (no warp)...")
    pos, vel, mass, truth = generate_synthetic_warped_disk(
        n_particles=200000, warp_amplitude=0.0, warp_type="S", seed=43
    )
    profile, params, info = measure_warp_full(pos, vel, mass, center, bulk_vel)

    results["flat"] = {
        "measured_A1_max": params["A1_max"],
        "classified_type": params["warp_type"],
        "is_warped": params["is_warped"],
    }
    if verbose:
        print(f"  Measured A1_max: {params['A1_max']:.4f} kpc")
        print(f"  Type: {params['warp_type']} (expected: flat)")
        print(f"  Is warped: {params['is_warped']} (expected: False)")

    # Test 3: Weak warp
    if verbose:
        print("\nTest 3: Weak warp (0.5 kpc amplitude)...")
    pos, vel, mass, truth = generate_synthetic_warped_disk(
        n_particles=200000, warp_amplitude=0.5, warp_onset_R=8.0, warp_type="S", seed=44
    )
    profile, params, info = measure_warp_full(pos, vel, mass, center, bulk_vel)

    results["weak"] = {
        "input_amplitude": truth["warp_amplitude"],
        "measured_A1_max": params["A1_max"],
        "classified_type": params["warp_type"],
        "is_warped": params["is_warped"],
    }
    if verbose:
        print(f"  Input amplitude: {truth['warp_amplitude']:.2f} kpc")
        print(f"  Measured A1_max: {params['A1_max']:.2f} kpc")
        print(f"  Is warped: {params['is_warped']}")

    # Test 4: Rotated disk (warp should still be detectable)
    if verbose:
        print("\nTest 4: Rotated disk (45 deg inclination)...")
    pos, vel, mass, truth = generate_synthetic_warped_disk(
        n_particles=200000, warp_amplitude=2.0, warp_onset_R=8.0, warp_type="S", seed=42
    )
    # Apply 45-degree rotation around x-axis
    theta = np.pi / 4
    Rx = np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ]
    )
    pos_rot = np.dot(pos, Rx.T)
    vel_rot = np.dot(vel, Rx.T)
    profile, params, info = measure_warp_full(pos_rot, vel_rot, mass, center, bulk_vel)

    results["rotated"] = {
        "input_amplitude": truth["warp_amplitude"],
        "measured_A1_max": params["A1_max"],
        "amplitude_error_frac": abs(params["A1_max"] - truth["warp_amplitude"])
        / truth["warp_amplitude"],
        "is_warped": params["is_warped"],
    }
    if verbose:
        print(f"  Input amplitude: {truth['warp_amplitude']:.2f} kpc")
        print(f"  Measured A1_max: {params['A1_max']:.2f} kpc")
        print(f"  Error: {results['rotated']['amplitude_error_frac'] * 100:.1f}%")
        print(f"  Is warped: {params['is_warped']}")

    # Summary
    if verbose:
        print("\n" + "=" * 50)
        print("VALIDATION SUMMARY")
        print("=" * 50)
        all_pass = True

        # Check S-type recovery
        s_ok = (
            results["S_type"]["amplitude_error_frac"] < 0.3
            and results["S_type"]["is_warped"]
        )
        print(f"  S-type warp recovery: {'PASS' if s_ok else 'FAIL'}")
        all_pass &= s_ok

        # Check flat disk
        f_ok = not results["flat"]["is_warped"]
        print(f"  Flat disk detection:  {'PASS' if f_ok else 'FAIL'}")
        all_pass &= f_ok

        # Check rotation invariance
        r_ok = (
            results["rotated"]["amplitude_error_frac"] < 0.3
            and results["rotated"]["is_warped"]
        )
        print(f"  Rotation invariance:  {'PASS' if r_ok else 'FAIL'}")
        all_pass &= r_ok

        print(f"\n  Overall: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")

    return results


if __name__ == "__main__":
    results = validate_warp_measurement(verbose=True)
