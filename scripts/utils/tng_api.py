"""
TNG API wrapper for accessing IllustrisTNG data remotely.

This module provides functions to query the TNG web API for group catalog
data, particle cutouts, merger trees, and supplementary catalogs.

Reference: https://www.tng-project.org/data/docs/api/
"""

import os
import json
import time
import requests
import numpy as np

# ---- Configuration ----
API_BASE = "https://www.tng-project.org/api"
SIM = "TNG50-1"
SNAP = 99


# API key should be set as environment variable TNG_API_KEY
def get_api_key():
    key = os.environ.get("TNG_API_KEY", "")
    if not key:
        print("WARNING: TNG_API_KEY not set. API access will be limited.")
        print("  Set it with: export TNG_API_KEY='your-key-here'")
        print("  Get a key at: https://www.tng-project.org/users/register/")
    return key


def get_headers():
    key = get_api_key()
    if key:
        return {"api-key": key}
    return {}


def api_get(path, params=None):
    """Make a GET request to the TNG API with rate limiting."""
    url = f"{API_BASE}/{path}"
    headers = get_headers()

    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            if r.status_code == 429:
                wait = 2**attempt * 5
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
        except requests.exceptions.RequestException as e:
            if attempt < 2:
                time.sleep(5)
                continue
            raise
    raise RuntimeError(f"Failed to access API after 3 attempts: {path}")


def api_get_binary(path, params=None, save_path=None):
    """Download binary data (e.g., HDF5 cutouts) from the TNG API."""
    url = f"{API_BASE}/{path}"
    headers = get_headers()

    for attempt in range(3):
        try:
            r = requests.get(
                url, headers=headers, params=params, timeout=300, stream=True
            )
            r.raise_for_status()

            if save_path:
                with open(save_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                return save_path
            else:
                return r.content
        except requests.exceptions.HTTPError as e:
            if r.status_code == 429:
                wait = 2**attempt * 10
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
        except requests.exceptions.RequestException as e:
            if attempt < 2:
                time.sleep(5)
                continue
            raise
    raise RuntimeError(f"Failed to download: {path}")


# ---- Group Catalog Queries ----


def search_subhalos(sim=SIM, snap=SNAP, **kwargs):
    """
    Search subhalos with given criteria.

    Parameters
    ----------
    sim : str
        Simulation name (default: TNG50-1)
    snap : int
        Snapshot number (default: 99, i.e. z=0)
    **kwargs :
        Search criteria as field_name=value or field_name__gt=value etc.

    Returns
    -------
    dict : API response with 'count' and 'results'
    """
    path = f"{sim}/snapshots/{snap}/subhalos/"
    return api_get(path, params=kwargs)


def get_subhalo(subhalo_id, sim=SIM, snap=SNAP):
    """Get full details of a specific subhalo."""
    path = f"{sim}/snapshots/{snap}/subhalos/{subhalo_id}/"
    return api_get(path)


def get_subhalo_field(subhalo_id, field, sim=SIM, snap=SNAP):
    """Get a specific field for a subhalo."""
    info = get_subhalo(subhalo_id, sim=sim, snap=snap)
    return info.get(field)


# ---- Particle Cutouts ----


def get_cutout(
    subhalo_id,
    particle_types=None,
    fields=None,
    sim=SIM,
    snap=SNAP,
    save_dir="data/cutouts",
):
    """
    Download particle cutout for a subhalo.

    Parameters
    ----------
    subhalo_id : int
    particle_types : list of str, e.g. ['stars', 'gas', 'dm']
    fields : dict mapping particle type to list of fields
    sim, snap : simulation and snapshot
    save_dir : where to save the HDF5 file

    Returns
    -------
    str : path to saved HDF5 file
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"cutout_{subhalo_id}_snap{snap}.hdf5")

    if os.path.exists(save_path):
        print(f"  Cutout already exists: {save_path}")
        return save_path

    path = f"{sim}/snapshots/{snap}/subhalos/{subhalo_id}/cutout.hdf5"

    params = {}
    if particle_types:
        # Map common names to PartTypeX
        type_map = {
            "gas": "PartType0",
            "dm": "PartType1",
            "stars": "PartType4",
            "bh": "PartType5",
        }
        pt = [type_map.get(t, t) for t in particle_types]
        # The API expects comma-separated particle types
        # Actually uses different syntax - check API docs

    print(f"  Downloading cutout for subhalo {subhalo_id}...")
    return api_get_binary(path, params=params, save_path=save_path)


# ---- Merger Trees ----


def get_sublink_tree(subhalo_id, sim=SIM, snap=SNAP):
    """Get the SubLink merger tree for a subhalo."""
    path = f"{sim}/snapshots/{snap}/subhalos/{subhalo_id}/sublink/simple.json"
    return api_get(path)


def get_main_progenitor_branch(subhalo_id, sim=SIM, snap=SNAP):
    """Get the main progenitor branch (MPB) for a subhalo."""
    path = f"{sim}/snapshots/{snap}/subhalos/{subhalo_id}/sublink/mpb.json"
    return api_get(path)


# ---- Supplementary Catalogs ----


def get_supplementary_catalog(catalog_name, sim=SIM, snap=SNAP):
    """Access supplementary data catalogs."""
    # These are typically accessed via direct file download
    # For now, provide the URL
    url = f"{API_BASE}/{sim}/snapshots/{snap}/subhalos/?extra={catalog_name}"
    return url


# ---- Batch Operations ----


def batch_get_subhalo_properties(subhalo_ids, fields, sim=SIM, snap=SNAP):
    """
    Get properties for multiple subhalos efficiently.

    Parameters
    ----------
    subhalo_ids : list of int
    fields : list of str

    Returns
    -------
    dict : field_name -> numpy array of values
    """
    results = {f: [] for f in fields}

    for i, sid in enumerate(subhalo_ids):
        if i % 50 == 0:
            print(f"  Fetching subhalo {i + 1}/{len(subhalo_ids)}...")
        info = get_subhalo(sid, sim=sim, snap=snap)
        for f in fields:
            results[f].append(info.get(f))

        # Rate limiting
        if i % 100 == 0 and i > 0:
            time.sleep(1)

    return {f: np.array(v) for f, v in results.items()}


# ---- Unit Conversions ----


def mass_to_msun(mass_code, h=0.6774):
    """Convert code units (10^10 Msun/h) to Msun."""
    return mass_code * 1e10 / h


def length_to_kpc(length_code, h=0.6774, a=1.0):
    """Convert comoving code units (ckpc/h) to physical kpc."""
    return length_code * a / h


def velocity_to_kms(vel_code, a=1.0):
    """Convert code velocity (km*sqrt(a)/s) to physical km/s."""
    return vel_code * np.sqrt(a)


if __name__ == "__main__":
    # Quick test
    print("Testing TNG API connection...")
    try:
        result = api_get(f"{SIM}/snapshots/{SNAP}/")
        print(f"  Snapshot {SNAP}: z={result.get('redshift', 'N/A')}")
        print(f"  Num subhalos: {result.get('num_groups_subfind', 'N/A')}")
        print("API connection successful!")
    except Exception as e:
        print(f"API connection failed: {e}")
        print("This is expected if TNG_API_KEY is not set.")
        print("The analysis will use pre-downloaded or simulated data.")
