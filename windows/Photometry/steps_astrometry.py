# ---------------------------------------------------------------#
# Developed by Leila Sadeghi Ardestani. Last updated 11/29/2026  #
# In case of Inquiries please contact the following email        #
# email address :lsadeghi@ipm.ir                                 #
# github = https://github.com/exoplanetor                        #
# -------------------------------------------------------------- #
import numpy as np
import time
import json
import requests
from astropy.io import fits
import os
import io

def select_astrometric_candidates(
        sources,
        image_shape,
        fwhm,
        n_candidates=10,
        merge_factor=1.5,
        edge_factor=2.0
):
    if sources is None or len(sources) == 0:
        return None
    h, w = image_shape
    # ---------------------------------
    # Extract positions
    # ---------------------------------
    x = np.array(sources["x_centroid"])
    y = np.array(sources["y_centroid"])
    flux = (
        np.array(sources["flux"])
        if "flux" in sources.colnames
        else np.ones(len(sources))
    )
    # ---------------------------------
    # Remove edge sources
    # ---------------------------------
    edge_margin = edge_factor * fwhm
    good = (
        (x > edge_margin) &
        (x < w-edge_margin) &
        (y > edge_margin) &
        (y < h-edge_margin)
    )

    sources = sources[good]
    if len(sources) == 0:
        return None
    x = np.array(sources["x_centroid"])
    y = np.array(sources["y_centroid"])
    flux = np.array(sources["flux"])
    # ---------------------------------
    # Merge duplicate detections
    # ---------------------------------
    
    merge_radius = merge_factor * fwhm
    
    positions = np.column_stack((x, y))
    visited = np.zeros(len(sources), dtype=bool)
    keep = []
    
    for i in range(len(sources)):
    
        if visited[i]:
            continue
    
        # Start a group with star i
        group = [i]
        visited[i] = True
    
        changed = True
    
        # Expand the group until no more nearby stars are found
        while changed:
    
            changed = False
    
            for j in range(len(sources)):
    
                if visited[j]:
                    continue
    
                # Is star j close to ANY star already in the group?
                for k in group:
    
                    distance = np.linalg.norm(
                        positions[j] - positions[k]
                    )
    
                    if distance < merge_radius:
                        group.append(j)
                        visited[j] = True
                        changed = True
                        break
    
        # Keep only the brightest member of the group
        brightest = group[np.argmax(flux[group])]
        keep.append(brightest)
    
    sources = sources[keep]
    # ---------------------------------
    # Keep only reasonably bright stars
    # ---------------------------------
    
    flux = np.asarray(sources["flux"])
    
    max_flux = np.max(flux)
    
    bright = flux >= 0.05 * max_flux    # keep stars brighter than 5% of the brightest
    
    sources = sources[bright]
    
    # ---------------------------------
    # Rank astrometric candidates
    # ---------------------------------
    
    flux = np.asarray(sources["flux"])
    x = np.asarray(sources["x_centroid"])
    y = np.asarray(sources["y_centroid"])
    
    height, width = image_shape
    
    # -------------------------
    # Flux score
    # -------------------------
    flux_score = flux / max(np.max(flux), 1e-12)
    
    # -------------------------
    # Isolation score
    # -------------------------
    positions = np.column_stack((x, y))
    
    nearest = np.full(len(sources), np.inf)
    
    for i in range(len(sources)):
    
        d = np.sqrt(np.sum((positions - positions[i])**2, axis=1))
    
        d[i] = np.inf
    
        nearest[i] = np.min(d)
    
    isolation_score = nearest / max(np.max(nearest), 1e-12)
    
    # -------------------------
    # Edge score
    # -------------------------
    edge_distance = np.minimum.reduce([
        x,
        y,
        width - x,
        height - y
    ])
    
    edge_score = edge_distance / max(np.max(edge_distance), 1e-12)
    
    # -------------------------
    # Final score
    # -------------------------
    score = (
        0.30 * flux_score +
        0.40 * isolation_score +
        0.30 * edge_score
    )
    
    sources["astrometry_score"] = score
    
    idx = np.argsort(score)[::-1]
    
    sources = sources[idx]
    
    return sources[:n_candidates]

import matplotlib.pyplot as plt
from astropy.visualization import ZScaleInterval
def show_astrometric_candidates(
        image_data,
        candidates,
        title="Astrometric candidates"
):
    if candidates is None:
        print("No candidates to display")
        return
    interval = ZScaleInterval()
    vmin, vmax = interval.get_limits(image_data)
    plt.figure(figsize=(10,10))
    plt.imshow(
        image_data,
        cmap="gray",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )
    x = candidates["x_centroid"]
    y = candidates["y_centroid"]
    plt.scatter(
        x,
        y,
        s=150,
        facecolors="none",
        edgecolors="red"
    )
    for i, (xx, yy) in enumerate(zip(x, y), start=1):
        plt.text(
            xx + 20,
            yy + 20,
            str(i),
            color="yellow",
            fontsize=14
        )
    plt.title(title)
    plt.xlabel("X pixel")
    plt.ylabel("Y pixel")
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord
import astropy.units as u


def _prompt_single_star_coords(candidates, i):
    """
    Prompt for one star's RA/Dec, retrying on parse failure instead of
    crashing the whole entry session. Returns (ra_str, dec_str).
    """
    print(
        f"Star {i+1}: "
        f"x={candidates['x_centroid'][i]:.2f}, "
        f"y={candidates['y_centroid'][i]:.2f}"
    )
    while True:
        ra = input("RA: ").strip()
        dec = input("Dec: ").strip()
        try:
            SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
        except Exception as e:
            print(f"Could not parse that RA/Dec ({e}) — please re-enter this star.")
            continue
        return ra, dec


def enter_star_coordinates(candidates, min_stars=3):
    """
    Interactively collect RA/Dec for each candidate star, with:
      - per-star retry on invalid input (doesn't crash the session)
      - a summary review before committing
      - the ability to redo specific stars by number if something looks wrong

    Requires at least `min_stars` candidates (a 2-star fit is technically
    possible but not trustworthy; 3+ allows the fit quality check in
    create_manual_wcs to mean something).

    Returns a SkyCoord array, or None if there aren't enough candidates.
    """
    n = len(candidates)
    if n < min_stars:
        print(f"Need at least {min_stars} stars for manual astrometry, got {n}.")
        return None

    print("\nEnter RA/Dec for selected stars")
    print("RA format: HH:MM:SS.ss")
    print("Dec format: +/-DD:MM:SS.s\n")

    entries = [None] * n
    for i in range(n):
        entries[i] = _prompt_single_star_coords(candidates, i)

    while True:
        print("\n--- Entered coordinates ---")
        for i in range(n):
            print(
                f"{i + 1}: x={candidates['x_centroid'][i]:.2f}, "
                f"y={candidates['y_centroid'][i]:.2f}  ->  "
                f"RA={entries[i][0]}, Dec={entries[i][1]}"
            )
        confirm = input("\nConfirm these entries? (y/n): ").strip().lower()
        if confirm == "y":
            break

        redo = input(
            "Enter the star numbers to redo, comma-separated (e.g. 2, 4): "
        ).strip()
        if not redo:
            continue
        try:
            redo_positions = [int(v.strip()) - 1 for v in redo.split(",") if v.strip()]
        except ValueError:
            print("Could not parse that input — please enter numbers separated by commas.")
            continue
        for pos in redo_positions:
            if 0 <= pos < n:
                entries[pos] = _prompt_single_star_coords(candidates, pos)
            else:
                print(f"Ignoring invalid number: {pos + 1}")

    ra_list = [e[0] for e in entries]
    dec_list = [e[1] for e in entries]
    return SkyCoord(
        ra_list,
        dec_list,
        unit=(u.hourangle, u.deg)
    )
    
def create_manual_wcs(
        candidates,
        sky_coords
):
    xy = (
        np.array(candidates["x_centroid"]),
        np.array(candidates["y_centroid"])
    )
    wcs = fit_wcs_from_points(
        xy,
        sky_coords
    )
    return wcs


def check_manual_wcs_fit(wcs, candidates, sky_coords):
    """
    Fit quality check: run the candidates' own pixel positions back through
    the fitted WCS and compare to what was typed in. If the fit is good,
    these should match almost exactly (the WCS was fit FROM these points,
    so large residuals mean something is wrong with an entry, not the fit
    method itself).

    Returns (residuals_arcsec, rms_arcsec) — residuals_arcsec is a per-star
    array, rms_arcsec is the overall root-mean-square residual.
    """
    predicted = wcs.pixel_to_world(
        candidates["x_centroid"],
        candidates["y_centroid"]
    )
    residuals_arcsec = predicted.separation(sky_coords).to(u.arcsec).value
    rms_arcsec = float(np.sqrt(np.mean(residuals_arcsec ** 2)))
    return residuals_arcsec, rms_arcsec


def run_manual_astrometry(image_data, candidates, title="Reference image",
                          min_stars=3, warn_threshold_arcsec=1.0):
    """
    Manual RA/Dec entry for a few stars, fit a WCS, and check the fit
    quality before accepting it.

    warn_threshold_arcsec : if the RMS residual between typed positions
        and what the fitted WCS predicts exceeds this, warn the user and
        offer to redo the entry (likely indicates a typo in one star's
        coordinates) rather than silently accepting a bad WCS.
    """
    show_astrometric_candidates(image_data, candidates, title=title)
    print("\nReference image selected for manual astrometry.")

    while True:
        sky_coords = enter_star_coordinates(candidates, min_stars=min_stars)
        if sky_coords is None:
            return None

        manual_wcs = create_manual_wcs(candidates, sky_coords)
        residuals_arcsec, rms_arcsec = check_manual_wcs_fit(manual_wcs, candidates, sky_coords)

        print("\n--- Fit quality check ---")
        for i in range(len(candidates)):
            print(f"Star {i + 1}: residual = {residuals_arcsec[i]:.3f} arcsec")
        print(f"RMS residual: {rms_arcsec:.3f} arcsec")

        if rms_arcsec <= warn_threshold_arcsec:
            print("Manual WCS successfully created.")
            return manual_wcs

        print(
            f"\nWARNING: RMS residual ({rms_arcsec:.3f} arcsec) exceeds the "
            f"expected threshold ({warn_threshold_arcsec} arcsec). "
            "This usually means one or more RA/Dec entries has a typo."
        )
        redo = input("Redo the coordinate entry? (y/n, 'n' accepts this fit anyway): ").strip().lower()
        if redo != "y":
            print("Proceeding with this WCS despite the high residual.")
            return manual_wcs
        # else: loop back and redo entry from scratch


def review_astrometric_candidates(
        found_stars,
        image_data,
        fwhm,
        n_candidates=10,
        merge_factor=1.5,
        edge_factor=2.0
):
    """
    Interactive review loop: show candidate stars, let the user reject
    fake ones by their printed number, then reselect from the remaining
    pool and repeat until the user is happy.

    Rejections are tracked by DAOStarFinder's unique 'id' column, so a
    rejected star can never reappear in a later round even if the
    candidate list gets reshuffled.

    Returns the final accepted candidates Table, or None if nothing
    is left to select from.
    """
    excluded_ids = set()

    while True:
        # Remove any previously rejected stars from the full pool
        if excluded_ids:
            remaining = found_stars[~np.isin(found_stars["id"], list(excluded_ids))]
        else:
            remaining = found_stars

        candidates = select_astrometric_candidates(
            sources=remaining,
            image_shape=image_data.shape,
            fwhm=fwhm,
            n_candidates=n_candidates,
            merge_factor=merge_factor,
            edge_factor=edge_factor
        )

        if candidates is None or len(candidates) == 0:
            print("No candidates left to select from.")
            return None

        show_astrometric_candidates(image_data, candidates, title="Review astrometric candidates")

        print("\nCandidate stars:")
        for i in range(len(candidates)):
            print(
                f"{i + 1}: id={candidates['id'][i]}, "
                f"x={candidates['x_centroid'][i]:.2f}, "
                f"y={candidates['y_centroid'][i]:.2f}, "
                f"flux={candidates['flux'][i]:.1f}"
            )

        happy = input("\nHappy with these candidates? (y/n): ").strip().lower()
        if happy == "y":
            return candidates

        to_remove = input(
            "Enter the numbers to remove, comma-separated (e.g. 3, 5): "
        ).strip()
        if not to_remove:
            continue

        try:
            reject_positions = [
                int(v.strip()) - 1 for v in to_remove.split(",") if v.strip()
            ]
        except ValueError:
            print("Could not parse that input — please enter numbers separated by commas.")
            continue

        for pos in reject_positions:
            if 0 <= pos < len(candidates):
                excluded_ids.add(candidates["id"][pos])
            else:
                print(f"Ignoring invalid number: {pos + 1}")


def get_position_hint_from_user(image_data, candidates, title="Identify one star for position hint"):
    """
    Show candidate stars on a plot, let the user pick ONE star by number,
    and type its known RA/Dec. Returns (ra_deg, dec_deg) as plain floats,
    intended to be passed as a position hint (ra, dec) into
    solve_with_astrometry_net — used to narrow a blind search when
    automatic solving has failed on every frame.

    Returns None if the user provides no valid selection.
    """
    if candidates is None or len(candidates) == 0:
        print("No candidates available to pick a position-hint star from.")
        return None

    show_astrometric_candidates(image_data, candidates, title=title)

    print("\nCandidate stars:")
    for i in range(len(candidates)):
        print(
            f"{i + 1}: x={candidates['x_centroid'][i]:.2f}, "
            f"y={candidates['y_centroid'][i]:.2f}"
        )

    choice = input("\nWhich star number do you want to identify? ").strip()
    try:
        pos = int(choice) - 1
    except ValueError:
        print("Invalid selection.")
        return None

    if not (0 <= pos < len(candidates)):
        print("Invalid selection.")
        return None

    print(f"\nStar {pos + 1}: x={candidates['x_centroid'][pos]:.2f}, y={candidates['y_centroid'][pos]:.2f}")
    print("RA format: HH:MM:SS.ss")
    print("Dec format: +/-DD:MM:SS.s")
    ra = input("RA: ").strip()
    dec = input("Dec: ").strip()

    try:
        coord = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
    except Exception as e:
        print(f"Could not parse RA/Dec: {e}")
        return None

    return coord.ra.deg, coord.dec.deg


from astropy.wcs import WCS
from astroquery.astrometry_net import AstrometryNet


def print_solve_failure_help(error, n_sources, scale_lower, scale_upper):
    """
    Print diagnostic suggestions after a failed astrometry.net solve.
    Tailored based on whether the failure was a connection problem or
    an actual solve failure.
    """
    print("\n--- astrometry.net solve failed: suggestions ---")
    if error is not None and (
        "RemoteDisconnected" in str(error) or "Connection" in str(error)
    ):
        print("This looks like a network/connection issue, not a data problem.")
        print("Suggestion: simply try again — astrometry.net's free service can be intermittent.")
        return
    print(f"Sent {n_sources} sources, scale hint {scale_lower}-{scale_upper} arcmin.")
    if n_sources is not None and n_sources < 10:
        print("- Very few sources sent. Try lowering threshold_factor in find_stars to detect more stars.")
    print("- Double-check the scale hint matches your actual field of view.")
    print("- If detections look noisy (hot pixels, cosmic rays), tighten source detection/cleaning settings "
          "(the 'y' option at pipeline start).")
    print("- If this keeps failing, try widening the scale range slightly as a sanity check.")


def _is_connection_error(error):
    """True if the exception looks like a transient network/connection issue."""
    return "RemoteDisconnected" in str(error) or "Connection" in str(error)


def solve_with_astrometry_net(
        sources,
        image_shape,
        api_key,
        scale_lower_arcmin=3.0,
        scale_upper_arcmin=3.6,
        ra=None,
        dec=None,
        search_radius_arcmin=None,
        solve_timeout=300,
        max_retries=2,
):
    """
    Plate-solve using astrometry.net's source-list solver.
    Uses the x/y positions we already detected (faster than sending
    the whole image, since it skips astrometry.net's own detection step).

    sources : Table with 'x_centroid', 'y_centroid', ideally 'flux'
    image_shape : (height, width) of the image
    api_key : your nova.astrometry.net API key
    scale_lower_arcmin, scale_upper_arcmin : expected field-of-view width
        range (arcmin). For INO Lens Array + Kepler KL4040: ~3.3 arcmin FOV,
        so defaults are set at 3.0-3.6 arcmin as a tight, accurate hint.
        NOTE: update these if the optical configuration changes (e.g. when
        a focal reducer is in use, changing the FOV to ~8 arcmin).
    ra, dec : optional rough pointing guess (degrees) to narrow the search
    search_radius_arcmin : optional search radius around ra/dec (arcmin)
    max_retries : number of extra attempts if a transient connection error
        occurs (does NOT retry on genuine "could not solve" failures,
        since resending identical data won't change that outcome).

    Returns astropy.wcs.WCS on success, or None if it fails / doesn't solve.
    """
    if sources is None or len(sources) == 0:
        print("No sources to send to astrometry.net.")
        return None

    height, width = image_shape
    x = np.asarray(sources["x_centroid"])
    y = np.asarray(sources["y_centroid"])
    flux = (
        np.asarray(sources["flux"])
        if "flux" in sources.colnames
        else np.ones(len(sources))
    )
    order = np.argsort(flux)[::-1]  # astrometry.net expects brightest-first
    x, y = x[order], y[order]
    n_sources = len(x)

    solve_kwargs = dict(
        image_width=width,
        image_height=height,
        solve_timeout=solve_timeout,
        scale_units="arcminwidth",
        scale_type="ul",
        scale_lower=scale_lower_arcmin,
        scale_upper=scale_upper_arcmin,
    )

    if ra is not None and dec is not None:
        solve_kwargs["center_ra"] = ra
        solve_kwargs["center_dec"] = dec
        if search_radius_arcmin is not None:
            solve_kwargs["radius"] = search_radius_arcmin / 60.0  # degrees

    attempt = 0
    while True:
        attempt += 1
        ast = AstrometryNet()
        ast.api_key = api_key
        try:
            wcs_header = ast.solve_from_source_list(x, y, **solve_kwargs)
        except Exception as e:
            if _is_connection_error(e) and attempt <= max_retries:
                print(f"\nConnection issue (attempt {attempt}/{max_retries + 1}), retrying...")
                continue
            print(f"astrometry.net solve failed: {e}")
            print_solve_failure_help(e, n_sources, scale_lower_arcmin, scale_upper_arcmin)
            return None

        if not wcs_header:
            print("astrometry.net could not solve this field.")
            print_solve_failure_help(None, n_sources, scale_lower_arcmin, scale_upper_arcmin)
            return None

        return WCS(wcs_header)

def solve_with_astrometry_net_image_upload(
        image_path,
        api_key,
        scale_lower_arcmin=3.0,
        scale_upper_arcmin=3.6,
        ra=None,
        dec=None,
        search_radius_arcmin=None,
        solve_timeout=300,
        max_retries=2,
):
    """
    Plate-solve by uploading the FULL IMAGE to astrometry.net, letting its
    own source extraction run instead of ours. Slower than the source-list
    method, but far more robust for crowded/extended fields (e.g. resolved
    galaxies) where our DAOStarFinder detections may include extended
    HII-region blobs rather than clean point sources, which can prevent
    a valid geometric match.

    Used as an automatic per-image fallback when solve_with_astrometry_net
    (source-list method) fails on that image.

    Returns astropy.wcs.WCS on success, or None if it fails / doesn't solve.
    """
    solve_kwargs = dict(
        solve_timeout=solve_timeout,
        scale_units="arcminwidth",
        scale_type="ul",
        scale_lower=scale_lower_arcmin,
        scale_upper=scale_upper_arcmin,
    )
    if ra is not None and dec is not None:
        solve_kwargs["center_ra"] = ra
        solve_kwargs["center_dec"] = dec
        if search_radius_arcmin is not None:
            solve_kwargs["radius"] = search_radius_arcmin / 60.0

    attempt = 0
    while True:
        attempt += 1
        ast = AstrometryNet()
        ast.api_key = api_key
        try:
            wcs_header = ast.solve_from_image(image_path, **solve_kwargs)
        except Exception as e:
            if _is_connection_error(e) and attempt <= max_retries:
                print(f"\nConnection issue (attempt {attempt}/{max_retries + 1}), retrying...")
                continue
            print(f"astrometry.net image-upload solve failed: {e}")
            print_solve_failure_help(e, None, scale_lower_arcmin, scale_upper_arcmin)
            return None

        if not wcs_header:
            print("astrometry.net could not solve this field (image-upload method).")
            print_solve_failure_help(None, None, scale_lower_arcmin, scale_upper_arcmin)
            return None

        return WCS(wcs_header)


def _rebin_block_average(data, factor):
    """Shrink a 2D array by averaging factor x factor blocks of pixels."""
    ny, nx = data.shape
    ny_crop = (ny // factor) * factor
    nx_crop = (nx // factor) * factor
    data_cropped = data[:ny_crop, :nx_crop]
    reshaped = data_cropped.reshape((ny_crop // factor, factor, nx_crop // factor, factor))
    return reshaped.mean(axis=(1, 3))



def _create_downsampled_fits(orig_path, factor):
    """
    Create a temporary downsampled FITS image.
    Returns (temp_path, (orig_ny, orig_nx)).
    """
    import tempfile
    import re

    factor = int(factor)
    if factor < 1:
        raise ValueError("Downsample factor must be >= 1.")

    with fits.open(orig_path) as hdul:
        if hdul[0].data is None:
            raise ValueError("Primary FITS HDU has no image data.")

        data = np.asarray(hdul[0].data, dtype=float)
        header = hdul[0].header.copy()

    if data.ndim != 2:
        raise ValueError(
            f"Expected a 2D FITS image, got {data.ndim} dimensions."
        )

    ny, nx = data.shape
    ds = _rebin_block_average(data, factor)

    if ds.size == 0:
        raise ValueError("Downsampled image is empty.")

    header["NAXIS"] = 2
    header["NAXIS1"] = ds.shape[1]
    header["NAXIS2"] = ds.shape[0]

    # Transform reference pixels.
    for key in ("CRPIX1", "CRPIX2"):
        if key in header:
            header[key] = (
                float(header[key]) - (factor + 1.0) / 2.0
            ) / factor + 1.0

    # Transform the linear pixel scale.
    has_cd = any(
        key in header
        for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    )

    if has_cd:
        for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            if key in header:
                header[key] = float(header[key]) * factor
    else:
        for key in ("CDELT1", "CDELT2"):
            if key in header:
                header[key] = float(header[key]) * factor

    # Transform SIP polynomial coefficients, if present.
    for key in list(header.keys()):
        match = re.fullmatch(
            r"(A|B|AP|BP)_(\d+)_(\d+)",
            key
        )
        if match:
            i = int(match.group(2))
            j = int(match.group(3))
            degree = i + j

            if degree >= 2:
                header[key] = (
                    float(header[key]) * factor ** (degree - 1)
                )

    tmp_fd, tmp_path = tempfile.mkstemp(
        prefix="astrometry_ds_",
        suffix=".fits"
    )
    os.close(tmp_fd)

    try:
        fits.PrimaryHDU(
            data=ds.astype(np.float32),
            header=header
        ).writeto(tmp_path, overwrite=True)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    return tmp_path, (ny, nx)



def _scale_wcs_to_fullres(
    wcs_header,
    factor,
    orig_nx,
    orig_ny
):
    """
    Rescale a WCS solved on a downsampled image to full resolution.
    """
    import re

    factor = float(factor)
    if factor <= 0:
        raise ValueError("Scale factor must be positive.")

    hdr = wcs_header.copy()

    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = int(orig_nx)
    hdr["NAXIS2"] = int(orig_ny)

    # Restore full-resolution reference pixels.
    for key in ("CRPIX1", "CRPIX2"):
        if key in hdr:
            hdr[key] = (
                float(factor) * (float(hdr[key]) - 1.0)
                + (factor + 1.0) / 2.0
            )

    # Restore the linear pixel scale.
    has_cd = any(
        key in hdr
        for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    )

    if has_cd:
        for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            if key in hdr:
                hdr[key] = float(hdr[key]) / factor
    else:
        for key in ("CDELT1", "CDELT2"):
            if key in hdr:
                hdr[key] = float(hdr[key]) / factor

    # Restore SIP polynomial coefficients, if present.
    for key in list(hdr.keys()):
        match = re.fullmatch(
            r"(A|B|AP|BP)_(\d+)_(\d+)",
            key
        )
        if match:
            i = int(match.group(2))
            j = int(match.group(3))
            degree = i + j

            if degree >= 2:
                hdr[key] = (
                    float(hdr[key]) * factor ** (1 - degree)
                )

    return hdr







def solve_with_astrometry_net_raw_upload(
        image_path,
        api_key,
        scale_lower_arcmin=3.0,
        scale_upper_arcmin=3.6,
        ra=None,
        dec=None,
        search_radius_arcmin=None,
        solve_timeout=300,
        poll_interval=5,
        downsample_factor=4,
):
    """
    Upload an image directly to astrometry.net for server-side
    source extraction and plate solving.

    Returns astropy.wcs.WCS on success, otherwise None.
    """

    BASEURL = "http://nova.astrometry.net/api"
    ds_path = None

    try:
        upload_path = image_path
        orig_dims = None

        # -----------------------------------------------------
        # DOWNSAMPLE IMAGE
        # -----------------------------------------------------

        if downsample_factor and downsample_factor > 1:
            try:
                ds_path, orig_dims = _create_downsampled_fits(
                    image_path,
                    downsample_factor
                )
                upload_path = ds_path

                print(
                    f"Downsampled image {downsample_factor}x "
                    f"for upload "
                    f"(original: {orig_dims[1]}x{orig_dims[0]})."
                )

            except Exception as e:
                print(
                    f"Downsampling failed ({e}); "
                    "uploading full-resolution image instead."
                )
                upload_path = image_path
                ds_path = None
                orig_dims = None

        # -----------------------------------------------------
        # LOGIN
        # -----------------------------------------------------

        r = requests.post(
            f"{BASEURL}/login",
            data={"request-json": json.dumps({"apikey": api_key})},
            timeout=30
        )
        r.raise_for_status()

        session = r.json().get("session")

        if not session:
            print(
                "astrometry.net: login failed; "
                "no session returned."
            )
            return None

        # -----------------------------------------------------
        # UPLOAD IMAGE
        # -----------------------------------------------------

        request_json = {
            "session": session,
            "publicly_visible": "n",
            "scale_units": "arcminwidth",
            "scale_type": "ul",
            "scale_lower": float(scale_lower_arcmin),
            "scale_upper": float(scale_upper_arcmin),
        }

        if ra is not None and dec is not None:
            request_json["center_ra"] = float(ra)
            request_json["center_dec"] = float(dec)

            if search_radius_arcmin is not None:
                # Astrometry.net radius is in degrees.
                request_json["radius"] = (
                    float(search_radius_arcmin) / 60.0
                )

        print(
            "Uploading image to astrometry.net "
            "for server-side extraction..."
        )

        with open(upload_path, "rb") as fh:
            files = {
                "file": (os.path.basename(upload_path), fh)
            }
            data = {
                "request-json": json.dumps(request_json)
            }

            r = requests.post(
                f"{BASEURL}/upload",
                files=files,
                data=data,
                timeout=180
            )

        r.raise_for_status()

        submission_id = r.json().get("subid")

        if submission_id is None:
            print(
                "astrometry.net: upload returned no submission ID."
            )
            return None

        # -----------------------------------------------------
        # WAIT FOR JOB ID
        # -----------------------------------------------------

        t0 = time.time()
        job_id = None

        while time.time() - t0 < solve_timeout:
            try:
                r = requests.get(
                    f"{BASEURL}/submissions/{submission_id}",
                    timeout=30
                )
                r.raise_for_status()

                jobs = r.json().get("jobs", [])

                if jobs and jobs[0] is not None:
                    job_id = jobs[0]
                    break

            except requests.RequestException:
                pass

            time.sleep(poll_interval)

        if job_id is None:
            print(
                "astrometry.net: timed out waiting for a job."
            )
            return None

        # -----------------------------------------------------
        # WAIT FOR SOLVE RESULT
        # -----------------------------------------------------

        t0 = time.time()
        status = None

        while time.time() - t0 < solve_timeout:
            try:
                r = requests.get(
                    f"{BASEURL}/jobs/{job_id}",
                    timeout=30
                )
                r.raise_for_status()

                status = r.json().get("status")

                if status in ("success", "failure"):
                    break

            except requests.RequestException:
                pass

            time.sleep(poll_interval)

        if status != "success":
            print(
                "astrometry.net: solve failed or timed out "
                f"(status={status})."
            )
            return None

        # -----------------------------------------------------
        # DOWNLOAD SOLVED WCS
        # -----------------------------------------------------

        r = requests.get(
            f"http://nova.astrometry.net/wcs_file/{job_id}",
            timeout=30
        )
        r.raise_for_status()

        if not r.content or not r.content.startswith(b"SIMPLE"):
            print(
                "astrometry.net: downloaded WCS is not a "
                "valid FITS response."
            )
            return None

        with fits.open(io.BytesIO(r.content)) as wcs_hdul:
            wcs_header = wcs_hdul[0].header.copy()

        # -----------------------------------------------------
        # RESTORE ORIGINAL IMAGE SCALE
        # -----------------------------------------------------

        if orig_dims is not None:
            wcs_header = _scale_wcs_to_fullres(
                wcs_header,
                downsample_factor,
                orig_dims[1],
                orig_dims[0]
            )

        solution = WCS(wcs_header)

        if not solution.has_celestial:
            print(
                "astrometry.net: returned WCS has no celestial axes."
            )
            return None

        return solution

    except Exception as e:
        print(
            f"astrometry.net raw upload failed: {e}"
        )
        return None

    finally:
        # Always clean up the temporary downsampled FITS.
        if ds_path and os.path.exists(ds_path):
            try:
                os.unlink(ds_path)
            except OSError as e:
                print(
                    f"Warning: could not remove temporary file: {e}"
                )
