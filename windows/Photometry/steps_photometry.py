# ---------------------------------------------------------------#
# Developed by Leila Sadeghi Ardestani. Last updated 11/29/2026  #
# In case of Inquiries please contact the following email        #
# email address :lsadeghi@ipm.ir                                 #
# github = https://github.com/exoplanetor                        #
# -------------------------------------------------------------- #
import os
import glob
import datetime
import astropy.units as u
import numpy as np
import matplotlib.pyplot as plt
from photutils.aperture import AperturePhotometry
from photutils.utils import calc_total_error
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy import ndimage
from scipy.spatial import cKDTree
from astropy.table import Table
from photutils.detection import DAOStarFinder
from astropy.modeling import models, fitting
from photutils.aperture import (
    CircularAperture,
    CircularAnnulus,
    aperture_photometry
)
from photutils.profiles import CurveOfGrowth
from photutils.segmentation import SegmentationImage
from astropy.stats import SigmaClip
# ============================================================
# INITIALIZATION
# ============================================================

def initialize_containers():

    dict_images = {}
    dict_aper = {}

    dict_filter_short = {}
    dict_filter_long = {}

    ff_short = []
    det_short = []
    det_long = []
    ff_long = []

    detlist_short = []
    detlist_long = []

    filtlist_short = []
    filtlist_long = []

    filter_data = {
        "u": {"psf_fwhm": None, "zp_AB": None},
        "g": {"psf_fwhm": None, "zp_AB": None},
        "r": {"psf_fwhm": None, "zp_AB": None},
        "i": {"psf_fwhm": None, "zp_AB": None},
    }

    return {
        "dict_images": dict_images,
        "dict_aper": dict_aper,
        "dict_filter_short": dict_filter_short,
        "dict_filter_long": dict_filter_long,
        "ff_short": ff_short,
        "det_short": det_short,
        "det_long": det_long,
        "ff_long": ff_long,
        "detlist_short": detlist_short,
        "detlist_long": detlist_long,
        "filtlist_short": filtlist_short,
        "filtlist_long": filtlist_long,
        "filter_data": filter_data,
    }


# ============================================================
# FILE HANDLING
# ============================================================

def find_fits_files(images_dir):

    images = []

    for ext in ["*.fits"]:
        images.extend(
            glob.glob(
                os.path.join(images_dir, ext)
            )
        )

    images = sorted(list(set(images)))

    print(
        f"Found {len(images)} FITS files."
    )

    return images


def load_fits_images(images):

    dict_images = {}

    for image in images:

        try:

            with fits.open(
                image,
                memmap=False
            ) as im:


                print("\nFITS STRUCTURE:", os.path.basename(image))
                
                for i, hdu in enumerate(im):
                    print(
                        i,
                        type(hdu).__name__,
                        hdu.data.shape if hdu.data is not None else None,
                        hdu.header.get("HDR-MODE"),
                        hdu.header.get("ISMRGFRM"),
                        hdu.header.get("ISHIFRM"),
                        hdu.header.get("HGONLYIM")
                    )    
                raw_data = im[0].data

                if raw_data is None:
                    raise RuntimeError(
                        "Primary HDU contains no image data."
                    )

                header = im[0].header.copy()

                # Keep the original data for output products.
                data = np.asarray(
                    raw_data
                )

                # Create one cleaned floating-point copy.
                #
                # This is reused throughout the photometry pipeline,
                # avoiding repeated astype() / nan_to_num() operations.
                clean_data = np.nan_to_num(
                    data.astype(float),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0
                )

                dict_images[
                    os.path.basename(image)
                ] = {
                    "path": image,
                    "header": header,
                    "data": data,
                    "clean_data": clean_data,
                }

        except Exception as e:

            print(
                f"Error loading {image}: {e}"
            )

    print(
        f"Loaded {len(dict_images)} images successfully."
    )

    return dict_images


def create_dict_aper(images):

    dict_aper = {}

    for fname in images:

        key = os.path.basename(fname)

        dict_aper[key] = {
            "sources found": None,
            "aperture phot table": None,
            "final aperture phot table": None
        }

    return dict_aper


# ============================================================
# FOOTPRINT FILTER
# ============================================================

def apply_footprint_filter(
    found_stars,
    image_data,
    threshold_sigma=3,
    smoothing_sigma=0,
    min_area=10,
    connectivity=8,
    peak_to_total_thresh=0.2,
    hot_pixel_sigma_thresh=1e10,
    flag_close=True,
    close_radius=10.0
):

    if (
        found_stars is None
        or len(found_stars) == 0
    ):
        return None

    # --------------------------------------------------------
    # IMAGE PREPARATION
    # --------------------------------------------------------

    img = np.asarray(
        image_data,
        dtype=float
    )

    # Avoid making another copy when data have already been
    # cleaned by load_fits_images().
    if not np.all(np.isfinite(img)):

        img = np.nan_to_num(
            img,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

    # --------------------------------------------------------
    # OPTIONAL SMOOTHING
    # --------------------------------------------------------

    if smoothing_sigma > 0:

        img_smooth = ndimage.gaussian_filter(
            img,
            smoothing_sigma
        )

    else:

        img_smooth = img

    # --------------------------------------------------------
    # GLOBAL IMAGE STATISTICS
    # --------------------------------------------------------

    _, median, std = sigma_clipped_stats(
        img_smooth,
        sigma=3.0
    )
 
    # Protect against pathological zero/noise images.
    if not np.isfinite(std) or std <= 0:

        return found_stars

    # --------------------------------------------------------
    # DETECTION MASK
    # --------------------------------------------------------

    mask = (
        img_smooth
        > median + threshold_sigma * std
    )

    struct = ndimage.generate_binary_structure(
        2,
        2 if connectivity == 8 else 1
    )

    labeled, _ = ndimage.label(
        mask,
        structure=struct
    )

    # --------------------------------------------------------
    # FOOTPRINT INSPECTION
    # --------------------------------------------------------

    slices = ndimage.find_objects(
        labeled
    )

    small_labels = set()

    for lab, slc in enumerate(
        slices,
        1
    ):

        if slc is None:
            continue

        footprint = (
            labeled[slc] == lab
        )

        npix = int(
            footprint.sum()
        )

        values = img_smooth[slc][
            footprint
        ]

        if len(values) == 0:
            continue

        peak = float(
            values.max()
        )

        total = float(
            values.sum()
        )

        peak_frac = (
            peak
            / (total + 1e-12)
        )

        if (
            npix < min_area
            and (
                peak_frac
                > peak_to_total_thresh
                or
                peak
                > hot_pixel_sigma_thresh * std
            )
        ):

            small_labels.add(lab)

    # --------------------------------------------------------
    # REMOVE REJECTED FOOTPRINTS
    # --------------------------------------------------------

    if small_labels:

        small_mask = np.isin(
            labeled,
            list(small_labels)
        )

    else:

        small_mask = np.zeros(
            labeled.shape,
            dtype=bool
        )

    # --------------------------------------------------------
    # CREATE PHOTUTILS SEGMENTATION IMAGE
    # --------------------------------------------------------

    labeled[small_mask] = 0

    segmentation_image = SegmentationImage(
        labeled.astype(np.int32, copy=False)
    )
    
    # --------------------------------------------------------
    # KEEP VALID SOURCE POSITIONS
    # --------------------------------------------------------

    x = np.asarray(
        found_stars["x_centroid"],
        dtype=float
    )

    y = np.asarray(
        found_stars["y_centroid"],
        dtype=float
    )

    h, w = image_data.shape

    good_idx = []

    for i in range(
        len(found_stars)
    ):

        xi = int(
            round(x[i])
        )

        yi = int(
            round(y[i])
        )

        if (
            0 <= xi < w
            and
            0 <= yi < h
            and
            not small_mask[yi, xi]
        ):

            good_idx.append(i)

    if len(good_idx) == 0:
        return None

    filtered = found_stars[
        good_idx
    ]

    # ========================================================
    # CLOSE-SOURCE FLAGGING
    # ========================================================

#    print(
#        f"DEBUG footprint: after small-footprint rejection = "
#        f"{0 if filtered is None else len(filtered)}"
#    )

    if (
        flag_close
        and filtered is not None
        and len(filtered) > 1
        and close_radius > 0
    ):

        positions = np.column_stack(
            (
                np.asarray(
                    filtered["x_centroid"],
                    dtype=float
                ),
                np.asarray(
                    filtered["y_centroid"],
                    dtype=float
                )
            )
        )

        tree = cKDTree(positions)

        neighbors = tree.query_ball_point(
            positions,
            r=float(close_radius)
        )

        neighbor_counts = np.asarray(
            [
                len(group) - 1
                for group in neighbors
            ],
            dtype=int
        )

        filtered["close_neighbor_count"] = (
            neighbor_counts
        )

        filtered["has_close_neighbor"] = (
            neighbor_counts > 0
        )

    else:

        filtered["close_neighbor_count"] = np.zeros(
            len(filtered),
            dtype=int
        )

        filtered["has_close_neighbor"] = np.zeros(
            len(filtered),
            dtype=bool
        )

    if filtered is not None:
        filtered.meta["segmentation_image"] = segmentation_image
    
    return (
        filtered
        if filtered is not None
        and len(filtered) > 0
        else None
    )


# ============================================================
# STAR DETECTION
# ============================================================

def find_stars(
    image_path,
    image_index=0,
    threshold_factor=5.0,
    apply_filter=True,
    filter_params=None,
    verbose=False,
    fwhm_override=None,
    fwhm_guess=None,
    image_data=None
):
    """
    Detect stars using DAOStarFinder.

    Parameters
    ----------
    image_path : str
        Path to FITS image.

    image_data : ndarray, optional
        Already-loaded image data.

        If supplied, the FITS file is NOT reopened. This is the
        preferred mode for the main pipeline because the image
        has already been loaded by load_fits_images().

    fwhm_override : float, optional
        FWHM supplied externally.

    fwhm_guess : float
        Initial DAOStarFinder FWHM when no override is supplied.
    """

    # --------------------------------------------------------
    # USE ALREADY-LOADED IMAGE WHEN AVAILABLE
    # --------------------------------------------------------

    if image_data is None:

        with fits.open(
            image_path,
            memmap=False
        ) as hdul:

            raw_data = hdul[0].data

            if raw_data is None:
                return None

            data = np.nan_to_num(
                raw_data.astype(float),
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

    else:

        data = np.asarray(
            image_data,
            dtype=float
        )

        if not np.all(
            np.isfinite(data)
        ):

            data = np.nan_to_num(
                data,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

    # --------------------------------------------------------
    # FWHM
    # --------------------------------------------------------

    fwhm_used = (
        fwhm_override
        if fwhm_override is not None
        else fwhm_guess
    )
    
    continue_photometry = True
    
    if (
        fwhm_used is None
        or not np.isfinite(fwhm_used)
        or fwhm_used <= 0
    ):
        print("\n[WARNING] FWHM could not be determined.")
    
        while True:
            choice = input(
                "Choose: [1] Use estimated FWHM = 18 pixels "
                "[2] Skip this image: "
            ).strip()
    
            if choice == "1":
                fwhm_used = 18.0
                print("[INFO] Using estimated FWHM = 18 pixels.")
                break
    
            elif choice == "2":
                continue_photometry = False
                print("[INFO] Skipping this image.")
                break
    
            else:
                print("Invalid choice. Enter 1 or 2.")
    
    if not continue_photometry:
        raise RuntimeError(
            "Photometry skipped because FWHM could not be determined."
        )

    # --------------------------------------------------------
    # BACKGROUND
    # --------------------------------------------------------

    _, median, std = (
        sigma_clipped_stats(
            data,
            sigma=3.0
        )
    )

    if (
        not np.isfinite(std)
        or std <= 0
    ):

        return None

    data_bkgsub = (
        data - median
    )

    # --------------------------------------------------------
    # DAO STAR FINDER
    # --------------------------------------------------------

    daofind = DAOStarFinder(
        threshold=(
            threshold_factor * std
        ),
        fwhm=float(fwhm_used),
        ratio=0.8,
        sharpness_range=(0.2, 0.8),
        roundness_range=(-0.6, 0.6)
    )

    found = daofind(
        data_bkgsub
    )
    print(
    f"DAOStarFinder raw detections: "
    f"{0 if found is None else len(found)}"
    )
    # --------------------------------------------------------
    # FOOTPRINT FILTER
    # --------------------------------------------------------

    if (
        apply_filter
        and found is not None
    ):

        filter_params = dict(filter_params or {})

        # Remove obsolete merging parameter.
        filter_params.pop("merge_close", None)
        
        # Rename the old radius parameter.
        if "merge_radius" in filter_params:
            filter_params["close_radius"] = (
                filter_params.pop("merge_radius")
            )
        print("DEBUG filter_params:", filter_params)
        found = apply_footprint_filter(
            found,
            data,
            **filter_params
        )
        print(
            f"Detections after footprint filter: "
            f"{0 if found is None else len(found)}"
        )
    return found


# ============================================================
# ENSEMBLE FWHM ESTIMATION
# ============================================================

def estimate_fwhm_ensemble(
    stars,
    image_data,
    n_samples=10,
    cutout_size=60
):

    if (
        stars is None
        or len(stars) == 0
    ):
        return None, 0

    fitter = fitting.LevMarLSQFitter()

    fwhm_vals = []

    # --------------------------------------------------------
    # SELECT BRIGHTEST SOURCES
    # --------------------------------------------------------

    if "flux" in stars.colnames:

        flux = np.asarray(
            stars["flux"],
            dtype=float
        )

    else:

        flux = np.ones(
            len(stars)
        )

    finite_flux = np.isfinite(
        flux
    )

    if not np.any(
        finite_flux
    ):

        idx = np.arange(
            min(
                len(stars),
                n_samples
            )
        )

    else:

        safe_flux = np.where(
            finite_flux,
            flux,
            -np.inf
        )

        idx = np.argsort(
            safe_flux
        )[::-1][:n_samples]

    # --------------------------------------------------------
    # FIT EACH STAR
    # --------------------------------------------------------

    half = cutout_size // 2

    image_data = np.asarray(
        image_data,
        dtype=float
    )

    for i in idx:

        x = int(
            round(
                float(
                    stars["x_centroid"][i]
                )
            )
        )

        y = int(
            round(
                float(
                    stars["y_centroid"][i]
                )
            )
        )

        y0 = y - half
        y1 = y + half

        x0 = x - half
        x1 = x + half

        if (
            y0 < 0
            or x0 < 0
            or y1 > image_data.shape[0]
            or x1 > image_data.shape[1]
        ):

            continue

        stamp = image_data[
            y0:y1,
            x0:x1
        ]

        if stamp.size == 0:
            continue

        if not np.all(
            np.isfinite(stamp)
        ):

            stamp = np.nan_to_num(
                stamp,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

        # ----------------------------------------------------
        # LOCAL BACKGROUND
        # ----------------------------------------------------

        _, local_median, _ = (
            sigma_clipped_stats(
                stamp,
                sigma=3.0
            )
        )

        stamp_fit = (
            stamp - local_median
        )

        if (
            not np.any(
                stamp_fit > 0
            )
        ):

            continue

        # ----------------------------------------------------
        # INITIAL PEAK
        # ----------------------------------------------------

        y_peak, x_peak = (
            np.unravel_index(
                np.argmax(
                    stamp_fit
                ),
                stamp_fit.shape
            )
        )

        yy, xx = np.mgrid[
            :stamp_fit.shape[0],
            :stamp_fit.shape[1]
        ]

        # ----------------------------------------------------
        # GAUSSIAN MODEL
        # ----------------------------------------------------

        model = models.Gaussian2D(
            amplitude=float(
                stamp_fit.max()
            ),
            x_mean=float(
                x_peak
            ),
            y_mean=float(
                y_peak
            ),
            x_stddev=8.0,
            y_stddev=8.0
        )

        # ----------------------------------------------------
        # FIT
        # ----------------------------------------------------

        try:

            fit = fitter(
                model,
                xx,
                yy,
                stamp_fit
            )

            sx = abs(
                float(
                    fit.x_stddev.value
                )
            )

            sy = abs(
                float(
                    fit.y_stddev.value
                )
            )

            if not (
                np.isfinite(sx)
                and np.isfinite(sy)
            ):
                continue

            if (
                sx <= 0
                or sy <= 0
            ):
                continue

            fwhm = (
                2.3548
                * (sx + sy)
                / 2.0
            )

            # Reject pathological fits.
            if (
                fwhm < 5.0
                or fwhm > 50.0
            ):
                continue

            fwhm_vals.append(
                fwhm
            )

        except Exception:
            continue

    # --------------------------------------------------------
    # FINAL ENSEMBLE VALUE
    # --------------------------------------------------------

    if len(fwhm_vals) == 0:

        return None, 0

    return (
        float(
            np.nanmedian(
                fwhm_vals
            )
        ),
        len(fwhm_vals)
    )


# ============================================================
# MULTI-RADIUS APERTURE PHOTOMETRY
# ============================================================

def perform_aperture_photometry(
    dict_images,
    dict_aper,
    annulus_inner_factor=4.5,
    annulus_outer_factor=5.5,
    source_mask_radius_factor=1.5,
    min_annulus_pixels=20,
    effective_gain=None
):

    if (
        effective_gain is None
        or not np.isfinite(effective_gain)
        or effective_gain <= 0
    ):
        raise ValueError(
            "effective_gain must be a positive finite value "
            "in electrons/ADU."
        )

    effective_gain = float(effective_gain)

    
    image_list = list(
        dict_images.keys()
    )

    for filename in image_list:

        # ------------------------------------------------
        # GENERATE TRIAL APERTURE RADII FROM FWHM
        # ------------------------------------------------

        fwhm = dict_aper[filename].get("fwhm")

        if (
            fwhm is None
            or not np.isfinite(fwhm)
            or fwhm <= 0
        ):
            print(
                f"[WARNING] Invalid FWHM for {filename}. "
                "Skipping multi-radius photometry."
            )

            dict_aper[filename]["aperture phot table"] = None
            continue

        radii = (
            np.arange(0.5, 4.01, 0.1)
            * float(fwhm)
        )

        
        # Prefer the cached cleaned image.
        data = dict_images[
            filename
        ].get(
            "clean_data",
            dict_images[
                filename
            ]["data"]
        )


        print("Image filename:", filename)
#        print("Data minimum:", np.nanmin(data))
#        print("Data maximum:", np.nanmax(data))
#        print("Data dtype:", data.dtype)

        sources = dict_aper[
            filename
        ].get(
            "sources found",
            None
        )

#        print("Source columns:", sources.colnames)
#        print("DAO peak values:", sources["peak"])
#        print("Maximum image pixel:", np.nanmax(data))

        if (
            sources is None
            or len(sources) == 0
        ):

            dict_aper[
                filename
            ]["aperture phot table"] = None

            continue

        positions = np.transpose(
            (
                sources["x_centroid"],
                sources["y_centroid"]
            )
        )

        # ------------------------------------------------
        # DEFINE FIXED BACKGROUND ANNULUS
        # ------------------------------------------------
        
        annulus_aperture = CircularAnnulus(
            positions,
            r_in=annulus_inner_factor * float(fwhm),
            r_out=annulus_outer_factor * float(fwhm)
        )

        # ------------------------------------------------
        # CREATE SOURCE AND INVALID-PIXEL MASK
        # ------------------------------------------------
        
        source_mask = np.zeros(
            data.shape,
            dtype=bool
        )
        
        source_mask_apertures = CircularAperture(
            positions,
            r=source_mask_radius_factor * float(fwhm)
        )
        
        source_masks = source_mask_apertures.to_mask(
            method="center"
        )
        
        for mask in source_masks:
        
            mask_image = mask.to_image(
                data.shape
            )
        
            if mask_image is not None:
                source_mask |= (mask_image > 0)
        
        invalid_mask = ~np.isfinite(data)
        
        combined_mask = source_mask | invalid_mask
        
        table_aper = Table()

        # ------------------------------------------------
        # BACKGROUND ESTIMATION (ONCE PER STAR)
        # ------------------------------------------------
        
        annulus_mask = annulus_aperture.to_mask(
            method="center"
        )
        
        bkg_median = []
        bkg_stdev = []
        annulus_n_valid = []
        
        for mask in annulus_mask:
        
            annulus_data = mask.multiply(data)

            annulus_masked = mask.multiply(
                combined_mask.astype(float)
            )
            
            valid_pixels = (
                (mask.data > 0)
                & (annulus_masked == 0)
                & np.isfinite(annulus_data)
            )
            
            annulus_data_1d = annulus_data[
                valid_pixels
            ]
            n_valid = len(annulus_data_1d)
            annulus_n_valid.append(n_valid)

            if n_valid < min_annulus_pixels:
            
                bkg_median.append(np.nan)
                bkg_stdev.append(np.nan)
            
                continue
        
            clipped_data = SigmaClip()(annulus_data_1d)
            
            n_clipped = clipped_data.count()
            annulus_n_valid[-1] = n_clipped
            
            median_sigclip = np.ma.median(clipped_data)
            stdev_sigclip = np.ma.std(clipped_data)
            
            bkg_median.append(median_sigclip)
            bkg_stdev.append(stdev_sigclip)
        
        bkg_median = np.asarray(bkg_median)
        bkg_stdev = np.asarray(bkg_stdev)
        annulus_n_valid = np.asarray(
            annulus_n_valid
        )

        bkg_median_err = np.full(
            len(bkg_stdev),
            np.nan
        )

        valid_bkg = (
            np.isfinite(bkg_stdev)
            & (bkg_stdev >= 0)
            & (annulus_n_valid > 0)
        )

        bkg_median_err[valid_bkg] = (
            1.253
            * bkg_stdev[valid_bkg]
            / np.sqrt(annulus_n_valid[valid_bkg])
        )


        
        flux_values = np.full(
            (len(positions), len(radii)),
            np.nan
        )

        flux_errors = np.full_like(flux_values, np.nan)
        effective_areas = np.full_like(flux_values, np.nan)

        # Process each star separately because its background
        # noise and background level are different.
        for star_index, (x, y) in enumerate(positions):

            if (
                not np.isfinite(bkg_median[star_index])
                or not np.isfinite(bkg_stdev[star_index])
                or not np.isfinite(bkg_median_err[star_index])
            ):
                continue

            background_subtracted_data = (
                data - bkg_median[star_index]
            )

            background_error = np.full(
                data.shape,
                bkg_stdev[star_index]
            )

            total_error = calc_total_error(
                background_subtracted_data,
                background_error,
                effective_gain
            )

            # Mask neighboring stars, but not the target.
            other_positions = np.delete(
                positions,
                star_index,
                axis=0
            )

            neighbor_mask = np.zeros(
                data.shape,
                dtype=bool
            )

            if len(other_positions) > 0:

                neighbor_apertures = CircularAperture(
                    other_positions,
                    r=source_mask_radius_factor * float(fwhm)
                )

                for mask in neighbor_apertures.to_mask(method="center"):

                    mask_image = mask.to_image(data.shape)

                    if mask_image is not None:
                        neighbor_mask |= mask_image > 0
#                print("First neighbour mask completed", flush=True)

            star_mask = invalid_mask | neighbor_mask

            # Measure all trial radii for this star.
            for radius_index, rad in enumerate(radii):

                star_aperture = CircularAperture(
                    (x, y),
                    r=rad
                )

                phot_star = AperturePhotometry(
                    background_subtracted_data,
                    star_aperture,
                    error=total_error,
                    mask=star_mask,
                    method="exact"
                )

                flux_values[star_index, radius_index] = (
                    phot_star.flux
                )

                area_value = phot_star.area.value

                effective_areas[star_index, radius_index] = (
                    area_value
                )

                background_error_total = (
                    area_value
                    * bkg_median_err[star_index]
                )

                flux_errors[star_index, radius_index] = np.sqrt(
                    phot_star.flux_err**2
                    + background_error_total**2
                )

        # Store measurements for every radius.
        for radius_index, rad in enumerate(radii):

            rr = str(rad)

            aper_bkg = (
                bkg_median
                * effective_areas[:, radius_index]
            )

            table_aper["aper_sum_" + rr + "px"] = (
                flux_values[:, radius_index] + aper_bkg
            )

            table_aper["annulus_median_" + rr + "px"] = (
                bkg_median
            )

            table_aper["aper_bkg_" + rr + "px"] = aper_bkg

            table_aper["aper_sum_bkgsub_" + rr + "px"] = (
                flux_values[:, radius_index]
            )

            table_aper["aper_sum_bkgsub_err_" + rr + "px"] = (
                flux_errors[:, radius_index]
            )
            # ------------------------------------------------
            # ERROR PROPAGATION Should be added later
            # ------------------------------------------------


        dict_aper[
            filename
        ]["aperture phot table"] = (
            table_aper
        )
        # ------------------------------------------------
        # MULTI-RADIUS GROWTH CURVES AND DIAGNOSTICS
        # ------------------------------------------------

        growth_diagnostics = []
        
        n_stars = len(positions)
        
        for star_index, (x, y) in enumerate(positions):
        
            print(
                f"\rCalculating Growth Curves: {star_index + 1}/{n_stars} stars",
                end="",
                flush=True
            )

            if not np.isfinite(bkg_median[star_index]):
                growth_diagnostics.append({
                    "star_index": star_index,
                    "status": "invalid_background"
                })
                continue

            # Mask neighboring stars, but not the target
            other_positions = np.delete(
                positions, star_index, axis=0
            )

            neighbor_mask = np.zeros(data.shape, dtype=bool)

            if len(other_positions) > 0:
                neighbor_apertures = CircularAperture(
                    other_positions,
                    r=source_mask_radius_factor * float(fwhm)
                )

                for mask in neighbor_apertures.to_mask(method="center"):
                    mask_image = mask.to_image(data.shape)

                    if mask_image is not None:
                        neighbor_mask |= mask_image > 0

            star_mask = invalid_mask | neighbor_mask

            background_subtracted_data = (
                data - bkg_median[star_index]
            )

            background_error = np.full(
                data.shape,
                bkg_stdev[star_index]
            )
            
            total_error = calc_total_error(
                background_subtracted_data,
                background_error,
                effective_gain
            )

            
            cog = CurveOfGrowth(
                background_subtracted_data,
                (x, y),
                radii,
                error=total_error,
                mask=star_mask,
                method="exact"
            )

            profile = np.asarray(cog.profile, dtype=float)
            profile_error = np.asarray(cog.profile_error, dtype=float)
#            print(
#                f"\nStar {star_index}: Growth-curve errors: {profile_error}",
#                flush=True
#            )
            
            finite = np.isfinite(profile)

            if not np.any(finite):
                growth_diagnostics.append({
                    "star_index": star_index,
                    "status": "invalid_profile"
                })
                continue

            valid_profile = profile[finite]
            valid_radii = radii[finite]

            peak_index = np.argmax(valid_profile)
            peak_flux = valid_profile[peak_index]
            last_flux = valid_profile[-1]

            differences = np.diff(valid_profile)

            monotonic_fraction = (
                np.mean(differences >= 0)
                if len(differences) > 0
                else np.nan
            )

            terminal_fraction = (
                last_flux / peak_flux
                if peak_flux > 0
                else np.nan
            )

            growth_diagnostics.append({
                "star_index": star_index,
                "status": "measured",
                "peak_flux": peak_flux,
                "last_flux": last_flux,
                "peak_radius": valid_radii[peak_index],
                "monotonic_fraction": monotonic_fraction,
                "terminal_fraction": terminal_fraction
            })

        

        dict_aper[filename]["growth diagnostics"] = Table(
            rows=growth_diagnostics
        ) 
#        print(dict_aper[filename]["growth diagnostics"])
    return dict_aper


    
# ============================================================
# FINAL PHOTOMETRY TABLE
# ============================================================

def build_photometry_table(
    dict_images,
    dict_aper,
    range_width=1.0,
    aperture_mult=1.5,
    fallback_radius=10.0
):

    image_list = list(
        dict_images.keys()
    )

    for filename in image_list:

        # ----------------------------------------------------
        # USE CACHED CLEAN IMAGE
        # ----------------------------------------------------

        data = dict_images[
            filename
        ].get(
            "clean_data",
            dict_images[
                filename
            ]["data"]
        )

        
        if data is None:

            print(
                f"[WARNING] No data for {filename}"
            )

            continue

        sources = dict_aper[
            filename
        ].get(
            "sources found"
        )

##        
#        print("Filename:", filename)
#        print("Sources:", sources)
#        print(
#            "Number of sources:",
#            0 if sources is None else len(sources)
#        )



        
        if (
            sources is None
            or len(sources) == 0
        ):

            print(
                f"[WARNING] No sources found for {filename}"
            )

            continue


        # ----------------------------------------------------
        # MULTI-RADIUS PHOTOMETRY AND OPTIMAL RADIUS
        # ----------------------------------------------------
        
        phot_table = dict_aper[filename].get(
            "aperture phot table"
        )
        
        if phot_table is None:
            print(f"[WARNING] No multi-radius measurements for {filename}")
            continue
        
        prefix = "aper_sum_bkgsub_"
        error_prefix = "aper_sum_bkgsub_err_"

        radius_info = []

        for name in phot_table.colnames:

            if not name.startswith(prefix) or name.startswith(error_prefix):
                continue

            suffix = name[len(prefix):]

            try:
                rad = float(suffix[:-2])
            except ValueError:
                continue

            error_name = error_prefix + suffix

            if error_name not in phot_table.colnames:
                continue

            radius_info.append((rad, name, error_name))

        radius_info.sort(key=lambda item: item[0])
        
        
        if len(radius_info) < 2:
            print(f"[WARNING] Insufficient aperture radii for {filename}")
            continue
        
        radii = np.array([item[0] for item in radius_info])
        
        fluxes = np.column_stack([
            np.asarray(phot_table[item[1]], dtype=float)
            for item in radius_info
        ])
        
        errors = np.column_stack([
            np.asarray(phot_table[item[2]], dtype=float)
            for item in radius_info
        ])
        
        n_sources = len(sources)
        
        if len(phot_table) != n_sources:
            print(f"[WARNING] Source and photometry lengths differ: {filename}")
            continue
        
        # Calculate SNR.
        snr = np.full(fluxes.shape, np.nan)
        
        valid = (
            np.isfinite(fluxes)
            & np.isfinite(errors)
            & (fluxes > 0)
            & (errors > 0)
        )
        
        snr[valid] = fluxes[valid] / errors[valid]
        
        # Select maximum-SNR radius for each star.
        optimal_indices = np.full(n_sources, -1, dtype=int)
        
        for i in range(n_sources):
        
            valid_indices = np.flatnonzero(np.isfinite(snr[i]))
        
            if len(valid_indices):
                optimal_indices[i] = valid_indices[
                    np.argmax(snr[i, valid_indices])
                ]
        largest_radius_stars = np.where(
            optimal_indices == len(radii) - 1
        )[0]

#        print("Stars with maximum SNR at largest radius:",
#              largest_radius_stars)

#        print("Number of stars:", len(largest_radius_stars))
        # ----------------------------------------------------
        # REFERENCE-STAR QUALITY DIAGNOSTICS
        # ----------------------------------------------------
        
        positions = np.column_stack((
            np.asarray(sources["x_centroid"], dtype=float),
            np.asarray(sources["y_centroid"], dtype=float)
        ))
        
        image_height, image_width = data.shape
        
        max_radius = float(radii[-1])
        edge_buffer = 2.0 * max_radius
        neighbor_limit = 2.0 * max_radius
        
        reference_flux = fluxes[:, -1]
        reference_error = errors[:, -1]
        
        reference_snr = np.full(n_sources, np.nan)
        
        valid_reference = (
            np.isfinite(reference_flux)
            & np.isfinite(reference_error)
            & (reference_flux > 0)
            & (reference_error > 0)
        )
        
        reference_snr[valid_reference] = (
            reference_flux[valid_reference]
            / reference_error[valid_reference]
        )
        
        profiles = []
        records = []
        
        edge_flags = np.zeros(n_sources, dtype=bool)
        neighbor_flags = np.zeros(n_sources, dtype=bool)

        saturated_flags = np.zeros(n_sources, dtype=bool)
        
        stable_radii = np.full(n_sources, np.nan)
        downward_variations = np.full(n_sources, np.nan)
        outer_growth_values = np.full(n_sources, np.nan)
        
        tolerance_pct = 1.0
        consecutive_steps = 5
        max_downward_variation_pct = 10.0
        print()        
        for i, (x, y) in enumerate(positions):
        
            record = {
                "index": i,
                "x": x,
                "y": y,
                "eligible": False,
                "reason": ""
            }

            # Saturation check: inspect the central 5x5 pixels.
            xi = int(round(x))
            yi = int(round(y))
            
            x0 = max(0, xi - 2)
            x1 = min(image_width, xi + 3)
            y0 = max(0, yi - 2)
            y1 = min(image_height, yi + 3)
            
            local_peak = np.nanmax(data[y0:y1, x0:x1])
            
            saturated = local_peak >= 3900
            saturated_flags[i] = saturated


            
            # Edge check.
            near_edge = (
                x - edge_buffer < 0
                or x + edge_buffer >= image_width
                or y - edge_buffer < 0
                or y + edge_buffer >= image_height
            )
        
            edge_flags[i] = near_edge
        
            # Neighbor check.
            distances = np.hypot(
                positions[:, 0] - x,
                positions[:, 1] - y
            )
        
            distances[i] = np.inf
        
            nearby_source = np.any(
                distances < neighbor_limit
            )
        
            neighbor_flags[i] = nearby_source
        
            profile = fluxes[i].copy()
            final_flux = profile[-1]
        
            if not np.isfinite(final_flux) or final_flux <= 0:
                record["reason"] = "Non-positive reference flux"
                records.append(record)
                continue
        
            normalized_profile = profile / final_flux
        
            # Growth-curve diagnostics.

            changes = np.diff(profile)
        
            downward_variation_pct = (
                np.abs(changes[changes < 0]).sum()
                / final_flux
                * 100.0
            )
        
            downward_variations[i] = downward_variation_pct
        
            if len(profile) >= 6:
                outer_growth_values[i] = (
                    (profile[-1] - profile[-6])
                    / final_flux
                    * 100.0
                )
        
            stable_radius = None
        
            for j in range(len(profile) - consecutive_steps):
        
                segment = profile[j:j + consecutive_steps + 1]
        
                if np.any(segment <= 0):
                    continue
        
                step_changes = (
                    np.abs(np.diff(segment))
                    / segment[:-1]
                    * 100.0
                )
        
                if np.all(step_changes < tolerance_pct):
                    stable_radius = float(radii[j])
                    break
        
            if stable_radius is not None:
                stable_radii[i] = stable_radius
        
            reasons = []

            if saturated:
                reasons.append("Potentially saturated")
        
            if not valid_reference[i] or reference_snr[i] < 5.0:
                reasons.append("Reference SNR below 5")
        
            if near_edge:
                reasons.append("Near edge")
        
            if nearby_source:
                reasons.append("Nearby source")
        
            if stable_radius is None:
                reasons.append("Unstable growth curve")
        
            if downward_variation_pct > max_downward_variation_pct:
                reasons.append("Excessive downward variation")
        
            record["eligible"] = len(reasons) == 0
            record["reason"] = "; ".join(reasons) if reasons else "Included"
        
            if record["eligible"]:
                profiles.append(normalized_profile)
        
            records.append(record)

#        print("Eligible reference stars:", len(profiles))

#        print("Potentially saturated stars:",
#              np.where(saturated_flags)[0])

#        print("Number of potentially saturated stars:",
#              np.sum(saturated_flags))
        
        # ----------------------------------------------------
        # COMBINED NORMALIZED GROWTH CURVE
        # ----------------------------------------------------
#        print("DEBUG: Entered combined growth curve section")

        combined_growth_curve = None
        
        if len(profiles) >= 3:
        
            profiles_array = np.asarray(profiles, dtype=float)
        
            valid_counts = np.sum(
                np.isfinite(profiles_array),
                axis=0
            )
        
            if np.all(valid_counts >= 3):
        
                combined_growth_curve = np.nanmedian(
                    profiles_array,
                    axis=0
                )
        
                if (
                    np.all(np.isfinite(combined_growth_curve))
                    and np.all(combined_growth_curve > 0)
                ):
                    combined_growth_curve /= combined_growth_curve[-1]
                    growth_curve_mad = np.nanmedian(
                        np.abs(profiles_array - combined_growth_curve),
                        axis=0
                    )
                    # Estimate uncertainty of the median reference curve
                    rng = np.random.default_rng(0)
                    
                    n_reference = profiles_array.shape[0]
                    n_bootstrap = 1000
                    
                    bootstrap_curves = np.full(
                        (n_bootstrap, len(radii)),
                        np.nan
                    )
                    
                    for k in range(n_bootstrap):
                        sample_indices = rng.integers(
                            0,
                            n_reference,
                            size=n_reference
                        )
                    
                        bootstrap_curves[k] = np.nanmedian(
                            profiles_array[sample_indices],
                            axis=0
                        )
                    
                    growth_curve_error = np.nanstd(
                        bootstrap_curves,
                        axis=0,
                        ddof=1
                    )
                    
#                    print("Reference growth-curve uncertainty:")
#                    print(growth_curve_error)

#                    # Plot individual reference-star curves
#                    fig, ax = plt.subplots(figsize=(10, 6))

#                    for i, profile in enumerate(profiles_array):
#                        ax.plot(
#                            radii,
#                            profile,
#                            color="gray",
#                            alpha=0.35,
#                            linewidth=1,
#                            label="Reference stars" if i == 0 else None
#                        )

                    # Plot median growth curve
#                    ax.plot(
#                        radii,
#                        combined_growth_curve,
#                        color="red",
#                        linewidth=2,
#                        label="Median growth curve"
#                    )

#                    # Plot MAD envelope
#                    ax.fill_between(
#                        radii,
#                        combined_growth_curve - growth_curve_mad,
#                        combined_growth_curve + growth_curve_mad,
#                        color="red",
#                        alpha=0.2,
#                        label="± MAD"
#                    )

#                    ax.set_xlabel("Aperture radius (pixels)")
#                    ax.set_ylabel("Normalized cumulative flux")
#                    ax.set_title(f"Reference Star Growth Curves: {filename}")
#                    ax.grid(True)
#                    ax.legend()

#                    plt.tight_layout()
#                    plt.show()

#                    print("Growth-curve MAD at each radius:")
#                    print(growth_curve_mad)
                else:
                    combined_growth_curve = None
        
        if combined_growth_curve is None:
            print(
                f"[WARNING] No reliable growth curve for {filename}. "
                "Aperture corrections will not be applied."
            )
        
        # ----------------------------------------------------
        # APPLY APERTURE CORRECTIONS
        # ----------------------------------------------------
        
        selected_radius = np.full(n_sources, np.nan)
        selected_snr = np.full(n_sources, np.nan)
        measured_flux = np.full(n_sources, np.nan)
        measured_error = np.full(n_sources, np.nan)
        aperture_correction = np.full(n_sources, np.nan)
        corrected_flux = np.full(n_sources, np.nan)
        corrected_error = np.full(n_sources, np.nan)
        correction_applied = np.zeros(n_sources, dtype=bool)
        
        for i, j in enumerate(optimal_indices):
        
            if j < 0:
                continue
        
            selected_radius[i] = radii[j]
            selected_snr[i] = snr[i, j]
        
            measured_flux[i] = fluxes[i, j]
            measured_error[i] = errors[i, j]
        
        
            correction_factor = 1.0
            correction_error = 0.0

            if combined_growth_curve is not None:

                growth_fraction = combined_growth_curve[j]
                growth_error = growth_curve_error[j]

                if (
                    np.isfinite(growth_fraction)
                    and growth_fraction > 0
                    and np.isfinite(growth_error)
                ):
                    correction_factor = 1.0 / growth_fraction
                    correction_error = (
                        growth_error / growth_fraction**2
                    )
                    correction_applied[i] = True

            aperture_correction[i] = correction_factor

            corrected_flux[i] = measured_flux[i] * correction_factor

            corrected_error[i] = np.sqrt(
                (correction_factor * measured_error[i])**2
                + (measured_flux[i] * correction_error)**2
            )
        
        # Common finite reference radius.
        radius = max_radius

        # --------------------------------------------------------
        # END OF CURVE OF GROWTH
        # --------------------------------------------------------
        
        flux = corrected_flux

        # ----------------------------------------------------
        # FLUX ERROR
        # ----------------------------------------------------

        flux_err = corrected_error

        # ----------------------------------------------------
        # BUILD FINAL TABLE
        # ----------------------------------------------------

        table_phot = Table()

        table_phot["x"] = (
            sources["x_centroid"]
        )

        table_phot["y"] = (
            sources["y_centroid"]
        )

        table_phot["optimal_radius"] = selected_radius
        table_phot["optimal_snr"] = selected_snr
        
        table_phot["measured_flux"] = measured_flux
        table_phot["measured_flux_error"] = measured_error
        
        table_phot["aperture_correction"] = aperture_correction
        table_phot["correction_applied"] = correction_applied
        
        table_phot["corrected_flux"] = corrected_flux
        table_phot["corrected_flux_error"] = corrected_error
        
        table_phot["reference_snr"] = reference_snr
        table_phot["reference_star"] = np.array([
            rec["eligible"] for rec in records
        ], dtype=bool)
        
        table_phot["near_edge"] = edge_flags
        table_phot["nearby_source"] = neighbor_flags
        
        table_phot["stable_radius"] = stable_radii
        table_phot["downward_variation_pct"] = downward_variations
        table_phot["outer_growth_pct"] = outer_growth_values
        # ----------------------------------------------------
        # RA / DEC FROM IMAGE WCS
        # ----------------------------------------------------

        wcs = dict_aper[
            filename
        ].get(
            "manual_wcs",
            None
        )

        if wcs is not None:

            sky = wcs.pixel_to_world(
                sources["x_centroid"],
                sources["y_centroid"]
            )

            table_phot["RA"] = sky.ra.deg
            table_phot["Dec"] = sky.dec.deg

        else:

            print(
                f"[INFO] No WCS available for "
                f"{filename} — RA/Dec not computed."
            )

        # ----------------------------------------------------
        # INSTRUMENTAL MAGNITUDE
        # ----------------------------------------------------

        flux_safe = np.where(
            flux <= 0,
            np.nan,
            flux
        )

        table_phot[
            "inst_mag"
        ] = (
            -2.5
            * np.log10(
                flux_safe
            )
        )

        table_phot[
            "e_inst_mag"
        ] = (
            1.086
            * (
                flux_err
                / np.abs(
                    flux_safe
                )
            )
        )
        # ----------------------------------------------------
        # REORDER PHOTOMETRY TABLE — CORE SCIENTIFIC RESULTS
        # ----------------------------------------------------
        
        core_columns = [
            "x",
            "y",
            "RA",
            "Dec",
            "corrected_flux",
            "corrected_flux_error",
            "inst_mag",
            "e_inst_mag",
            "optimal_radius",
        ]

        # ----------------------------------------------------
        # MEASUREMENT TRACEABILITY
        # ----------------------------------------------------
        
        traceability_columns = [
            "measured_flux",
            "measured_flux_error",
            "aperture_correction",
            "correction_applied",
            "optimal_snr",
            "stable_radius",
        ]

        # ----------------------------------------------------
        # QUALITY-CONTROL DIAGNOSTICS
        # ----------------------------------------------------
        
        quality_columns = [
            "reference_snr",
            "reference_star",
            "near_edge",
            "nearby_source",
            "downward_variation_pct",
            "outer_growth_pct",
        ]

        # ----------------------------------------------------
        # APPLY COLUMN GROUPING
        # ----------------------------------------------------
        
        ordered_columns = (
            core_columns
            + traceability_columns
            + quality_columns
        )
        
        ordered_columns = [
            col
            for col in ordered_columns
            if col in table_phot.colnames
        ]
        
        table_phot = table_phot[
            ordered_columns
        ]
        # ----------------------------------------------------
        # STORE
        # ----------------------------------------------------

        dict_aper[
            filename
        ]["final_aperture_phot_table"] = (
            table_phot
        )

        dict_aper[filename]["aperture_radius_used"] = (
            float(np.nanmedian(selected_radius))
            if np.any(np.isfinite(selected_radius))
            else np.nan
        )

        dict_aper[filename]["reference_aperture_radius"] = (
            radius
            if combined_growth_curve is not None
            else None
        )

        dict_aper[filename]["combined_growth_curve"] = (
            combined_growth_curve
        )
        
        dict_aper[filename]["growth_curve_radii"] = radii
        
        dict_aper[filename]["curve_of_growth_diagnostics"] = records
        
        dict_aper[filename]["n_reference_stars"] = len(profiles)
        
        dict_aper[filename]["aperture_correction_available"] = (
            combined_growth_curve is not None
        )

        # ----------------------------------------------------
        # DYNAMIC MAGNITUDE RANGE STATISTICS
        # ----------------------------------------------------

        valid = np.isfinite(
            table_phot[
                "inst_mag"
            ]
        )

        if np.sum(valid) > 0:

            median_mag = (
                np.nanmedian(
                    table_phot[
                        "inst_mag"
                    ]
                )
            )

            mask = (
                (
                    table_phot[
                        "inst_mag"
                    ]
                    >=
                    median_mag
                    - range_width
                )
                &
                (
                    table_phot[
                        "inst_mag"
                    ]
                    <=
                    median_mag
                    + range_width
                )
            )

            avg_inst_mag = (
                np.nanmean(
                    table_phot[
                        "inst_mag"
                    ][mask]
                )
            )

            avg_e_inst_mag = (
                np.nanmean(
                    table_phot[
                        "e_inst_mag"
                    ][mask]
                )
            )

        else:

            avg_inst_mag = np.nan
            avg_e_inst_mag = np.nan

        dict_aper[
            filename
        ]["avg_inst_mag_dynamic_range"] = (
            avg_inst_mag
        )

        dict_aper[
            filename
        ]["avg_e_inst_mag_dynamic_range"] = (
            avg_e_inst_mag
        )

    return dict_aper




# ============================================================
# SAVE PHOTOMETRY TABLE
# ============================================================

def save_photometry_table(
    photometry_table,
    output_dir,
    original_filename,
    original_path=None,
    zp=None,
    zp_sigma=None,
    n_zp_stars=None,
    fwhm=None,
    aperture_radius=None,
    astrometry_method=None,
    photsys="PS1-g"
):

    if (
        photometry_table is None
        or len(photometry_table) == 0
    ):

        print(
            f"[WARNING] No photometry table to save "
            f"for {original_filename}."
        )

        return None

    results_dir = os.path.join(
        output_dir,
        "photometry_results"
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    base = os.path.splitext(
        original_filename
    )[0]

    out_path = os.path.join(
        results_dir,
        f"{base}_phot.fits"
    )

    try:


        # Make a copy so the original numeric table remains unchanged.
        save_table = photometry_table.copy()
        
        # Format RA and Dec as standard sexagesimal strings.
        if "RA" in save_table.colnames and "Dec" in save_table.colnames:
            import astropy.units as u
            from astropy.coordinates import Angle
        
            save_table["RA"] = [
                Angle(value, unit=u.deg).to_string(
                    unit=u.hourangle,
                    sep=":",
                    precision=2,
                    pad=True
                )
                for value in photometry_table["RA"]
            ]
        
            save_table["Dec"] = [
                Angle(value, unit=u.deg).to_string(
                    unit=u.deg,
                    sep=":",
                    precision=2,
                    pad=True,
                    alwayssign=True
                )
                for value in photometry_table["Dec"]
            ]
        
        hdu = fits.BinTableHDU(
            data=save_table.as_array()
        )
        #print("\n[FITS] Saved column order:")
        #for i, col in enumerate(hdu.columns.names, start=1):
        #    print(f"  {i:02d}. {col}")

        required_calibration_columns = [
            "GC_calibrated_mag",
            "err_GC_calibrated_mag",
        ]
        
        missing_columns = [
            col
            for col in required_calibration_columns
            if col not in hdu.columns.names
        ]
        
        if missing_columns:
            print(
                "[WARNING] Missing calibrated columns:",
                missing_columns
            )
        else:
            print(
                "[OK] Calibrated magnitude and uncertainty "
                "columns are present in FITS."
            )

        # ----------------------------------------------------
        # PHOTOMETRIC CALIBRATION
        # ----------------------------------------------------

        if zp is not None:

            hdu.header["MAGZP"] = (
                round(
                    float(zp),
                    4
                ),
                "Photometric zero-point (mag)"
            )

        if zp_sigma is not None:

            hdu.header["MAGZPERR"] = (
                round(
                    float(zp_sigma),
                    4
                ),
                "Zero-point uncertainty (mag)"
            )

        if n_zp_stars is not None:

            hdu.header["MAGZPNS"] = (
                int(n_zp_stars),
                "Number of stars used for zero-point"
            )

        hdu.header["PHOTSYS"] = (
            photsys,
            "Reference photometric system/catalog"
        )

        # ----------------------------------------------------
        # MEASUREMENT PARAMETERS
        # ----------------------------------------------------

        if fwhm is not None:

            hdu.header["FWHMPIX"] = (
                round(
                    float(fwhm),
                    3
                ),
                "Measured FWHM (pixels)"
            )

        if aperture_radius is not None:

            hdu.header["MEDAPER"] = (
                round(float(aperture_radius), 3),
                "Median optimal aperture radius (pixels)"
            )

        if astrometry_method is not None:

            hdu.header["ASTRSRC"] = (
                astrometry_method,
                "Astrometric solution method"
            )

        # ----------------------------------------------------
        # PROVENANCE
        # ----------------------------------------------------

        hdu.header["ORIGFILE"] = (
            original_filename,
            "Original source FITS filename"
        )

        if original_path is not None:

            hdu.header["ARCFILE"] = (
                original_path,
                "Full path to original source file"
            )

        hdu.header["DATE-RED"] = (
            datetime.datetime.now().isoformat(
                timespec="seconds"
            ),
            "Date/time this reduction was performed"
        )

        # ----------------------------------------------------
        # WRITE
        # ----------------------------------------------------

        hdu.writeto(
            out_path,
            overwrite=True
        )

        print(
            f"Saved: {out_path}"
        )

        return out_path

    except Exception as e:

        print(
            f"[WARNING] Failed to save photometry table "
            f"for {original_filename}: {e}"
        )

        return None


 # ============================================================
# SAVE ASTROMETRIC IMAGE
# ============================================================

def save_astrometric_image(
    image_data,
    original_header,
    wcs,
    output_dir,
    original_filename,
    original_path=None
):

    if wcs is None:

        print(
            f"[INFO] No WCS available for "
            f"{original_filename} — skipping astrometric image save."
        )

        return None

    results_dir = os.path.join(
        output_dir,
        "astrometric_images"
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    base = os.path.splitext(
        original_filename
    )[0]

    out_path = os.path.join(
        results_dir,
        f"{base}_wcs.fits"
    )

    try:

        new_header = (
            original_header.copy()
        )

        wcs_header = (
            wcs.to_header(
                relax=True
            )
        )

        for key, value in (
            wcs_header.items()
        ):

            new_header[key] = value

        new_header["ORIGFILE"] = (
            original_filename,
            "Original source FITS filename"
        )

        if original_path is not None:

            new_header["ARCFILE"] = (
                original_path,
                "Full path to original source file"
            )

        hdu = fits.PrimaryHDU(
            data=image_data,
            header=new_header
        )

        hdu.writeto(
            out_path,
            overwrite=True
        )

        print(
            f"Saved astrometric image: {out_path}"
        )

        return out_path

    except Exception as e:

        print(
            f"[WARNING] Failed to save astrometric image "
            f"for {original_filename}: {e}"
        )

        return None


# ============================================================
# FILTER IDENTIFICATION
# ============================================================

PS1_SUPPORTED_FILTERS = {
    "g",
    "r",
    "i",
    "z",
    "y"
}


def get_filter_from_header(
    header,
    filename="<unknown file>"
):

    if "FILTER" not in header:

        raise RuntimeError(
            f"'{filename}' has no FILTER keyword in its header. "
            "This pipeline requires the calibration step to record "
            "the filter used. Please add a FILTER keyword to this "
            "file's header before running photometry on it."
        )

    filt = str(
        header["FILTER"]
    ).strip().lower()

    if not filt:

        raise RuntimeError(
            f"'{filename}' has an empty FILTER keyword. "
            "Please set a valid filter name in this file's header."
        )

    return filt
