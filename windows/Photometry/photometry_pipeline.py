# ---------------------------------------------------------------#
# Developed by Leila Sadeghi Ardestani. Last updated 11/29/2026  #
# In case of Inquiries please contact the following email        #
# email address :lsadeghi@ipm.ir                                 #
# github = https://github.com/exoplanetor                        #
# -------------------------------------------------------------- #
import os
import numpy as np
from astropy.wcs import WCS
from astropy.io import fits
from config import (
    ASTROMETRY_API_KEY,
    SCALE_LOWER_ARCMIN,
    SCALE_UPPER_ARCMIN
)

from steps_photometry import (
    initialize_containers,
    find_fits_files,
    load_fits_images,
    create_dict_aper,
    find_stars,
    estimate_fwhm_ensemble,
    build_photometry_table,
    save_photometry_table,
    save_astrometric_image,
    get_filter_from_header,
    perform_aperture_photometry,
    PS1_SUPPORTED_FILTERS
)


# =============================================================
# USER SETTINGS
# =============================================================

def get_filter_params_from_user():
    """
    Get source detection and footprint filtering parameters.

    Press Enter or select 'n' to use all default settings.
    Select 'y' to customize the parameters.

    Returns
    -------
    dict
        Parameters for source detection and footprint filtering.
        'threshold_factor' is passed separately to find_stars().
    """

    defaults = {
        "threshold_factor": 5.0,
        "threshold_sigma": 3.0,
        "smoothing_sigma": 0.0,
        "min_area": 10,
        "connectivity": 8,
        "peak_to_total_thresh": 0.2,
        "hot_pixel_sigma_thresh": 1e10,
        "merge_close": False,
        "merge_radius": 5.0,
    }

    print()
    print("=" * 55)
    print("SOURCE DETECTION AND FOOTPRINT FILTER SETTINGS")
    print("=" * 55)

    customize = input(
        "Customize source detection and footprint filtering? "
        "(y/n, default n): "
    ).strip().lower()

    # Use defaults without asking for individual values.
    if customize != "y":
        print("Using default settings.")
        return defaults.copy()

    params = defaults.copy()

    print()
    print("Source footprint filtering")
    print("-" * 55)
    print(
        "Press Enter to keep the default value for each parameter."
    )

    # ---------------------------------------------------------
    # Source detection threshold
    # ---------------------------------------------------------

    print()
    print("Source detection threshold factor")
    print(
        "Controls detection sensitivity. Lower values may detect "
        "fainter stars but can also increase false detections."
    )

    while True:
        try:
            value = input(
                f"Threshold factor "
                f"(default {defaults['threshold_factor']}): "
            ).strip()

            if value:
                value = float(value)
                if value <= 0:
                    raise ValueError
                params["threshold_factor"] = value

            break

        except ValueError:
            print("Please enter a positive number.")

    # ---------------------------------------------------------
    # Footprint filtering parameters
    # ---------------------------------------------------------

    print()
    print("Footprint filter parameters")
    print("-" * 55)

    while True:
        try:
            value = input(
                f"Threshold sigma "
                f"(default {defaults['threshold_sigma']}): "
            ).strip()

            if value:
                value = float(value)
                if value <= 0:
                    raise ValueError
                params["threshold_sigma"] = value

            break

        except ValueError:
            print("Please enter a positive number.")

    while True:
        try:
            value = input(
                f"Smoothing sigma "
                f"(default {defaults['smoothing_sigma']}): "
            ).strip()

            if value:
                value = float(value)
                if value < 0:
                    raise ValueError
                params["smoothing_sigma"] = value

            break

        except ValueError:
            print("Please enter a non-negative number.")

    while True:
        try:
            value = input(
                f"Minimum footprint area in pixels "
                f"(default {defaults['min_area']}): "
            ).strip()

            if value:
                value = int(value)
                if value < 1:
                    raise ValueError
                params["min_area"] = value

            break

        except ValueError:
            print("Please enter a positive integer.")

    while True:
        value = input(
            f"Connectivity (4 or 8, default "
            f"{defaults['connectivity']}): "
        ).strip()

        if not value:
            break

        try:
            value = int(value)
            if value not in (4, 8):
                raise ValueError

            params["connectivity"] = value
            break

        except ValueError:
            print("Please enter either 4 or 8.")

    while True:
        try:
            value = input(
                f"Peak-to-total threshold "
                f"(default {defaults['peak_to_total_thresh']}): "
            ).strip()

            if value:
                value = float(value)
                if not 0 <= value <= 1:
                    raise ValueError
                params["peak_to_total_thresh"] = value

            break

        except ValueError:
            print("Please enter a number between 0 and 1.")

    while True:
        try:
            value = input(
                f"Hot-pixel sigma threshold "
                f"(default {defaults['hot_pixel_sigma_thresh']}): "
            ).strip()

            if value:
                value = float(value)
                if value <= 0:
                    raise ValueError
                params["hot_pixel_sigma_thresh"] = value

            break

        except ValueError:
            print("Please enter a positive number.")

    # ---------------------------------------------------------
    # Close-source flagging
    # ---------------------------------------------------------

    value = input(
        f"Flag nearby detections? (y/n, default y): "
    ).strip().lower()

    params["flag_close"] = (
        value not in ("n", "no")
    )

    params["close_radius"] = defaults["merge_radius"]

    if params["flag_close"]:
        while True:
            try:
                value = input(
                    f"Close-source radius in pixels "
                    f"(default {params['close_radius']}): "
                ).strip()

                if value:
                    value = float(value)

                    if not np.isfinite(value) or value <= 0:
                        raise ValueError

                    params["close_radius"] = value

                break

            except ValueError:
                print("Please enter a positive number.")
    # ---------------------------------------------------------
    # Display selected settings
    # ---------------------------------------------------------

    print()
    print("Selected settings")
    print("-" * 55)

    for key, value in params.items():
        print(f"{key}: {value}")

    print("=" * 55)

    return params
def get_processing_mode():
    """
    Select the processing mode.
    """

    print("\nSelect processing mode:")
    print("1 - Full Processing")
    print("2 - Photometry-only (reuse saved WCS)")
    print("3 - Instrumental Photometry (no calibration)")

    choice = input(
        "\nEnter choice (1/2/3, default 1): "
    ).strip()

    if choice == "2":
        return "photometry_only"

    elif choice == "3":
        return "instrumental"

    else:
        return "full"

def get_astrometry_settings():
    """
    Ask the user which astrometry method to use.
    Defaults to astrometry.net automatic when Enter is pressed.
    """

    print()
    print("Astrometry method")
    print("-----------------")
    print("1) astrometry.net automatic")
    print("2) manual")

    choice = input(
        "Choose method (1/2, default 1): "
    ).strip() or "1"

    if choice == "1":
        api_key = ASTROMETRY_API_KEY

        if not api_key:
            raise RuntimeError(
                "ASTROMETRY_API_KEY is not configured."
            )

        return {
            "method": "astrometry_net",
            "api_key": api_key
        }

    elif choice == "2":
        return {
            "method": "manual"
        }

    else:
        raise ValueError(
            "Invalid choice. Please enter 1 or 2."
        )

# =============================================================
# MAIN
# =============================================================

def main():

    # =========================================================
    # INPUT DIRECTORY
    # =========================================================

    images_dir = input(
        "Enter directory containing FITS images: "
    ).strip()

    if not os.path.isdir(images_dir):
        raise RuntimeError(
            f"Directory does not exist: {images_dir}"
        )

    # =========================================================
    # INITIALIZE CONTAINERS
    # =========================================================
    
    containers = initialize_containers()
    
    dict_images = containers["dict_images"]
    dict_aper = containers["dict_aper"]
    
    dict_filter_short = containers["dict_filter_short"]
    dict_filter_long = containers["dict_filter_long"]
    
    ff_short = containers["ff_short"]
    det_short = containers["det_short"]
    det_long = containers["det_long"]
    ff_long = containers["ff_long"]
    
    detlist_short = containers["detlist_short"]
    detlist_long = containers["detlist_long"]
    
    filtlist_short = containers["filtlist_short"]
    filtlist_long = containers["filtlist_long"]
    
    filter_data = containers["filter_data"]
    # =========================================================
    # FIND FITS FILES
    # =========================================================

    images = find_fits_files(images_dir)

    if images is None or len(images) == 0:
        raise RuntimeError(
            "No FITS images found."
        )

    # =========================================================
    # LOAD FITS IMAGES
    # =========================================================

    dict_images = load_fits_images(images)

    if dict_images is None or len(dict_images) == 0:
        raise RuntimeError(
            "No FITS images could be loaded."
        )

    # =========================================================
    # CREATE APERTURE CONTAINERS
    # =========================================================

    dict_aper = create_dict_aper(images)
    image_names = list(dict_images.keys())
    filter_params = get_filter_params_from_user()
    initial_fwhm_guess = 18.0
    # =========================================================
    # SOURCE DETECTION + FWHM MEASUREMENT
    # =========================================================
    #
    # Single detection pass:
    #
    #   DAOStarFinder
    #        ↓
    #   footprint filtering
    #        ↓
    #   FWHM measurement
    #
    # The measured FWHM is then used later for the photometric
    # aperture radius (1.5 × FWHM).
    # =========================================================

    print()
    print("=================================================")
    print("SOURCE DETECTION")
    print("=================================================")
    print("### RUNNING SOURCE DETECTION BLOCK V2 ###", flush=True)
    
    print(
        f"Source detection threshold factor: "
        f"{filter_params['threshold_factor']}"
    )
    
    for fname in dict_images.keys():
    
        image_data = dict_images[fname]["clean_data"]
    
        print(f"{fname}: detecting sources...")
    
        found_stars = find_stars(
            image_path=dict_images[fname]["path"],
            image_index=0,
            threshold_factor=filter_params["threshold_factor"],
            apply_filter=True,
            filter_params={
                key: value
                for key, value in filter_params.items()
                if key != "threshold_factor"
            },
            fwhm_guess=initial_fwhm_guess,
            image_data=image_data
        )
    
        print(
            f"DEBUG: find_stars returned "
            f"{0 if found_stars is None else len(found_stars)} sources"
        )
    
        if found_stars is None or len(found_stars) == 0:
    
            print(f"{fname}: no usable sources found.")
    
            dict_aper[fname]["sources found"] = None
            dict_aper[fname]["fwhm"] = None
            dict_aper[fname]["fwhm_n"] = 0
    
            continue
    
        print(
            f"{fname}: {len(found_stars)} sources found "
            "after footprint filtering."
        )

        # -----------------------------------------------------
        # FWHM MEASUREMENT — ONCE
        # -----------------------------------------------------

        print(
            f"{fname}: measuring FWHM..."
        )

        fwhm_final, n_fwhm_final = estimate_fwhm_ensemble(
            stars=found_stars,
            image_data=image_data
        )

        
        if (
            fwhm_final is None
            or not np.isfinite(fwhm_final)
            or fwhm_final <= 0
        ):
            print(f"\n[WARNING] {fname}: FWHM measurement failed.")
        
            while True:
                choice = input(
                    "Choose: [1] Use estimated FWHM = 18 pixels "
                    "[2] Skip this image: "
                ).strip()
        
                if choice == "1":
                    fwhm_final = 18.0
                    n_fwhm_final = 0
                    print(f"{fname}: using estimated FWHM = 18 pixels.")
                    break
        
                elif choice == "2":
                    print(f"{fname}: skipping this image.")
                    fwhm_final = None
                    break
        
                else:
                    print("Invalid choice. Enter 1 or 2.")
        
            if fwhm_final is None:
                dict_aper[fname]["sources found"] = None
                dict_aper[fname]["fwhm"] = None
                dict_aper[fname]["fwhm_n"] = 0
                continue
                

        else:

            print(
                f"{fname}: FWHM = "
                f"{fwhm_final:.2f} px "
                f"({n_fwhm_final} successful fits)"
            )

        # -----------------------------------------------------
        # STORE FINAL SOURCE LIST / FWHM
        # -----------------------------------------------------
        #
        # There is deliberately NO second detection and
        # NO second footprint-filtering step here.
        #
        # The source list returned by find_stars() is already
        # footprint-filtered.
        # -----------------------------------------------------

        dict_aper[fname]["sources found"] = found_stars     
        dict_aper[fname]["fwhm"] = fwhm_final
        dict_aper[fname]["fwhm_n"] = n_fwhm_final

        # Kept for compatibility with any later code that
        # expects this field. No additional merge is performed.


    # =========================================================
    # ASTROMETRY CHOICE
    # =========================================================

    processing_mode = get_processing_mode()
    
    perform_astrometry = processing_mode == "full"
    
    astrometry_settings = None
    print(f"\nSelected processing mode: {processing_mode}")
    if perform_astrometry:
        astrometry_settings = get_astrometry_settings()

    # =========================================================
    # LOAD SAVED WCS — PHOTOMETRY-ONLY MODE
    # =========================================================
    
    if processing_mode == "photometry_only":
    
        astrometric_dir = os.path.join(
            images_dir,
            "astrometric_images"
        )
    
        print("\nLoading saved WCS solutions...")
    
        for fname in dict_images.keys():
    
            base = os.path.splitext(fname)[0]
    
            wcs_path = os.path.join(
                astrometric_dir,
                f"{base}_wcs.fits"
            )
    
            if not os.path.exists(wcs_path):
    
                print(
                    f"[WARNING] Saved astrometric image not found: "
                    f"{wcs_path}"
                )
    
                dict_aper[fname]["manual_wcs"] = None
                continue
    
            try:
    
                with fits.open(wcs_path) as hdul:
    
                    saved_wcs = WCS(
                        hdul[0].header
                    )
    
                dict_aper[fname]["manual_wcs"] = saved_wcs
    
                print(
                    f"[INFO] Loaded saved WCS for {fname}"
                )
    
            except Exception as e:
    
                print(
                    f"[WARNING] Failed to load WCS for "
                    f"{fname}: {e}"
                )
    
                dict_aper[fname]["manual_wcs"] = None
    # =========================================================
    # ASTROMETRY
    # =========================================================

    if perform_astrometry:

        from steps_astrometry import (
            select_astrometric_candidates,
            solve_with_astrometry_net_raw_upload,
            review_astrometric_candidates,
            run_manual_astrometry
        )

        image_names = list(dict_images.keys())

        if len(image_names) == 0:
            raise RuntimeError(
                "No images available for astrometry."
            )

        reference_fname = image_names[0]

        print()
        print("=================================================")
        print("ASTROMETRY / WCS CALIBRATION")
        print("=================================================")

        print(f"Reference image: {reference_fname}")

        # -----------------------------------------------------
        # SOLVE EACH IMAGE
        # -----------------------------------------------------

        for fname in image_names:

            found_stars = dict_aper[fname].get(
                "sources found"
            )

            image_data = dict_images[fname]["data"].astype(float)

            fwhm = dict_aper[fname].get("fwhm")

            if found_stars is None or len(found_stars) == 0:

                print(
                    f"{fname}: no sources available for astrometry."
                )

                dict_aper[fname]["astrometric_candidates"] = None
                dict_aper[fname]["manual_wcs"] = None

                continue

            if fwhm is None:

                print(
                    f"{fname}: no FWHM available; "
                    "skipping astrometry."
                )

                dict_aper[fname]["astrometric_candidates"] = None
                dict_aper[fname]["manual_wcs"] = None

                continue

            # -------------------------------------------------
            # SELECT ASTROMETRIC CANDIDATES
            # -------------------------------------------------

            candidates = select_astrometric_candidates(
                found_stars,
                image_data.shape,
                fwhm
            )

            dict_aper[fname]["astrometric_candidates"] = candidates

            if candidates is None or len(candidates) == 0:

                print(
                    f"{fname}: no suitable astrometric candidates."
                )

                dict_aper[fname]["manual_wcs"] = None

                continue

            # =================================================
            # METHOD 1: AUTOMATIC IMAGE UPLOAD
            # =================================================

            wcs_solution = None

            if astrometry_settings["method"] == "astrometry_net":

                print(
                    f"{fname}: trying automatic image-upload astrometry..."
                )

                wcs_solution = solve_with_astrometry_net_raw_upload(
                    image_path=dict_images[fname]["path"],
                    api_key=astrometry_settings["api_key"],
                    scale_lower_arcmin=SCALE_LOWER_ARCMIN,
                    scale_upper_arcmin=SCALE_UPPER_ARCMIN
                )

                if wcs_solution is not None:

                    dict_aper[fname]["manual_wcs"] = wcs_solution

                    dict_aper[fname][
                        "astrometry_method_used"
                    ] = "image_upload"

                    print(
                        f"{fname}: automatic image-upload "
                        "astrometry succeeded."
                    )

                    continue

                print(
                    f"{fname}: automatic astrometry failed; "
                    "trying manual astrometry..."
                )

            # =================================================
            # METHOD 2: MANUAL ASTROMETRY
            # =================================================

            elif astrometry_settings["method"] != "manual":

                print(
                    f"{fname}: unsupported astrometry method: "
                    f"{astrometry_settings['method']}"
                )

                dict_aper[fname]["manual_wcs"] = None

                continue


            reviewed_candidates = review_astrometric_candidates(
                found_stars=dict_aper[fname]["sources found"],
                image_data=dict_images[fname]["clean_data"],
                fwhm=dict_aper[fname]["fwhm"]
            )


            if (
                reviewed_candidates is None
                or len(reviewed_candidates) == 0
            ):

                print(
                    f"{fname}: no reviewed candidates available "
                    "for manual WCS."
                )

                dict_aper[fname]["manual_wcs"] = None

                continue

            wcs_solution = run_manual_astrometry(
                image_data=dict_images[fname]["clean_data"],
                candidates=reviewed_candidates,
                title=f"Manual astrometry: {fname}"
            )

            dict_aper[fname]["manual_wcs"] = wcs_solution

            if wcs_solution is not None:

                dict_aper[fname][
                    "astrometry_method_used"
                ] = "manual"

                print(
                    f"{fname}: manual WCS created successfully."
                )

            else:

                print(
                    f"{fname}: manual astrometry failed."
                )


    # =========================================================
    # SOURCE COUNT
    # =========================================================

    image_names = list(dict_images.keys())

    if len(image_names) == 0:

        source_count = 0

        print("No images available for source counting.")

    else:

        reference_sources = dict_aper[
            image_names[0]
        ].get("sources found")

        if reference_sources is not None:
            source_count = len(reference_sources)
        else:
            source_count = 0

    print()
    print(
        f"Reference-image source count: {source_count}"
    )

    # =========================================================
    # APERTURE PHOTOMETRY
    # =========================================================
    #
    # build_photometry_table() now:
    #
    #   - uses the per-image FWHM
    #   - calculates aperture flux
    #   - calculates instrumental magnitude
    #   - calculates instrumental magnitude error
    #   - adds RA/Dec when WCS exists

    # =========================================================

    print()
    print("=================================================")
    print("APERTURE PHOTOMETRY")
    print("=================================================")

    dict_aper = perform_aperture_photometry(
        dict_images,
        dict_aper,
        effective_gain=1.0
    )
    filename = image_names[0]
    table = dict_aper[filename].get("aperture phot table")
    
    print("\nMULTI-RADIUS PHOTOMETRY CHECK")
#    print("Columns:", table.colnames if table is not None else "No table")
    
#    if table is not None:
#        print(table[:5])
        
    dict_aper = build_photometry_table(
        dict_images,
        dict_aper,
        aperture_mult=1.5
    )

    # =========================================================
    # NO ASTROMETRY
    # =========================================================

    if processing_mode == "instrumental":
        print()
        print("=================================================")
        print("INSTRUMENTAL PHOTOMETRY")
        print("=================================================")

        for fname in image_names:

            table = dict_aper[fname].get(
                "final_aperture_phot_table"
            )

            if table is None:
                print(
                    f"{fname}: no photometry table to save."
                )
                continue

            fwhm = dict_aper[fname].get(
                "fwhm",
                None
            )

            aperture_radius = dict_aper[fname].get(
                "reference_aperture_radius",
                None
            )


            save_photometry_table(
                photometry_table=table,
                original_filename=fname,
                output_dir=images_dir,
                zp=None,
                zp_sigma=None,
                n_zp_stars=0,
                fwhm=fwhm,
                aperture_radius=aperture_radius,
                astrometry_method="none",
                photsys="INSTRUMENTAL"
            )

        # -----------------------------------------------------
        # DISPLAY FIRST INSTRUMENTAL PHOTOMETRY TABLE
        # -----------------------------------------------------

        print()
        print("=================================================")
        print("FINAL INSTRUMENTAL PHOTOMETRY TABLE — FIRST FRAME")
        print("=================================================")

        if image_names:

            fname = image_names[0]

            table = dict_aper[fname].get(
                "final_aperture_phot_table"
            )

            if table is not None:

                print(f"\nExample frame: {fname}")

                # Show every column name
                print("\nColumn names:")
                print(", ".join(table.colnames))

                # Show the complete table
                print("\nPhotometry data:")
                table.pprint(
                    max_width=-1,
                    max_lines=-1
                )

            else:
                print("No photometry table available for the first frame.")

        else:
            print("No images available.")

        print()
        print("Pipeline complete.")
        return
    # =========================================================
    # ASTROMETRIC IMAGE SAVING
    # =========================================================

    for fname in image_names:

        wcs = dict_aper[fname].get(
            "manual_wcs",
            None
        )

        if wcs is None:
            print(
                f"{fname}: no WCS available; "
                "astrometric image not saved."
            )
            continue

        save_astrometric_image(
            image_data=dict_images[fname]["data"],
            original_header=dict_images[fname]["header"],
            wcs=wcs,
            output_dir=images_dir,
            original_filename=fname,
            original_path=dict_images[fname]["path"]
        )

    # =========================================================
    # PHOTOMETRIC CALIBRATION
    # =========================================================

    from steps_zeropoint import (
        query_field_catalog,
        match_sources_to_catalog,
        compute_zeropoint,
        apply_zeropoint
    )

    print()
    print("=================================================")
    print("PHOTOMETRIC CALIBRATION")
    print("=================================================")

    for fname in image_names:

        table = dict_aper[fname].get(
            "final_aperture_phot_table"
        )

        if table is None:
            print(
                f"{fname}: no photometry table; "
                "skipping calibration."
            )
            continue

        if "RA" not in table.colnames or "Dec" not in table.colnames:

            print(
                f"{fname}: RA/Dec unavailable; "
                "skipping PS1 calibration."
            )
            continue

        wcs = dict_aper[fname].get(
            "manual_wcs",
            None
        )

        if wcs is None:

            print(
                f"{fname}: no WCS available; "
                "skipping PS1 calibration."
            )
            continue

        # -----------------------------------------------------
        # FILTER
        # -----------------------------------------------------

        try:

            filter_name = get_filter_from_header(
                dict_images[fname]["header"]
            )

        except Exception as exc:

            print(
                f"{fname}: could not determine filter: {exc}"
            )
            continue

        if filter_name not in PS1_SUPPORTED_FILTERS:

            print(
                f"{fname}: filter '{filter_name}' is not "
                "supported for PS1 calibration."
            )

            continue

        print(
            f"{fname}: calibrating filter "
            f"'{filter_name}'."
        )

        # -----------------------------------------------------
        # FIELD CENTER
        # -----------------------------------------------------

        ra_center = np.nanmean(
            np.asarray(
                table["RA"],
                dtype=float
            )
        )

        dec_center = np.nanmean(
            np.asarray(
                table["Dec"],
                dtype=float
            )
        )

        if (
            not np.isfinite(ra_center)
            or not np.isfinite(dec_center)
        ):

            print(
                f"{fname}: invalid field center; "
                "skipping calibration."
            )
            continue

        # -----------------------------------------------------
        # QUERY PS1
        # -----------------------------------------------------
        ps1_table = query_field_catalog(
            ra_center,
            dec_center,
            2.0,
            ps1_filter=filter_name
        )

        if ps1_table is None or len(ps1_table) == 0:

            print(
                f"{fname}: no PS1 catalog sources found."
            )
            continue

        # -----------------------------------------------------
        # MATCH SOURCES
        # -----------------------------------------------------

        matched = match_sources_to_catalog(
            table,
            ps1_table,
            filter_name
        )

        if matched is None or len(matched) == 0:

            print(
                f"{fname}: no usable PS1 matches."
            )
            continue

        # -----------------------------------------------------
        # ZERO POINT
        # -----------------------------------------------------

        zp, zp_err, n_zp_stars = (
            compute_zeropoint(
                matched
            )
        )

        if zp is None or not np.isfinite(zp):

            print(
                f"{fname}: zero-point calculation failed."
            )
            continue

        print(
            f"{fname}: ZP = {zp:.4f} "
            f"+/- {zp_err:.4f} "
            f"({n_zp_stars} stars)"
        )

        # -----------------------------------------------------
        # APPLY ZERO POINT
        # -----------------------------------------------------

        calibrated_table = apply_zeropoint(
            table,
            zp,
            zp_err
        )

        # ----------------------------------------------------
        # FINAL CALIBRATED COLUMN ORDER
        # ----------------------------------------------------
        
        calibrated_core_columns = [
            "x",
            "y",
            "RA",
            "Dec",
            "corrected_flux",
            "corrected_flux_error",
            "GC_calibrated_mag",
            "err_GC_calibrated_mag",
            "inst_mag",
            "e_inst_mag",
            "optimal_radius",
        ]
        
        final_order = [
            col
            for col in calibrated_core_columns
            if col in calibrated_table.colnames
        ]
        
        remaining_columns = [
            col
            for col in calibrated_table.colnames
            if col not in final_order
        ]
        
        calibrated_table = calibrated_table[
            final_order + remaining_columns
        ]
        
        dict_aper[fname][
            "calibrated_phot_table"
        ] = calibrated_table

        # -----------------------------------------------------
        # SAVE CALIBRATED TABLE
        # -----------------------------------------------------

        fwhm = dict_aper[fname].get(
            "fwhm",
            None
        )
        
        aperture_radius = dict_aper[fname].get(
            "reference_aperture_radius",
            None
        )

        astrometry_method = dict_aper[fname].get(
            "astrometry_method_used",
            "unknown"
        )

        save_photometry_table(
            photometry_table=calibrated_table,
            original_filename=fname,
            output_dir=images_dir,
            zp=zp,
            zp_sigma=zp_err,
            n_zp_stars=n_zp_stars,
            fwhm=fwhm,
            aperture_radius=aperture_radius,
            astrometry_method=astrometry_method,
            photsys="PS1"
        )



    # =========================================================
    # DISPLAY FIRST FINAL PHOTOMETRY TABLE AS EXAMPLE
    # =========================================================

    print()
    print("=================================================")
    print("FINAL PHOTOMETRY TABLE — FIRST FRAME")
    print("=================================================")

    if image_names:

        fname = image_names[0]

        calibrated_table = dict_aper[fname].get(
            "calibrated_phot_table",
            None
        )

        if calibrated_table is not None:
            table = calibrated_table
        else:
            table = dict_aper[fname].get(
                "final_aperture_phot_table",
                None
            )

        if table is not None:

            print(f"\nExample frame: {fname}")

            display_table = table.copy()

            if "RA" in display_table.colnames and "Dec" in display_table.colnames:

                from astropy.coordinates import Angle
                import astropy.units as u

                display_table["RA"] = [
                    Angle(value, unit=u.deg).to_string(
                        unit=u.hourangle,
                        sep=":",
                        precision=2,
                        pad=True
                    )
                    for value in table["RA"]
                ]

                display_table["Dec"] = [
                    Angle(value, unit=u.deg).to_string(
                        sep=":",
                        precision=2,
                        pad=True,
                        alwayssign=True
                    )
                    for value in table["Dec"]
                ]

            # Show every column name without truncation
            print("\nColumn names:")
            print(", ".join(display_table.colnames))

            # Show the complete table with all columns
            print("\nPhotometry data:")
            
            display_table.pprint(
                max_width=2000,
                max_lines=-1
            )

        else:
            print("No final photometry table available for the first frame.")

    else:
        print("No images available.")


    # =========================================================
    # FINAL SUMMARY
    # =========================================================

    print()
    print("=================================================")
    print("PIPELINE COMPLETE")
    print("=================================================")

    for fname in image_names:

        sources = dict_aper[fname].get(
            "sources found"
        )

        fwhm = dict_aper[fname].get(
            "fwhm"
        )

        wcs = dict_aper[fname].get(
            "manual_wcs"
        )

        if sources is None:
            n_sources = 0
        else:
            n_sources = len(sources)

        if fwhm is not None:
            fwhm_text = f"{fwhm:.2f}px"
        else:
            fwhm_text = "N/A"

        if wcs is not None:
            wcs_text = "yes"
        else:
            wcs_text = "no"

        print(
            f"{fname}: "
            f"sources={n_sources}, "
            f"FWHM={fwhm_text}, "
            f"WCS={wcs_text}"
        )


if __name__ == "__main__":
    main()
