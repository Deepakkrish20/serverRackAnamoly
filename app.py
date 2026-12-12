"""Streamlit dashboard for ServerRack Vision AI (Phase 02 Demonstration)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.image_alignment import AlignmentConfig, AlignmentResult, align_inspection_image
from modules.image_preprocessing import (
    ImageValidationError,
    PreprocessedImageResult,
    PreprocessingConfig,
    bgr_to_rgb,
    preprocess_from_source,
)


def _build_sidebar_configs() -> tuple[PreprocessingConfig, AlignmentConfig]:
    """Render sidebar controls and return validated preprocessing and alignment configs."""
    st.sidebar.header("Pipeline Configuration")

    with st.sidebar.expander("Preprocessing Settings", expanded=True):
        max_width = st.number_input(
            "Max Processed Width (px)", min_value=128, max_value=3840, value=1280, step=64
        )
        max_height = st.number_input(
            "Max Processed Height (px)", min_value=128, max_value=2160, value=960, step=64
        )
        noise_filter = st.selectbox(
            "Noise Reduction Filter",
            options=["gaussian", "median", "both", "none"],
            index=0,
        )
        gaussian_k = st.select_slider("Gaussian Kernel Size", options=[3, 5, 7], value=3)
        median_k = st.select_slider("Median Kernel Size", options=[3, 5, 7], value=3)
        use_clahe = st.checkbox("Enable CLAHE Local Contrast", value=True)
        clahe_clip = st.slider(
            "CLAHE Clip Limit", min_value=1.0, max_value=5.0, value=2.0, step=0.25
        )
        apply_contrast_norm = st.checkbox("Enable Contrast Normalization", value=False)
        contrast_strength = st.slider(
            "Contrast Normalization Strength",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            disabled=not apply_contrast_norm,
        )

    with st.sidebar.expander("ORB Alignment Settings", expanded=False):
        n_features = st.slider(
            "ORB Max Features", min_value=200, max_value=4000, value=1500, step=100
        )
        lowe_ratio = st.slider(
            "Lowe's Ratio Threshold", min_value=0.50, max_value=0.90, value=0.75, step=0.05
        )
        ransac_thresh = st.slider(
            "RANSAC Reprojection Threshold (px)",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
        )
        min_inliers = st.slider("Minimum RANSAC Inliers", min_value=4, max_value=50, value=8, step=1)
        min_coverage = st.slider(
            "Minimum Canvas Coverage (%)", min_value=20, max_value=90, value=50, step=5
        )

    prep_cfg = PreprocessingConfig(
        target_max_width=int(max_width),
        target_max_height=int(max_height),
        noise_filter=noise_filter,  # type: ignore[arg-type]
        gaussian_kernel_size=int(gaussian_k),
        median_kernel_size=int(median_k),
        apply_contrast_norm=bool(apply_contrast_norm),
        contrast_norm_strength=float(contrast_strength),
        use_clahe=bool(use_clahe),
        clahe_clip_limit=float(clahe_clip),
    )
    align_cfg = AlignmentConfig(
        n_features=int(n_features),
        lowe_ratio_threshold=float(lowe_ratio),
        ransac_reproj_threshold=float(ransac_thresh),
        min_inliers=int(min_inliers),
        min_canvas_coverage=float(min_coverage) / 100.0,
    )
    return prep_cfg, align_cfg


def _render_preprocessing_metrics_table(
    ref_res: PreprocessedImageResult,
    insp_res: PreprocessedImageResult,
) -> None:
    """Display original vs. processed image metrics for both inputs."""
    rm = ref_res.metrics
    im = insp_res.metrics
    df = pd.DataFrame(
        [
            {
                "Image": "Reference (Normal)",
                "Original Size": f"{rm.original_width} x {rm.original_height}",
                "Processed Size": f"{rm.processed_width} x {rm.processed_height}",
                "Original Brightness": f"{rm.original_brightness:.2f}",
                "Processed Brightness": f"{rm.processed_brightness:.2f}",
                "Original Contrast (Std)": f"{rm.original_contrast_std:.2f}",
                "Processed Contrast (Std)": f"{rm.processed_contrast_std:.2f}",
            },
            {
                "Image": "Inspection (Current)",
                "Original Size": f"{im.original_width} x {im.original_height}",
                "Processed Size": f"{im.processed_width} x {im.processed_height}",
                "Original Brightness": f"{im.original_brightness:.2f}",
                "Processed Brightness": f"{im.processed_brightness:.2f}",
                "Original Contrast (Std)": f"{im.original_contrast_std:.2f}",
                "Processed Contrast (Std)": f"{im.processed_contrast_std:.2f}",
            },
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_alignment_section(
    ref_res: PreprocessedImageResult,
    align_res: AlignmentResult,
) -> None:
    """Render alignment status, registration metrics, and aligned/fallback output."""
    m = align_res.metrics

    st.subheader("3. Image Alignment & Registration")
    if m.aligned_successfully:
        st.success(f"Alignment Status: {m.alignment_status} — Inspection image registered to reference frame.")
    else:
        st.error(
            f"Alignment Status: {m.alignment_status} — {m.failure_reason or 'Registration failed.'}"
        )
        st.warning(
            "Controlled Fallback Active: Displaying resized unaligned inspection image. "
            "Do not use unaligned outputs for downstream anomaly comparison."
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Reference Keypoints", m.reference_keypoints)
    c2.metric("Inspection Keypoints", m.inspection_keypoints)
    c3.metric("Matched Features", m.matched_features)
    c4.metric("RANSAC Inliers", m.ransac_inliers)
    c5.metric("Inlier Ratio", f"{m.inlier_ratio * 100.0:.1f}%")

    c6, c7, c8 = st.columns(3)
    c6.metric("Alignment Status", m.alignment_status)
    c7.metric("Valid Canvas Coverage", f"{m.valid_canvas_coverage * 100.0:.1f}%")
    rot_display = (
        f"{m.estimated_rotation_deg:.2f} deg"
        if m.estimated_rotation_deg is not None
        else "N/A"
    )
    c8.metric("Estimated Rotation", rot_display)

    out_col1, out_col2 = st.columns(2)
    with out_col1:
        st.image(
            bgr_to_rgb(ref_res.processed_bgr),
            caption="Preprocessed Reference Image (Target Frame)",
            use_container_width=True,
        )
    with out_col2:
        caption = (
            "Aligned Inspection Image (Warped to Reference)"
            if m.aligned_successfully
            else "Unaligned Fallback Inspection Image"
        )
        st.image(
            bgr_to_rgb(align_res.aligned_bgr),
            caption=caption,
            use_container_width=True,
        )


def main() -> None:
    """Render the ServerRack Vision AI Phase 02 dashboard."""
    st.set_page_config(
        page_title="ServerRack Vision AI — Phase 02",
        page_icon="🖥️",
        layout="wide",
    )

    st.title("ServerRack Vision AI")
    st.caption(
        "AI-Based Visual Anomaly Detection and Monitoring System for Data Centre Server Racks"
    )
    st.info(
        "Phase 02: Image Preprocessing & Alignment Engine — Upload a normal-condition reference "
        "image and a current inspection image to validate, preprocess, and align both views."
    )

    prep_cfg, align_cfg = _build_sidebar_configs()

    upload_col1, upload_col2 = st.columns(2)
    with upload_col1:
        ref_file = st.file_uploader(
            "Upload Reference Server Rack Image (Normal)",
            type=["jpg", "jpeg", "png"],
            key="reference_uploader",
        )
    with upload_col2:
        insp_file = st.file_uploader(
            "Upload Inspection Server Rack Image (Current)",
            type=["jpg", "jpeg", "png"],
            key="inspection_uploader",
        )

    if ref_file is None or insp_file is None:
        st.markdown(
            "Please upload both a **Reference** image and an **Inspection** image "
            "(JPG, JPEG, or PNG) to begin preprocessing and alignment."
        )
        return

    try:
        ref_bytes = ref_file.getvalue()
        insp_bytes = insp_file.getvalue()

        with st.spinner("Validating and preprocessing images..."):
            ref_result = preprocess_from_source(
                ref_bytes, filename=ref_file.name, config=prep_cfg
            )
            insp_result = preprocess_from_source(
                insp_bytes, filename=insp_file.name, config=prep_cfg
            )
    except ImageValidationError as exc:
        st.error(f"Image Validation Error: {exc}")
        return
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        st.error(f"Unexpected preprocessing error: {exc}")
        return

    st.subheader("1. Original Uploaded Images")
    orig_c1, orig_c2 = st.columns(2)
    with orig_c1:
        st.image(
            bgr_to_rgb(ref_result.original_bgr),
            caption=f"Original Reference ({ref_result.metrics.original_width}x{ref_result.metrics.original_height})",
            use_container_width=True,
        )
    with orig_c2:
        st.image(
            bgr_to_rgb(insp_result.original_bgr),
            caption=f"Original Inspection ({insp_result.metrics.original_width}x{insp_result.metrics.original_height})",
            use_container_width=True,
        )

    run_pipeline = st.button("Run Preprocessing & Alignment", type="primary")
    if not run_pipeline and "phase2_ran" not in st.session_state:
        st.caption("Adjust settings in the sidebar if needed, then click **Run Preprocessing & Alignment**.")
        return

    st.session_state["phase2_ran"] = True

    st.subheader("2. Preprocessed Images & Quality Metrics")
    proc_c1, proc_c2 = st.columns(2)
    with proc_c1:
        st.image(
            bgr_to_rgb(ref_result.processed_bgr),
            caption=f"Preprocessed Reference ({ref_result.metrics.processed_width}x{ref_result.metrics.processed_height})",
            use_container_width=True,
        )
    with proc_c2:
        st.image(
            bgr_to_rgb(insp_result.processed_bgr),
            caption=f"Preprocessed Inspection ({insp_result.metrics.processed_width}x{insp_result.metrics.processed_height})",
            use_container_width=True,
        )

    _render_preprocessing_metrics_table(ref_result, insp_result)

    with st.spinner("Running ORB feature matching and RANSAC registration..."):
        align_result = align_inspection_image(
            ref_result.processed_bgr,
            insp_result.processed_bgr,
            config=align_cfg,
        )

    _render_alignment_section(ref_result, align_result)


if __name__ == "__main__":
    main()
