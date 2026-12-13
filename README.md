# ServerRack Vision AI

**AI-Based Visual Anomaly Detection and Monitoring System for Data Centre Server Racks**

---

## 1. Project Introduction

**ServerRack Vision AI** is a modular, local-first Python computer vision application designed to assist data centre operations and maintenance teams in inspecting server racks. By comparing a baseline reference image of a server rack in normal operating condition against a newly captured inspection image, the system identifies unexpected visual differences, highlights suspicious regions, computes anomaly metrics, and generates structured inspection reports through an interactive Streamlit dashboard.

This repository currently contains the **Phase 1: Project Setup & Software Foundation**, establishing the directory architecture, virtual environment, dependency management, and initial Streamlit interface.

---

## 2. Problem Statement

Data centre server racks contain critical hardware components—including servers, storage arrays, network switches, status LEDs, power distribution units, and dense cabling—that require regular visual inspection. Manual rack inspections are:

- **Time-consuming and repetitive** across large server rooms.
- **Prone to human oversight**, especially for subtle changes such as a disconnected patch cable, shifted hardware, missing drive bay cover, or altered LED indicator state.
- **Difficult to audit consistently** without standardized visual comparisons and automated inspection logs.

There is a need for an accessible, cost-free, local software solution capable of systematically comparing rack inspection imagery against known-good baselines.

---

## 3. Proposed Solution

ServerRack Vision AI addresses these challenges through a structured computer vision pipeline built entirely on open-source Python libraries:

1. **Image Preprocessing:** Standardizes resolution, color space, and lighting/contrast conditions between reference and inspection images.
2. **Image Alignment:** Registers the inspection image to the reference frame to compensate for minor camera angle or positional shifts.
3. **Anomaly Detection:** Performs structural similarity analysis (SSIM) and pixel/region-level difference evaluation to isolate visual deviations and compute anomaly scores.
4. **Visualization:** Overlays bounding boxes, difference masks, or heatmaps onto the inspection image to clearly highlight suspicious regions.
5. **Report Generation:** Compiles inspection metadata, anomaly scores, and visual outputs into structured reports.
6. **Streamlit Dashboard:** Provides an intuitive web-based user interface for uploading images, reviewing detected anomalies, and exporting reports locally.

---

## 4. Project Objectives

- Establish a clean, modular, and maintainable Python project architecture suitable for iterative development and unit testing.
- Run entirely on a local Windows 10/11 workstation without paid APIs, paid subscriptions, or cloud dependencies.
- Provide reproducible environment configuration using a dedicated Python virtual environment (`venv`) and pinned dependencies in `requirements.txt`.
- Deliver a responsive, user-friendly Streamlit interface for visual rack inspection and reporting in subsequent phases.

---

## 5. Technology Stack

| Component / Library | Version | Purpose |
|---|---|---|
| **Python** | 3.13.2 | Core programming language |
| **OpenCV (`opencv-python`)** | 5.1.0.95 | Computer vision, image alignment, and image processing |
| **NumPy** | 2.5.5 | Numerical array operations |
| **scikit-image** | 0.26.0 | Structural Similarity Index (SSIM) and image metrics |
| **Streamlit** | 1.68.0 | Interactive local web dashboard |
| **Pillow** | 13.0.0 | Image loading, conversion, and handling |
| **Pandas** | 3.1.2 | Tabular data handling and inspection reporting |

---

## 6. Directory Structure

```text
ServerRackVisionAI/
│
├── app.py                        # Streamlit application entry point
│
├── modules/                      # Core computer vision and reporting modules
│   ├── __init__.py
│   ├── image_preprocessing.py    # Image resizing, normalization, and filtering
│   ├── image_alignment.py        # Feature-based / homography alignment
│   ├── anomaly_detection.py      # SSIM and difference-based anomaly scoring
│   ├── visualization.py          # Anomaly overlays, bounding boxes, and heatmaps
│   ├── report_generation.py      # CSV and JSON inspection report export
│   └── live_camera.py            # Thread-safe, lag-free live camera monitoring
│
├── dataset/                      # Input image storage
│   ├── normal/                   # Reference normal-condition rack images
│   └── test/                     # Inspection images for evaluation
│
├── output/                       # Generated visual outputs and reports
│
├── assets/                       # Static assets (logos, sample diagrams, UI media)
│
├── tests/                        # Unit and integration tests
│   ├── test_preprocessing.py
│   ├── test_alignment.py
│   ├── test_anomaly_detection.py
│   ├── test_dashboard.py
│   ├── test_report_generation.py
│   └── test_live_camera.py
│
├── venv/                         # Local Python virtual environment (ignored by Git)
├── requirements.txt              # Pinned Python package dependencies
├── README.md                     # Project documentation
└── .gitignore                    # Git exclusion rules
```

---

## 7. Environment Setup Instructions

### Prerequisites

- **Operating System:** Windows 10 or Windows 11
- **Python:** Python 3.10+ (verified on Python 3.13.2)
- **IDE:** Visual Studio Code (recommended)

### Create and Activate Virtual Environment

Open a terminal inside the `ServerRackVisionAI` directory:

**PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Command Prompt (cmd.exe):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

---

## 8. Installation Commands

With the virtual environment activated, install the required dependencies from `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To verify that all core libraries are installed and importable:

```powershell
python -c "import cv2, numpy, skimage, streamlit, PIL, pandas; print('All libraries imported successfully.')"
```

---

## 9. Application Execution Instructions

Ensure the virtual environment is activated, then run the Streamlit application from the `ServerRackVisionAI` root directory:

```powershell
streamlit run app.py
```

Streamlit will start a local web server (typically accessible at `http://localhost:8501`) and display the **ServerRack Vision AI** initialization dashboard.

---

## 10. Phase 03 – Anomaly Detection Modules

### Module 01: Structural Similarity Analysis (SSIM)

Implemented in `modules/anomaly_detection.py` using `scikit-image`'s `structural_similarity` and reusing Phase 02 grayscale preprocessing (`modules/image_preprocessing.py`) and alignment validation (`modules/image_alignment.py`):

- **`calculate_ssim()`**: Computes the scalar overall SSIM score in `[-1.0, 1.0]` (`1.0` = structurally identical).
- **`generate_ssim_difference_map()`**: Returns an `SSIMComparisonResult` containing the overall SSIM score, raw float32 SSIM map, normalized float32 local difference map in `[0.0, 1.0]` (`1.0 - clip(ssim_map, 0.0, 1.0)`), normalized `uint8` difference map in `[0, 255]`, and `SSIMComparisonInfo` metadata.
- **`compare_phase2_outputs()`**: Consumes `PreprocessedImageResult` and `AlignmentResult` directly and blocks unaligned fallback images by default.
- **Expected input format**: 2D grayscale `(H, W)` or 3D/4D BGR/BGRA `(H, W, 3|4)` arrays with matching dimensions (`uint8` in `[0, 255]` or finite floats in `[0.0, 1.0]` / `[0.0, 255.0]`).

### Module 02: Pixel-Level Difference Analysis

Implemented in `modules/anomaly_detection.py` using OpenCV (`cv2.absdiff`, `cv2.threshold`) and NumPy while reusing Phase 02 color standardization, grayscale conversion, and Gaussian smoothing:

- **`calculate_pixel_difference()`**: Computes 3-channel BGR absolute difference (`cv2.absdiff`) to preserve color-only changes (such as status LED color shifts), reduces to grayscale, applies configurable Gaussian smoothing (`gaussian_kernel_size`, default `3`), and normalizes intensity into `[0.0, 1.0]`.
- **`apply_difference_threshold()`**: Converts a grayscale difference map into a binary mask (`{0, 255}`) using `"binary"` (fixed cutoff in `[0, 255]`, default `25`) or `"otsu"` thresholding.
- **`generate_difference_mask()`** & **`generate_difference_mask_from_phase2()`**: Produce the absolute difference image, grayscale difference image, binary mask, normalized map, and descriptive `PixelDifferenceStats` (mean, std, min, max, normalized stats, changed pixel count/percentage).
- **Threshold Limitations**: Fixed `"binary"` thresholds too low (`< 15`) are sensitive to lighting drift and sensor noise, whereas high thresholds (`> 60`) may suppress subtle changes. `"otsu"` automatically splits intensity distributions and can over-segment background noise when no major physical change exists (uniform zero maps are guarded to return an empty mask).

### Module 03: Anomaly Mask Generation and Suspicious Region Localization

Implemented in `modules/anomaly_detection.py` by combining Module 01 (SSIM difference) and Module 02 (pixel difference) outputs:

- **`combine_difference_maps()`**: Normalizes both SSIM and pixel difference maps into `[0.0, 1.0]` and combines them via configurable weights (`ssim_weight=0.6`, `pixel_weight=0.4` by default).
- **`generate_anomaly_mask()`**: Thresholds the combined difference map (`"binary"` or `"otsu"`) and applies configurable OpenCV morphological cleanup (`opening`, optional `erosion`, `closing`, and optional `dilation`) to suppress speckle noise while preserving changed regions.
- **`detect_anomaly_contours()`** & **`filter_anomaly_regions()`**: Extracts external contours with `cv2.findContours()`, computes bounding-box geometry (`x`, `y`, `width`, `height`, `contour_area`, `percentage_of_image_area`), and filters out regions below `min_contour_area`.
- **`detect_suspicious_regions()`** & **`detect_suspicious_regions_from_phase2()`**: Orchestrate end-to-end Module 01 + 02 + 03 localization while treating outputs strictly as suspicious visual change regions (not confirmed equipment failures).

### Module 04: Anomaly Scoring and Visualization

Implemented across `modules/anomaly_detection.py` and `modules/visualization.py`:

- **Explainable Scoring Formula (`calculate_anomaly_score()`)**: Combines four normalized `[0.0, 1.0]` indicators from Modules 01–03 into a `[0.0, 100.0]` visual difference severity index:
  - `S_ssim = 1.0 - clip(ssim_score, 0.0, 1.0)` (global structural dissimilarity)
  - `S_pixel = clip(pixel_normalized_mean / pixel_intensity_scale, 0.0, 1.0)` (default `pixel_intensity_scale = 0.25`)
  - `S_area = clip(total_suspicious_area_percentage / area_saturation_percentage, 0.0, 1.0)` (default `area_saturation_percentage = 20.0%`)
  - `S_local = mean(ssim_difference_map[anomaly_mask > 0])` when filtered suspicious regions exist, else `0.0`
  - `Score = 100.0 * (w_ssim*S_ssim + w_pixel*S_pixel + w_area*S_area + w_local*S_local)` (default normalized weights: `0.30, 0.20, 0.30, 0.20`).
  - *Note*: The score quantifies visual change severity only and does **not** represent a probability of equipment failure.
- **Configurable Status Categories (`AnomalyScoringConfig`)**:
  - `NORMAL` (`< 10.0`): *No significant visual anomalies detected.*
  - `REVIEW REQUIRED` (`10.0 <= score < 35.0`): *Potential visual differences detected.*
  - `HIGH ANOMALY` (`>= 35.0`): *Significant visual differences detected.*
- **Visualizations (`modules/visualization.py`)**: Non-destructive generation of SSIM difference heatmaps (`create_ssim_heatmap`), pixel-difference colormaps (`create_pixel_difference_visualization`), combined heatmaps/overlays (`create_combined_anomaly_heatmap`), binary mask views (`create_binary_mask_visualization`), labeled bounding boxes (`draw_suspicious_regions`), and side-by-side comparisons (`create_side_by_side_comparison`).
- **Structured Result (`AnomalyInspectionResult`)**: Bundles `status`, `status_description`, `anomaly_score`, `similarity_score`, `anomaly_area_percentage`, `anomaly_count`, `bounding_boxes`, heatmaps, binary mask, highlighted image, side-by-side image, `score_breakdown`, `warnings`, and `errors`.

### Module 05: Complete Anomaly Detection Engine (`detect_anomalies`)

Implemented in `modules/anomaly_detection.py` (and re-exported from `modules/__init__.py`) with zero dependency on Streamlit:

- **End-to-End Detection Workflow**:
  1. **Input Validation & Preprocessing (Phase 02)**: Accepts file paths (`str`/`Path`), raw JPG/PNG `bytes`, or NumPy arrays (`uint8` / finite float), validates formats and dimensions, preserves aspect ratio, applies Gaussian noise reduction, and enhances local contrast via LAB-space CLAHE.
  2. **Geometric Alignment (Phase 02)**: Detects ORB keypoints, matches with Lowe's ratio test, estimates RANSAC homography, and validates scale, shear, rotation, perspective, and canvas coverage safeguards.
  3. **SSIM & Pixel Difference Analysis (Modules 01 & 02)**: Computes global/local SSIM (`[-1.0, 1.0]`) and BGR-to-grayscale `cv2.absdiff()` maps.
  4. **Mask Fusion, Cleanup & Localization (Module 03)**: Combines normalized difference maps (`0.6*SSIM + 0.4*Pixel`), applies thresholding and morphological opening/closing/dilation, and extracts `cv2.findContours()` regions filtered by minimum area.
  5. **Scoring & Visualization (Module 04)**: Produces a normalized `0.0–100.0` anomaly score, status label, heatmaps, binary mask, and non-destructive bounding-box highlights.

- **Output Contract (`detect_anomalies(reference_image, inspection_image, config=None)`)**:
  - `success` (`bool`): `True` if preprocessing, alignment (or allowed fallback), and analysis completed; `False` otherwise.
  - `status` (`str | None`): `"NORMAL"`, `"REVIEW REQUIRED"`, `"HIGH ANOMALY"`, or `None` on failure.
  - `anomaly_score` (`float`): `0.0` to `100.0` visual difference severity index.
  - `similarity_score` (`float`): Global SSIM score in `[-1.0, 1.0]`.
  - `anomaly_area_percentage` (`float`): Percentage (`0.0`–`100.0`) of total filtered contour area relative to processed reference image area.
  - `anomaly_count` (`int`): Count of filtered suspicious regions.
  - `bounding_boxes` (`list[dict]`): Pixel coordinates in the processed reference image frame `(width, height)` with top-left origin `(0, 0)`: `{"region_id", "x", "y", "width", "height", "contour_area", "percentage_of_image_area"}`.
  - `difference_image` (`np.ndarray | None`): 2D `(H, W)` `uint8` grayscale difference map (`[0, 255]`).
  - `ssim_heatmap`, `anomaly_heatmap`, `highlighted_image` (`np.ndarray | None`): 3D `(H, W, 3)` `uint8` **BGR** images matching the processed reference `(H, W)` dimensions (convert with `bgr_to_rgb()` before displaying in Streamlit/Pillow).
  - `anomaly_mask` (`np.ndarray | None`): 2D `(H, W)` `uint8` binary mask (`{0, 255}`).
  - `warnings` (`list[str]`): Non-fatal warnings (e.g., fallback alignment usage).
  - `error` (`str | None`): Clear diagnostic message when `success` is `False`; `None` on success.

- **Integration Example (Streamlit-Independent)**:
  ```python
  from modules import AnomalyDetectionConfig, detect_anomalies
  from modules.image_preprocessing import bgr_to_rgb

  result = detect_anomalies(reference_bytes, inspection_bytes)
  if result["success"]:
      print(result["status"], result["anomaly_score"], result["bounding_boxes"])
      rgb_highlighted = bgr_to_rgb(result["highlighted_image"])
  else:
      print("Inspection failed:", result["error"])
  ```

- **Running the Test Suite & Observed Results**:
  ```powershell
  .\venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
  - **Suite Verification**: `Ran 46 tests in 3.696s — OK` across `tests/test_preprocessing.py`, `tests/test_alignment.py`, and `tests/test_anomaly_detection.py`.
  - **Observed Synthetic Scenario Metrics (`640x480` rack scene)**:
    - Identical images: `status=NORMAL`, `anomaly_score=0.0`, `similarity_score=1.0`, `anomaly_count=0`.
    - Missing visible bay: `status=REVIEW REQUIRED`, `anomaly_score=25.1147`, `similarity_score=0.9561`, `anomaly_area_percentage=6.2113%`, `anomaly_count=1`.
    - Displaced component: `status=REVIEW REQUIRED`, `anomaly_score=19.8764`, `similarity_score=0.973392`, `anomaly_area_percentage=4.0381%`, `anomaly_count=2`.
    - Open vs. closed inner rack door: `status=HIGH ANOMALY`, `anomaly_score=58.4779`, `similarity_score=0.697109`, `anomaly_area_percentage=49.2673%`, `anomaly_count=1`.
    - Minor brightness shift (`+10`): `status=NORMAL`, `anomaly_score=2.8269`, `similarity_score=0.982985`, `anomaly_count=0`.
    - Minor Gaussian noise (`sigma=6.0`): `status=NORMAL`, `anomaly_score=5.9911`, `similarity_score=0.863257`, `anomaly_count=0`.
    - Multiple changed bays: `status=HIGH ANOMALY`, `anomaly_score=56.7301`, `similarity_score=0.834099`, `anomaly_area_percentage=24.8441%`, `anomaly_count=3`.
    - Different resolutions (`640x480` vs. `400x300` with bay change): `status=HIGH ANOMALY`, `anomaly_score=40.5105`, `similarity_score=0.818688`, `anomaly_area_percentage=13.5029%`.
    - Invalid file / failed alignment: `success=False`, `status=None`, diagnostic `error` populated.

- **Known Limitations**:
  - **Synthetic Validation**: Current unit tests verify deterministic pipeline behavior on synthetic rack imagery and do not establish real-world data centre field accuracy.
  - **Visual Difference vs. Equipment Failure**: Detected regions and scores measure visual pixel/structural divergence only and do not classify confirmed hardware faults.
  - **Resolution & Resampling Artifacts**: Large resolution mismatches between reference and inspection images introduce minor interpolation softening along sharp edges, which can generate small residual edge contours.
  - **Extreme Lighting / Occlusion**: Severe glare, shadows, or full-cabinet occlusions (e.g., an opaque solid door covering all ORB landmarks) can cause alignment rejection unless reference landmarks remain visible.

---

## 11. Live Camera Monitoring Mode (`modules/live_camera.py`)

In addition to manual image uploads, `app.py` includes a fully automated **Live Camera Monitoring** mode designed for responsive, lag-free local operation:

- **One-Click Full Automation**:
  - Clicking **Start Automatic Monitoring** opens the camera stream, waits briefly for auto-exposure warm-up (`1.2s`), **automatically captures the baseline reference** (or loads a saved baseline from `dataset/normal/live_baseline.png` if enabled), and continuously runs background inspections.
- **Decoupled Lag-Free Architecture**:
  - `LiveCameraStream` runs a dedicated OpenCV capture thread (`cv2.CAP_DSHOW` on Windows for webcam indices, plus RTSP/HTTP stream URL support) that drains incoming frames continuously and retains only the freshest frame (`CAP_PROP_BUFFERSIZE=1`).
  - `LiveInspectionMonitor` runs `detect_anomalies()` in a separate background worker thread on a configurable interval (`1.0s`–`10.0s`, default `2.5s`) so heavy CV computation never stutters the live video preview.
  - `@st.fragment(run_every=0.35)` updates only the live viewport in Streamlit without reloading the full page.
- **Alert Confirmation & Auto-Export**: Tracks consecutive anomaly detections (`confirmation_frames`, default `2`) before raising a confirmed alert banner and automatically saving CSV, JSON, and highlighted PNG evidence files into `output/` (with configurable cooldown).

---

## 12. Development Roadmap

- **Phase 1: Project Setup (Completed)** — Repository structure, virtual environment, dependency installation, `.gitignore`, documentation, and initial Streamlit application.
- **Phase 2: Image Preprocessing & Alignment (Completed)** — Image validation, aspect-ratio-preserving resizing, noise reduction, CLAHE/contrast normalization, and ORB + RANSAC alignment with geometric safeguards.
- **Phase 3: Anomaly Detection Engine (Completed — Modules 01–05)** — SSIM (`Module 01`), pixel difference (`Module 02`), combined anomaly mask & localization (`Module 03`), scoring & visualizations (`Module 04`), and unified `detect_anomalies()` pipeline (`Module 05`).
- **Phase 4: Visualization & Reporting (Completed)** — Visual highlight overlays and structured CSV/JSON inspection report generation (`modules/report_generation.py`).
- **Phase 5: Dashboard Integration & Live Monitoring (Completed)** — Full Streamlit dashboard (`app.py`) supporting both Image Upload Inspection and lag-free Live Camera Monitoring (`modules/live_camera.py`).
