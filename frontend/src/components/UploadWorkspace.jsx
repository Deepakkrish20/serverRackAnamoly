import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  UploadCloud,
  Play,
  RotateCcw,
  Download,
  FileSpreadsheet,
  FileJson,
  LayoutGrid,
  Columns2,
  AlertTriangle,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import BentoKpiRow from './BentoKpiRow.jsx';
import { runImageInspection, triggerTextDownload } from '../api.js';

const VISUAL_TABS = [
  { key: 'highlighted_image', label: 'Bounding Boxes' },
  { key: 'side_by_side_comparison', label: 'Side-by-Side' },
  { key: 'anomaly_heatmap', label: 'Anomaly Heatmap' },
  { key: 'ssim_heatmap', label: 'SSIM Map' },
  { key: 'anomaly_mask', label: 'Binary Mask' },
  { key: 'difference_image', label: 'Pixel Diff' },
];

function UploadDropCard({ label, badge, file, previewUrl, onSelectFile }) {
  const inputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (fileList) => {
    const chosen = fileList && fileList[0];
    if (chosen) {
      onSelectFile(chosen);
    }
  };

  return (
    <article className="bento-card">
      <div className="section-header-row" style={{ marginBottom: '12px' }}>
        <div className="section-title-group">
          <span className="step-pill">{badge}</span>
          <h3 className="section-heading">{label}</h3>
        </div>
        {file && (
          <span className="meta-chip">
            {(file.size / 1024).toFixed(1)} KB
          </span>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".png,.jpg,.jpeg,image/png,image/jpeg"
        style={{ display: 'none' }}
        onChange={(e) => handleFiles(e.target.files)}
      />

      <div
        role="button"
        tabIndex={0}
        className={`dropzone ${dragOver ? 'drag-over' : ''}`}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <div className="dropzone-icon">
          <UploadCloud size={18} />
        </div>
        <div style={{ fontSize: '0.86rem', fontWeight: 650, color: 'var(--text-primary)' }}>
          {file ? `Replace ${file.name}` : 'Drop rack image here or click to browse'}
        </div>
        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          Supports PNG, JPG, JPEG • Baseline &amp; inspection comparison
        </div>
      </div>

      {previewUrl && (
        <div className="preview-frame">
          <img src={previewUrl} alt={`${label} preview`} />
        </div>
      )}
    </article>
  );
}

export default function UploadWorkspace({
  referenceFile,
  inspectionFile,
  onSetReferenceFile,
  onSetInspectionFile,
  result,
  onSetResult,
}) {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [galleryMode, setGalleryMode] = useState('grid');
  const [activeVisualKey, setActiveVisualKey] = useState('highlighted_image');
  const [showRegionsTable, setShowRegionsTable] = useState(true);

  const refUrl = useMemo(
    () => (referenceFile ? URL.createObjectURL(referenceFile) : ''),
    [referenceFile]
  );
  const inspUrl = useMemo(
    () => (inspectionFile ? URL.createObjectURL(inspectionFile) : ''),
    [inspectionFile]
  );

  useEffect(() => {
    return () => {
      if (refUrl) URL.revokeObjectURL(refUrl);
    };
  }, [refUrl]);

  useEffect(() => {
    return () => {
      if (inspUrl) URL.revokeObjectURL(inspUrl);
    };
  }, [inspUrl]);

  const handleAnalyze = async () => {
    if (!referenceFile || !inspectionFile) return;
    setIsAnalyzing(true);
    setErrorMsg('');
    try {
      const payload = await runImageInspection(referenceFile, inspectionFile);
      onSetResult(payload);
      if (!payload.success && payload.error) {
        setErrorMsg(payload.error);
      }
    } catch (err) {
      setErrorMsg(err.message || 'Inspection failed.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleReset = () => {
    onSetReferenceFile(null);
    onSetInspectionFile(null);
    onSetResult(null);
    setErrorMsg('');
  };

  const statusTone = useMemo(() => {
    if (!result) return '';
    if (!result.success || result.status === 'HIGH ANOMALY') return 'err';
    if (result.status === 'REVIEW REQUIRED') return 'warn';
    return 'ok';
  }, [result]);

  const visuals = result?.visuals || {};
  const availableVisuals = VISUAL_TABS.filter((tab) => Boolean(visuals[tab.key]));

  return (
    <div>
      {/* Step 01 & 02: Dual Image Upload + Previews */}
      <div className="section-header-row">
        <div className="section-title-group">
          <span className="step-pill">STEP 01</span>
          <h2 className="section-heading">Reference &amp; Inspection Image Input</h2>
        </div>

        <div className="header-actions">
          <button
            type="button"
            className="btn-pill primary"
            disabled={!referenceFile || !inspectionFile || isAnalyzing}
            onClick={handleAnalyze}
          >
            <Play size={15} />
            <span>{isAnalyzing ? 'Analyzing Rack...' : 'Run Rack Inspection'}</span>
          </button>
          <button
            type="button"
            className="btn-pill"
            disabled={isAnalyzing || (!referenceFile && !inspectionFile && !result)}
            onClick={handleReset}
          >
            <RotateCcw size={15} />
            <span>Reset</span>
          </button>
        </div>
      </div>

      <div className="bento-2col">
        <UploadDropCard
          label="Reference Baseline Rack"
          badge="BASELINE"
          file={referenceFile}
          previewUrl={refUrl}
          onSelectFile={onSetReferenceFile}
        />
        <UploadDropCard
          label="Inspection Target Rack"
          badge="INSPECT"
          file={inspectionFile}
          previewUrl={inspUrl}
          onSelectFile={onSetInspectionFile}
        />
      </div>

      {errorMsg && (
        <div className="alert-banner err" role="alert">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
            <XCircle size={17} />
            <span>{errorMsg}</span>
          </span>
        </div>
      )}

      {result && result.success && (
        <>
          <div className={`alert-banner ${statusTone}`}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
              {statusTone === 'ok' ? (
                <CheckCircle2 size={18} />
              ) : (
                <AlertTriangle size={18} />
              )}
              <span>
                <strong>{result.status}</strong> — {result.status_description}
              </span>
            </span>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem' }}>
              ID: {result.inspection_id}
            </span>
          </div>

          {Array.isArray(result.warnings) && result.warnings.length > 0 && (
            <div className="alert-banner warn">
              <span>Warnings: {result.warnings.join(' | ')}</span>
            </div>
          )}

          {/* Step 03: Bento KPI Row */}
          <BentoKpiRow
            anomalyScore={result.anomaly_score}
            similarityScore={result.similarity_score}
            anomalyAreaPct={result.anomaly_area_percentage}
            anomalyCount={result.anomaly_count}
            status={result.status}
            statusDescription={result.status_description}
          />

          {/* Step 04: Visual Diagnostics Gallery */}
          <article className="bento-card" style={{ marginBottom: '20px' }}>
            <div className="section-header-row">
              <div className="section-title-group">
                <span className="step-pill">STEP 02</span>
                <h2 className="section-heading">Visual Anomaly Diagnostics</h2>
              </div>

              <div className="header-actions">
                <button
                  type="button"
                  className={`pill-tab ${galleryMode === 'grid' ? 'active' : ''}`}
                  style={{ padding: '6px 14px', fontSize: '0.78rem' }}
                  onClick={() => setGalleryMode('grid')}
                >
                  <LayoutGrid size={14} />
                  <span>Grid View</span>
                </button>
                <button
                  type="button"
                  className={`pill-tab ${galleryMode === 'tabs' ? 'active' : ''}`}
                  style={{ padding: '6px 14px', fontSize: '0.78rem' }}
                  onClick={() => setGalleryMode('tabs')}
                >
                  <Columns2 size={14} />
                  <span>Tabbed View</span>
                </button>
              </div>
            </div>

            {galleryMode === 'tabs' ? (
              <div>
                <div className="pill-tabs" style={{ marginBottom: '14px' }}>
                  {availableVisuals.map((tab) => (
                    <button
                      key={tab.key}
                      type="button"
                      className={`pill-tab ${activeVisualKey === tab.key ? 'active' : ''}`}
                      style={{ padding: '7px 14px', fontSize: '0.78rem' }}
                      onClick={() => setActiveVisualKey(tab.key)}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
                {visuals[activeVisualKey] && (
                  <div className="preview-frame" style={{ aspectRatio: '16 / 9' }}>
                    <img src={visuals[activeVisualKey]} alt={activeVisualKey} />
                  </div>
                )}
              </div>
            ) : (
              <div className="bento-2col" style={{ marginBottom: 0 }}>
                {availableVisuals.map((tab) => (
                  <div
                    key={tab.key}
                    style={{
                      background: 'var(--bg-surface-alt)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '16px',
                      padding: '12px',
                    }}
                  >
                    <div style={{ fontSize: '0.8rem', fontWeight: 650, marginBottom: '8px' }}>
                      {tab.label}
                    </div>
                    <div className="preview-frame" style={{ marginTop: 0 }}>
                      <img src={visuals[tab.key]} alt={tab.label} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </article>

          {/* Step 05: Region Localization + Report Export */}
          <div className="bento-2col">
            <article className="bento-card">
              <div className="section-header-row">
                <div className="section-title-group">
                  <span className="step-pill">REGIONS</span>
                  <h3 className="section-heading">
                    Localized Regions ({result.bounding_boxes?.length || 0})
                  </h3>
                </div>
                <button
                  type="button"
                  className="btn-pill"
                  style={{ padding: '5px 12px', fontSize: '0.75rem' }}
                  onClick={() => setShowRegionsTable((v) => !v)}
                >
                  {showRegionsTable ? 'Hide' : 'Show'}
                </button>
              </div>

              {showRegionsTable && (
                result.bounding_boxes && result.bounding_boxes.length > 0 ? (
                  <div style={{ overflowX: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>ID</th>
                          <th>Position (X, Y)</th>
                          <th>Size (W × H)</th>
                          <th>Area px²</th>
                          <th>Area %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.bounding_boxes.map((box) => (
                          <tr key={box.region_id}>
                            <td>#{box.region_id}</td>
                            <td>({box.x}, {box.y})</td>
                            <td>{box.width} × {box.height}</td>
                            <td>{box.contour_area}</td>
                            <td>{Number(box.percentage_of_image_area).toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                    No localized suspicious regions exceeded the contour area threshold.
                  </p>
                )
              )}
            </article>

            <article className="bento-card sand">
              <div className="section-header-row">
                <div className="section-title-group">
                  <span className="step-pill">EXPORT</span>
                  <h3 className="section-heading">Inspection Audit Reports</h3>
                </div>
              </div>
              <p style={{ margin: '0 0 14px 0', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                Download structured audit records containing alignment metrics, SSIM telemetry,
                bounding-box coordinates, and threshold classification.
              </p>

              <div className="meta-chips" style={{ marginBottom: '16px' }}>
                {result.alignment_metrics && (
                  <>
                    <span className="meta-chip">
                      Inliers: {result.alignment_metrics.inlier_count ?? 0}
                    </span>
                    <span className="meta-chip">
                      Aligned: {result.alignment_metrics.alignment_succeeded ? 'Yes' : 'Fallback'}
                    </span>
                  </>
                )}
              </div>

              <div className="header-actions">
                <button
                  type="button"
                  className="btn-pill primary"
                  disabled={!result.reports?.csv_content}
                  onClick={() =>
                    triggerTextDownload(
                      result.reports.csv_content,
                      result.reports.csv_filename,
                      'text/csv;charset=utf-8'
                    )
                  }
                >
                  <FileSpreadsheet size={15} />
                  <span>Download CSV</span>
                </button>
                <button
                  type="button"
                  className="btn-pill"
                  disabled={!result.reports?.json_content}
                  onClick={() =>
                    triggerTextDownload(
                      result.reports.json_content,
                      result.reports.json_filename,
                      'application/json;charset=utf-8'
                    )
                  }
                >
                  <FileJson size={15} />
                  <span>Download JSON</span>
                </button>
              </div>
            </article>
          </div>
        </>
      )}

      {!result && (
        <BentoKpiRow />
      )}
    </div>
  );
}
