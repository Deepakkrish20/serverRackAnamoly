import React, { useEffect, useRef, useState } from 'react';
import {
  Play,
  Square,
  Camera,
  Save,
  Upload,
  Trash2,
  Video,
  FileSpreadsheet,
  FileJson,
  AlertTriangle,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import BentoKpiRow from './BentoKpiRow.jsx';
import {
  startLiveMonitoring,
  stopLiveMonitoring,
  updateLiveConfig,
  captureLiveBaseline,
  saveLiveBaseline,
  uploadLiveBaseline,
  clearLiveBaseline,
  fetchLiveState,
  triggerTextDownload,
} from '../api.js';

function SwitchToggle({ label, checked, onChange }) {
  return (
    <label className="toggle-item" onClick={() => onChange(!checked)}>
      <span className={`toggle-switch ${checked ? 'on' : ''}`}>
        <span className="toggle-knob" />
      </span>
      <span>{label}</span>
    </label>
  );
}

export default function LiveCameraWorkspace({ liveState, onLiveStateChange }) {
  const [sourceType, setSourceType] = useState('webcam');
  const [webcamIndex, setWebcamIndex] = useState('0');
  const [rtspUrl, setRtspUrl] = useState('');
  const [intervalSec, setIntervalSec] = useState(3.0);
  const [confirmFrames, setConfirmFrames] = useState(2);
  const [autoCaptureBaseline, setAutoCaptureBaseline] = useState(true);
  const [autoLoadSavedBaseline, setAutoLoadSavedBaseline] = useState(true);
  const [autoSaveAlerts, setAutoSaveAlerts] = useState(true);

  const [busyAction, setBusyAction] = useState(false);
  const [actionBanner, setActionBanner] = useState(null);
  const [streamEpoch, setStreamEpoch] = useState(Date.now());
  const baselineUploadRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;

    const poll = async () => {
      if (inFlight || cancelled) return;
      inFlight = true;
      try {
        const state = await fetchLiveState();
        if (!cancelled) {
          onLiveStateChange(state);
        }
      } catch {
        // Keep last state while backend restarts
      } finally {
        inFlight = false;
      }
    };

    poll();
    const timer = setInterval(poll, 900);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [onLiveStateChange]);

  const effectiveSource = sourceType === 'webcam' ? webcamIndex : rtspUrl.trim();

  const handleStart = async () => {
    setBusyAction(true);
    setActionBanner(null);
    try {
      const resp = await startLiveMonitoring({
        source: effectiveSource,
        inspection_interval_sec: Number(intervalSec),
        confirmation_frames: Number(confirmFrames),
        auto_capture_baseline: autoCaptureBaseline,
        auto_load_saved_baseline: autoLoadSavedBaseline,
        auto_save_alert_reports: autoSaveAlerts,
      });
      setStreamEpoch(Date.now());
      if (!resp.success) {
        setActionBanner({ tone: 'err', text: resp.message || 'Unable to open camera source.' });
      } else {
        setActionBanner({ tone: 'ok', text: resp.message || 'Live monitoring active.' });
      }
      const next = await fetchLiveState();
      onLiveStateChange(next);
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const handleStop = async () => {
    setBusyAction(true);
    try {
      await stopLiveMonitoring();
      const next = await fetchLiveState();
      onLiveStateChange(next);
      setActionBanner({ tone: 'warn', text: 'Camera feed stopped.' });
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const syncRuntimeConfig = async (patch) => {
    const nextConfig = {
      inspection_interval_sec: Number(patch.intervalSec ?? intervalSec),
      confirmation_frames: Number(patch.confirmFrames ?? confirmFrames),
      auto_capture_baseline: patch.autoCaptureBaseline ?? autoCaptureBaseline,
      auto_save_alert_reports: patch.autoSaveAlerts ?? autoSaveAlerts,
    };
    if (liveState?.is_running) {
      try {
        await updateLiveConfig(nextConfig);
      } catch {
        // Non-fatal config sync error
      }
    }
  };

  const handleCaptureBaseline = async () => {
    setBusyAction(true);
    try {
      const res = await captureLiveBaseline();
      setActionBanner({
        tone: res.success ? 'ok' : 'err',
        text: res.message || (res.success ? 'Baseline captured from live frame.' : 'Capture failed.'),
      });
      onLiveStateChange(await fetchLiveState());
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const handleSaveBaseline = async () => {
    setBusyAction(true);
    try {
      const res = await saveLiveBaseline();
      setActionBanner({
        tone: res.success ? 'ok' : 'err',
        text: res.success ? `Baseline saved to ${res.path}` : res.error || 'Save failed.',
      });
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const handleUploadBaselineFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusyAction(true);
    try {
      const res = await uploadLiveBaseline(file);
      setActionBanner({
        tone: res.success ? 'ok' : 'err',
        text: res.success ? `Reference baseline loaded: ${file.name}` : res.error || 'Upload failed.',
      });
      onLiveStateChange(await fetchLiveState());
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
      e.target.value = '';
    }
  };

  const handleClearBaseline = async () => {
    setBusyAction(true);
    try {
      await clearLiveBaseline();
      setActionBanner({ tone: 'warn', text: 'Reference baseline cleared.' });
      onLiveStateChange(await fetchLiveState());
    } catch (err) {
      setActionBanner({ tone: 'err', text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const isRunning = Boolean(liveState?.is_running);
  const snapshot = liveState?.snapshot || null;
  const result = snapshot?.result || null;
  const savedHistory = liveState?.saved_alerts_history || [];

  const liveBannerTone = (() => {
    if (liveState?.stream_error) return 'err';
    if (!snapshot) return null;
    if (snapshot.error) return 'err';
    if (snapshot.confirmed_alert) return 'err';
    if (snapshot.effective_status === 'REVIEW REQUIRED' || snapshot.effective_status === 'PENDING CONFIRMATION') {
      return 'warn';
    }
    return 'ok';
  })();

  return (
    <div>
      {/* Controls & Automation Settings */}
      <article className="bento-card" style={{ marginBottom: '20px' }}>
        <div className="section-header-row">
          <div className="section-title-group">
            <span className="step-pill">LIVE CONFIG</span>
            <h2 className="section-heading">Autonomous Camera Monitor Controls</h2>
          </div>

          <div className="header-actions">
            {!isRunning ? (
              <button
                type="button"
                className="btn-pill primary"
                disabled={busyAction || (sourceType === 'rtsp' && !rtspUrl.trim())}
                onClick={handleStart}
              >
                <Play size={15} />
                <span>Start Live Monitoring</span>
              </button>
            ) : (
              <button
                type="button"
                className="btn-pill danger"
                disabled={busyAction}
                onClick={handleStop}
              >
                <Square size={15} />
                <span>Stop Camera</span>
              </button>
            )}
          </div>
        </div>

        <div className="controls-grid">
          <div>
            <label className="field-label" htmlFor="source-type-select">Camera Source</label>
            <select
              id="source-type-select"
              className="input-control"
              value={sourceType}
              onChange={(e) => setSourceType(e.target.value)}
            >
              <option value="webcam">Local Webcam (USB)</option>
              <option value="rtsp">IP / RTSP / HTTP Stream</option>
            </select>
          </div>

          {sourceType === 'webcam' ? (
            <div>
              <label className="field-label" htmlFor="webcam-idx-select">Device Index</label>
              <select
                id="webcam-idx-select"
                className="input-control"
                value={webcamIndex}
                onChange={(e) => setWebcamIndex(e.target.value)}
              >
                <option value="0">Camera 0 (Default)</option>
                <option value="1">Camera 1 (External)</option>
                <option value="2">Camera 2</option>
              </select>
            </div>
          ) : (
            <div>
              <label className="field-label" htmlFor="rtsp-url-input">Stream URL</label>
              <input
                id="rtsp-url-input"
                type="text"
                className="input-control"
                placeholder="rtsp://user:pass@192.168.1.50/stream1"
                value={rtspUrl}
                onChange={(e) => setRtspUrl(e.target.value)}
              />
            </div>
          )}

          <div>
            <label className="field-label" htmlFor="interval-input">
              Check Interval ({Number(intervalSec).toFixed(1)}s)
            </label>
            <input
              id="interval-input"
              type="range"
              min="1.5"
              max="15.0"
              step="0.5"
              className="input-control"
              style={{ padding: '7px 6px' }}
              value={intervalSec}
              onChange={(e) => {
                const val = Number(e.target.value);
                setIntervalSec(val);
                syncRuntimeConfig({ intervalSec: val });
              }}
            />
          </div>

          <div>
            <label className="field-label" htmlFor="confirm-frames-input">
              Confirm Alert Frames ({confirmFrames})
            </label>
            <input
              id="confirm-frames-input"
              type="range"
              min="1"
              max="5"
              step="1"
              className="input-control"
              style={{ padding: '7px 6px' }}
              value={confirmFrames}
              onChange={(e) => {
                const val = Number(e.target.value);
                setConfirmFrames(val);
                syncRuntimeConfig({ confirmFrames: val });
              }}
            />
          </div>
        </div>

        <div className="toggles-row">
          <SwitchToggle
            label="Auto-Capture Baseline"
            checked={autoCaptureBaseline}
            onChange={(val) => {
              setAutoCaptureBaseline(val);
              syncRuntimeConfig({ autoCaptureBaseline: val });
            }}
          />
          <SwitchToggle
            label="Auto-Save Alert Reports"
            checked={autoSaveAlerts}
            onChange={(val) => {
              setAutoSaveAlerts(val);
              syncRuntimeConfig({ autoSaveAlerts: val });
            }}
          />
          <SwitchToggle
            label="Load Saved Baseline on Start"
            checked={autoLoadSavedBaseline}
            onChange={setAutoLoadSavedBaseline}
          />
        </div>

        <div className="header-actions">
          <button
            type="button"
            className="btn-pill"
            disabled={busyAction || !isRunning}
            onClick={handleCaptureBaseline}
          >
            <Camera size={15} />
            <span>Capture Baseline Now</span>
          </button>
          <button
            type="button"
            className="btn-pill"
            disabled={busyAction || !liveState?.reference_image}
            onClick={handleSaveBaseline}
          >
            <Save size={15} />
            <span>Save Baseline</span>
          </button>
          <button
            type="button"
            className="btn-pill"
            disabled={busyAction}
            onClick={() => baselineUploadRef.current?.click()}
          >
            <Upload size={15} />
            <span>Upload Baseline Photo</span>
          </button>
          <input
            ref={baselineUploadRef}
            type="file"
            accept=".png,.jpg,.jpeg,image/png,image/jpeg"
            style={{ display: 'none' }}
            onChange={handleUploadBaselineFile}
          />
          <button
            type="button"
            className="btn-pill"
            disabled={busyAction || !liveState?.reference_image}
            onClick={handleClearBaseline}
          >
            <Trash2 size={15} />
            <span>Clear Baseline</span>
          </button>
        </div>
      </article>

      {actionBanner && (
        <div className={`alert-banner ${actionBanner.tone}`}>
          <span>{actionBanner.text}</span>
        </div>
      )}

      {liveState?.baseline_warning && (
        <div className="alert-banner warn">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
            <AlertTriangle size={17} />
            <span>{liveState.baseline_warning}</span>
          </span>
        </div>
      )}

      {liveBannerTone && (
        <div className={`alert-banner ${liveBannerTone}`}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
            {liveBannerTone === 'ok' ? (
              <CheckCircle2 size={17} />
            ) : liveBannerTone === 'warn' ? (
              <AlertTriangle size={17} />
            ) : (
              <XCircle size={17} />
            )}
            <span>
              {liveState?.stream_error || snapshot?.alert_message || snapshot?.error}
            </span>
          </span>
          {snapshot && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem' }}>
              Frame #{snapshot.frame_index} • {snapshot.latency_ms} ms
            </span>
          )}
        </div>
      )}

      {/* Dual Feed Stage */}
      <div className="bento-2col">
        <article className="bento-card">
          <div className="section-header-row">
            <div className="section-title-group">
              <span className="step-pill">LIVE FEED</span>
              <h3 className="section-heading">Live Rack Camera Stream</h3>
            </div>
            <div className="meta-chips" style={{ marginTop: 0 }}>
              <span className="meta-chip">{isRunning ? `${liveState?.fps || 0} FPS` : 'Standby'}</span>
              <span className="meta-chip">Frame #{liveState?.frame_index || 0}</span>
            </div>
          </div>

          <div className="preview-frame">
            {isRunning && !liveState?.stream_error ? (
              <img
                src={`/api/live/stream.mjpeg?epoch=${streamEpoch}`}
                alt="Live server rack feed"
              />
            ) : liveState?.preview_image ? (
              <img src={liveState.preview_image} alt="Last captured rack frame" />
            ) : (
              <div style={{ textAlign: 'center', padding: '24px', color: 'var(--text-muted)' }}>
                <Video size={28} style={{ opacity: 0.6, marginBottom: '8px' }} />
                <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>
                  Click Start Live Monitoring to connect camera
                </div>
              </div>
            )}
          </div>
        </article>

        <article className="bento-card">
          <div className="section-header-row">
            <div className="section-title-group">
              <span className="step-pill">BASELINE</span>
              <h3 className="section-heading">Active Normal Baseline</h3>
            </div>
            <div className="meta-chips" style={{ marginTop: 0 }}>
              <span className="meta-chip">
                {liveState?.baseline_source ? liveState.baseline_source.toUpperCase() : 'NOT SET'}
              </span>
              {liveState?.reference_size && (
                <span className="meta-chip">
                  {liveState.reference_size.width}×{liveState.reference_size.height}
                </span>
              )}
            </div>
          </div>

          <div className="preview-frame">
            {liveState?.reference_image ? (
              <img src={liveState.reference_image} alt="Active normal condition baseline" />
            ) : (
              <div style={{ textAlign: 'center', padding: '24px', color: 'var(--text-muted)' }}>
                <Camera size={28} style={{ opacity: 0.6, marginBottom: '8px' }} />
                <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>
                  {isRunning && autoCaptureBaseline
                    ? 'Warming up & waiting to capture stable baseline...'
                    : 'No reference baseline set yet'}
                </div>
              </div>
            )}
          </div>
        </article>
      </div>

      {/* Live Bento KPI Row */}
      <BentoKpiRow
        anomalyScore={result?.anomaly_score ?? null}
        similarityScore={result?.similarity_score ?? null}
        anomalyAreaPct={result?.anomaly_area_percentage ?? null}
        anomalyCount={result?.anomaly_count ?? null}
        status={
          snapshot?.error
            ? 'ALIGNMENT FAILED'
            : snapshot?.effective_status || (isRunning ? 'WARMING UP' : 'STANDBY')
        }
        statusDescription={
          snapshot?.alert_message ||
          snapshot?.error ||
          'Background inspection runs cleanly without blocking live camera video.'
        }
        latencyMs={snapshot?.latency_ms ?? null}
        alignmentNote={isRunning ? 'Monitoring Active' : 'Camera Idle'}
      />

      {/* Latest Live Visual Outputs */}
      {result && result.success && result.visuals && (
        <article className="bento-card" style={{ marginBottom: '20px' }}>
          <div className="section-header-row">
            <div className="section-title-group">
              <span className="step-pill">LATEST SCAN</span>
              <h3 className="section-heading">Live Inspection Diagnostics</h3>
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
                <span>CSV</span>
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
                <span>JSON</span>
              </button>
            </div>
          </div>

          <div className="bento-2col" style={{ marginBottom: 0 }}>
            {[
              { key: 'highlighted_image', title: 'Live Highlighted Anomalies' },
              { key: 'anomaly_heatmap', title: 'Live Combined Heatmap' },
              { key: 'ssim_heatmap', title: 'SSIM Structural Heatmap' },
              { key: 'anomaly_mask', title: 'Binary Anomaly Mask' },
            ].map((item) =>
              result.visuals[item.key] ? (
                <div
                  key={item.key}
                  style={{
                    background: 'var(--bg-surface-alt)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: '16px',
                    padding: '12px',
                  }}
                >
                  <div style={{ fontSize: '0.8rem', fontWeight: 650, marginBottom: '8px' }}>
                    {item.title}
                  </div>
                  <div className="preview-frame" style={{ marginTop: 0 }}>
                    <img src={result.visuals[item.key]} alt={item.title} />
                  </div>
                </div>
              ) : null
            )}
          </div>
        </article>
      )}

      {/* Auto-Saved Alert History Table */}
      <article className="bento-card">
        <div className="section-header-row">
          <div className="section-title-group">
            <span className="step-pill">AUDIT LOG</span>
            <h3 className="section-heading">
              Auto-Saved Alert History ({savedHistory.length})
            </h3>
          </div>
        </div>

        {savedHistory.length > 0 ? (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Inspection ID</th>
                  <th>Timestamp (UTC)</th>
                  <th>Status</th>
                  <th>Score</th>
                  <th>Saved Evidence</th>
                </tr>
              </thead>
              <tbody>
                {savedHistory.map((item) => (
                  <tr key={item.inspection_id}>
                    <td>{item.inspection_id}</td>
                    <td>{item.timestamp_utc}</td>
                    <td>{item.status}</td>
                    <td>{Number(item.anomaly_score).toFixed(1)}</td>
                    <td style={{ fontSize: '0.73rem' }}>
                      {item.csv_path}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
            No confirmed live anomaly alerts saved yet. Confirmed alerts automatically archive CSV, JSON, and highlighted PNG snapshots to <code>output/live_alerts/</code>.
          </p>
        )}
      </article>
    </div>
  );
}
