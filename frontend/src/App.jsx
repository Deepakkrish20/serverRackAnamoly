import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { UploadCloud, Video, ShieldAlert, ShieldCheck, ArrowUp } from 'lucide-react';
import HeroShowcase from './components/HeroShowcase.jsx';
import { MetricShowcaseStrip, PipelineArchitectureHub } from './components/PipelineArchitectureHub.jsx';
import UploadWorkspace from './components/UploadWorkspace.jsx';
import LiveCameraWorkspace from './components/LiveCameraWorkspace.jsx';
import { fetchApiHealth } from './api.js';

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('sr_theme') || 'light';
    } catch {
      return 'light';
    }
  });
  const [mode, setMode] = useState('upload');
  const [apiHealthy, setApiHealthy] = useState(false);

  // Upload state
  const [referenceFile, setReferenceFile] = useState(null);
  const [inspectionFile, setInspectionFile] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);

  // Live camera state
  const [liveState, setLiveState] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('sr_theme', theme);
    } catch {
      // Ignore storage failures
    }
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    const ping = async () => {
      try {
        const health = await fetchApiHealth();
        if (!cancelled) {
          setApiHealthy(health?.status === 'ok');
        }
      } catch {
        if (!cancelled) {
          setApiHealthy(false);
        }
      }
    };
    ping();
    const timer = setInterval(ping, 6000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const handleLiveStateChange = useCallback((next) => {
    setLiveState(next);
  }, []);

  const handleJumpTo = useCallback((sectionId) => {
    const target = document.getElementById(sectionId);
    if (target) {
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, []);

  const headerStatus = useMemo(() => {
    if (mode === 'upload') {
      if (!uploadResult) {
        return { tone: '', text: referenceFile && inspectionFile ? 'Ready to Inspect' : 'Awaiting Rack Images' };
      }
      if (!uploadResult.success || uploadResult.status === 'HIGH ANOMALY') {
        return { tone: 'err', text: uploadResult.status || 'Error' };
      }
      if (uploadResult.status === 'REVIEW REQUIRED') {
        return { tone: 'warn', text: 'Review Required' };
      }
      return { tone: 'ok', text: 'Rack Normal' };
    }

    if (liveState?.stream_error) return { tone: 'err', text: 'Camera Error' };
    if (liveState?.snapshot?.confirmed_alert) return { tone: 'err', text: liveState.snapshot.effective_status };
    if (liveState?.is_running) return { tone: 'ok', text: liveState.is_warming_up ? 'Warming Up' : 'Live Monitoring' };
    return { tone: '', text: 'Live Standby' };
  }, [mode, uploadResult, referenceFile, inspectionFile, liveState]);

  const latestActiveResult = mode === 'upload' ? uploadResult : liveState?.snapshot?.result || null;

  return (
    <div className="app-root">
      <HeroShowcase
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
        mode={mode}
        onSelectMode={setMode}
        apiHealthy={apiHealthy}
        onJumpTo={handleJumpTo}
      />

      <main>
        <MetricShowcaseStrip />

        {/* Interactive Inspection Studio Workbench */}
        <section id="workbench" className="editorial-section compact">
          <div className="container-xl">
            <div className="editorial-header" style={{ marginBottom: '26px' }}>
              <h2 className="serif-heading">
                Interactive Rack Inspection Console
              </h2>
              <p className="section-sublead">
                Run manual dual-image baseline comparisons or switch to continuous autonomous camera monitoring.
              </p>
            </div>

            <div className="workbench-card">
              <div className="workbench-topbar">
                <div className="mode-switch-group" role="tablist" aria-label="Workspace mode">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === 'upload'}
                    className={`mode-pill ${mode === 'upload' ? 'active' : ''}`}
                    onClick={() => setMode('upload')}
                  >
                    <UploadCloud size={15} />
                    <span>Image Upload Inspection</span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === 'live'}
                    className={`mode-pill ${mode === 'live' ? 'active' : ''}`}
                    onClick={() => setMode('live')}
                  >
                    <Video size={15} />
                    <span>Live Camera Monitoring</span>
                  </button>
                </div>

                <div className="header-actions">
                  <span className={`status-badge ${headerStatus.tone}`}>
                    {headerStatus.tone === 'err' ? (
                      <ShieldAlert size={14} />
                    ) : (
                      <ShieldCheck size={14} />
                    )}
                    <span>{headerStatus.text}</span>
                  </span>
                </div>
              </div>

              {mode === 'upload' ? (
                <UploadWorkspace
                  referenceFile={referenceFile}
                  inspectionFile={inspectionFile}
                  onSetReferenceFile={setReferenceFile}
                  onSetInspectionFile={setInspectionFile}
                  result={uploadResult}
                  onSetResult={setUploadResult}
                />
              ) : (
                <LiveCameraWorkspace
                  liveState={liveState}
                  onLiveStateChange={handleLiveStateChange}
                />
              )}
            </div>
          </div>
        </section>

        <PipelineArchitectureHub latestResult={latestActiveResult} />
      </main>

      <footer className="footer-cta-band">
        <div className="container-xl">
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '24px' }}>
            <div style={{ maxWidth: '580px' }}>
              <h2 className="serif-heading" style={{ color: '#ffffff', fontSize: 'clamp(1.7rem, 3vw, 2.4rem)' }}>
                Ready to Safeguard Your Server Rack Infrastructure?
              </h2>
              <p style={{ margin: '10px 0 0 0', fontSize: '0.92rem', color: 'var(--teal-muted-on-dark)', lineHeight: 1.55 }}>
                Switch seamlessly between high-resolution offline image audits and live automated webcam or RTSP monitoring — powered locally by Python, OpenCV, and scikit-image.
              </p>
            </div>

            <div className="header-actions">
              <button
                type="button"
                className="hero-solid-btn"
                onClick={() => {
                  setMode('upload');
                  handleJumpTo('workbench');
                }}
              >
                <UploadCloud size={15} />
                <span>Inspect Images</span>
              </button>
              <button
                type="button"
                className="hero-ghost-btn"
                onClick={() => {
                  setMode('live');
                  handleJumpTo('workbench');
                }}
              >
                <Video size={15} />
                <span>Live Monitor</span>
              </button>
              <button
                type="button"
                className="hero-ghost-btn"
                onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
                aria-label="Scroll back to top"
              >
                <ArrowUp size={15} />
              </button>
            </div>
          </div>

          <div className="footer-bottom-row">
            <span>ServerRack Vision AI — Local Computer Vision Anomaly Platform</span>
            <span>API Bridge: {apiHealthy ? 'Connected (127.0.0.1:8000)' : 'Offline'}</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
