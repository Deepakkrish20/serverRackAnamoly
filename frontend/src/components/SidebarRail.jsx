import React from 'react';
import {
  UploadCloud,
  Video,
  CheckCircle2,
  CircleDot,
  Circle,
  ShieldCheck,
} from 'lucide-react';

export default function SidebarRail({
  mode,
  onModeChange,
  pipelineSteps = [],
  apiHealthy = false,
  sessionSummary = [],
}) {
  return (
    <aside className="obsidian-rail" aria-label="Workspace Navigation and Pipeline Status">
      <div>
        <div className="rail-brand">
          <div className="rail-logo">
            <ShieldCheck size={20} strokeWidth={2.4} />
          </div>
          <div>
            <div className="rail-brand-title">ServerRack Vision</div>
            <div className="rail-brand-sub">AI Anomaly Console</div>
          </div>
        </div>

        <div className="rail-section-label">Inspection Modes</div>
        <nav aria-label="Inspection modes">
          <button
            type="button"
            className={`rail-nav-btn ${mode === 'upload' ? 'active' : ''}`}
            onClick={() => onModeChange('upload')}
          >
            <span className="rail-nav-left">
              <UploadCloud size={16} />
              <span>Image Upload</span>
            </span>
          </button>
          <button
            type="button"
            className={`rail-nav-btn ${mode === 'live' ? 'active' : ''}`}
            onClick={() => onModeChange('live')}
          >
            <span className="rail-nav-left">
              <Video size={16} />
              <span>Live Camera</span>
            </span>
          </button>
        </nav>

        <div className="rail-section-label">Pipeline Stages</div>
        <div>
          {pipelineSteps.map((step) => {
            const stateClass =
              step.state === 'done'
                ? 'done'
                : step.state === 'active'
                  ? 'active'
                  : '';
            return (
              <div key={step.id} className={`rail-step-item ${stateClass}`}>
                <span className="rail-nav-left" style={{ gap: '8px' }}>
                  {step.state === 'done' ? (
                    <CheckCircle2 size={14} color="#34d399" />
                  ) : step.state === 'active' ? (
                    <CircleDot size={14} color="#a5b4fc" />
                  ) : (
                    <Circle size={14} color="rgba(243,244,246,0.38)" />
                  )}
                  <span>{step.label}</span>
                </span>
                <span style={{ opacity: 0.78, fontSize: '0.7rem', fontFamily: 'var(--font-mono)' }}>
                  {step.badge}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rail-footer">
        {sessionSummary.length > 0 && (
          <div className="rail-health" style={{ flexDirection: 'column', alignItems: 'stretch', gap: '5px' }}>
            {sessionSummary.map((item) => (
              <div
                key={item.label}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.72rem',
                }}
              >
                <span style={{ opacity: 0.72 }}>{item.label}</span>
                <span style={{ color: '#f3f4f6', fontWeight: 600 }}>{item.value}</span>
              </div>
            ))}
          </div>
        )}

        <div className="rail-health">
          <span>Vision API Engine</span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', color: '#f3f4f6', fontWeight: 600 }}>
            <span className={`status-dot ${apiHealthy ? 'ok' : 'err'}`} />
            {apiHealthy ? 'Online' : 'Offline'}
          </span>
        </div>
      </div>
    </aside>
  );
}
