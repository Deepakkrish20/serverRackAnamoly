import React from 'react';
import { Activity, Layers } from 'lucide-react';

function renderSegmentedBar(ratio, filledClass) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(ratio) ? ratio : 0));
  const filledCount = Math.round(clamped * 8);
  return (
    <div className="seg-bar" aria-hidden="true">
      {Array.from({ length: 8 }).map((_, idx) => (
        <div
          key={idx}
          className={`seg-block ${idx < filledCount ? filledClass : 'empty'}`}
        />
      ))}
    </div>
  );
}

function GeometricEmblem() {
  return (
    <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="10" height="10" rx="3" fill="#7CD4E3" />
      <rect x="14" y="2" width="10" height="10" rx="5" fill="#34D399" />
      <rect x="2" y="14" width="10" height="10" rx="5" fill="#9EACF9" />
      <rect x="14" y="14" width="10" height="10" rx="3" fill="#FBBF24" />
    </svg>
  );
}

export default function BentoKpiRow({
  anomalyScore = null,
  similarityScore = null,
  anomalyAreaPct = null,
  anomalyCount = null,
  status = 'AWAITING SCAN',
  statusDescription = 'Upload rack images or start live monitoring to run inspection.',
  latencyMs = null,
  alignmentNote = null,
}) {
  const hasScores = typeof anomalyScore === 'number' && typeof similarityScore === 'number';
  const scoreVal = hasScores ? anomalyScore : 0;
  const ssimVal = hasScores ? Math.max(0, Math.min(1, similarityScore)) : 0;
  const areaVal = typeof anomalyAreaPct === 'number' ? anomalyAreaPct : 0;
  const countVal = typeof anomalyCount === 'number' ? anomalyCount : 0;

  const spotlightBottom = hasScores
    ? `${countVal} Region${countVal === 1 ? '' : 's'} • ${areaVal.toFixed(2)}% Area${
        typeof latencyMs === 'number' ? ` • ${latencyMs} ms` : ''
      }`
    : alignmentNote || 'Ready for Analysis';

  return (
    <section className="bento-kpi-grid" aria-label="Inspection KPI Summary">
      <article className="bento-card lavender kpi-card">
        <div className="kpi-top">
          <div className="kpi-label">
            <span className="kpi-icon-circle">
              <Activity size={16} strokeWidth={2.2} />
            </span>
            <span>Anomaly Index</span>
          </div>
          <span className="kpi-dark-pill">
            {hasScores ? `${scoreVal.toFixed(1)}% Risk` : 'Idle'}
          </span>
        </div>

        <div className="kpi-value-row">
          <span className="kpi-value">{hasScores ? scoreVal.toFixed(1) : '--'}</span>
          <span className="kpi-denom">/ 100.0</span>
        </div>

        {renderSegmentedBar(hasScores ? scoreVal / 100 : 0, 'lav')}
      </article>

      <article className="bento-card ice kpi-card">
        <div className="kpi-top">
          <div className="kpi-label">
            <span className="kpi-icon-circle">
              <Layers size={16} strokeWidth={2.2} />
            </span>
            <span>Structural SSIM</span>
          </div>
          <span className="kpi-dark-pill">
            {hasScores ? `${(ssimVal * 100).toFixed(1)}% Match` : 'Idle'}
          </span>
        </div>

        <div className="kpi-value-row">
          <span className="kpi-value">{hasScores ? ssimVal.toFixed(3) : '--'}</span>
          <span className="kpi-denom">/ 1.000</span>
        </div>

        {renderSegmentedBar(hasScores ? ssimVal : 0, 'ice')}
      </article>

      <article className="bento-card teal-spotlight kpi-card">
        <div className="kpi-top">
          <div>
            <h3 className="spotlight-title">{status}</h3>
            <p className="spotlight-sub">{statusDescription}</p>
          </div>
          <GeometricEmblem />
        </div>

        <div className="spotlight-pill">{spotlightBottom}</div>
      </article>
    </section>
  );
}
