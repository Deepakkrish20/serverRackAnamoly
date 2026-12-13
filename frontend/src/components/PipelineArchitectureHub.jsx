import React from 'react';
import {
  ScanLine,
  SunMedium,
  Layers,
  Cpu,
  Binary,
  BoxSelect,
  FileSpreadsheet,
  CheckCircle2,
  Activity,
} from 'lucide-react';

const CAPABILITY_TILES = [
  {
    tone: 'rose',
    icon: Layers,
    metric: '6 Maps',
    desc: 'Diagnostic overlays from SSIM heatmaps to tight bounding boxes.',
  },
  {
    tone: 'mint',
    icon: ShieldCheckFallback,
    metric: 'SSIM 0–1',
    desc: 'Structural similarity scoring tolerant to minor room brightness.',
  },
  {
    tone: 'lavender',
    icon: Cpu,
    metric: 'ORB + RANSAC',
    desc: 'Automatic homography alignment with unaligned fallback safety.',
  },
  {
    tone: 'aqua',
    icon: Activity,
    metric: '1.5s–15s',
    desc: 'Configurable live interval inspection without camera stream lag.',
  },
  {
    tone: 'sand',
    icon: FileSpreadsheet,
    metric: '100% Local',
    desc: 'Zero cloud APIs. Runs completely offline on Windows & Linux.',
  },
];

function ShieldCheckFallback(props) {
  return <CheckCircle2 {...props} />;
}

export function MetricShowcaseStrip() {
  return (
    <section id="capabilities" className="editorial-section compact">
      <div className="container-xl">
        <div className="editorial-header">
          <h2 className="serif-heading">
            Engineered for Infrastructure Visual Integrity
          </h2>
          <p className="section-sublead">
            Every anomaly metric, alignment inlier count, and visual heatmap comes directly from verified OpenCV &amp; scikit-image inspection algorithms.
          </p>
        </div>

        <div className="metric-strip-grid">
          {CAPABILITY_TILES.map((item) => {
            const Icon = item.icon;
            return (
              <article key={item.metric} className={`metric-tile ${item.tone}`}>
                <div className="metric-tile-icon">
                  <Icon size={16} strokeWidth={2.1} />
                </div>
                <div className="metric-tile-num">{item.metric}</div>
                <p className="metric-tile-desc">{item.desc}</p>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}

export function PipelineArchitectureHub({ latestResult }) {
  const score = typeof latestResult?.anomaly_score === 'number' ? latestResult.anomaly_score : 12.4;
  const sim = typeof latestResult?.similarity_score === 'number' ? latestResult.similarity_score : 0.964;

  return (
    <section id="architecture" className="editorial-section">
      <div className="container-xl" style={{ display: 'flex', flexDirection: 'column', gap: '34px' }}>
        <div className="editorial-header" style={{ marginBottom: 0 }}>
          <h2 className="serif-heading">
            6-Stage Visual Inspection Pipeline
          </h2>
          <p className="section-sublead">
            Unified reference preprocessing, homography registration, structural difference fusion, and explainable reporting.
          </p>
        </div>

        <div className="arch-hub-card">
          <div className="arch-grid">
            <div className="arch-col">
              <div className="arch-node">
                <span className="arch-node-badge">
                  <ScanLine size={18} />
                </span>
                <div>
                  <div className="arch-node-title">01 · ORB &amp; RANSAC Alignment</div>
                  <div className="arch-node-sub">Keypoint matching &amp; perspective correction</div>
                </div>
              </div>
              <div className="arch-node">
                <span className="arch-node-badge">
                  <SunMedium size={18} />
                </span>
                <div>
                  <div className="arch-node-title">02 · CLAHE Normalization</div>
                  <div className="arch-node-sub">Balanced exposure &amp; Gaussian noise filtering</div>
                </div>
              </div>
              <div className="arch-node">
                <span className="arch-node-badge">
                  <Layers size={18} />
                </span>
                <div>
                  <div className="arch-node-title">03 · SSIM Difference Map</div>
                  <div className="arch-node-sub">Per-pixel structural similarity scoring</div>
                </div>
              </div>
            </div>

            <div style={{ display: 'grid', placeItems: 'center' }}>
              <div className="arch-center-hub">
                <Cpu size={28} strokeWidth={2} />
                <span className="arch-center-label">Vision Core</span>
              </div>
            </div>

            <div className="arch-col">
              <div className="arch-node">
                <span className="arch-node-badge">
                  <Binary size={18} />
                </span>
                <div>
                  <div className="arch-node-title">04 · Pixel AbsDiff &amp; Mask</div>
                  <div className="arch-node-sub">Weighted fusion + morphological cleanup</div>
                </div>
              </div>
              <div className="arch-node">
                <span className="arch-node-badge">
                  <BoxSelect size={18} />
                </span>
                <div>
                  <div className="arch-node-title">05 · Contour Localization</div>
                  <div className="arch-node-sub">Bounding boxes &amp; percentage area sizing</div>
                </div>
              </div>
              <div className="arch-node">
                <span className="arch-node-badge">
                  <FileSpreadsheet size={18} />
                </span>
                <div>
                  <div className="arch-node-title">06 · CSV &amp; JSON Export</div>
                  <div className="arch-node-sub">Timestamped audit trail &amp; alert snapshots</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="split-showcase">
          <div className="split-teal-frame">
            <div className="split-mini-chart-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                <span style={{ fontWeight: 700, fontSize: '0.88rem' }}>Anomaly Classification Thresholds</span>
                <span className="meta-chip" style={{ marginTop: 0 }}>0 – 100 Scale</span>
              </div>
              <svg viewBox="0 0 360 110" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="Classification threshold bands">
                <rect x="8" y="18" width="108" height="22" rx="11" fill="#10b981" fillOpacity="0.22" />
                <text x="20" y="33" fontSize="11" fontWeight="700" fill="currentColor">NORMAL (&lt; 20)</text>

                <rect x="122" y="18" width="112" height="22" rx="11" fill="#f59e0b" fillOpacity="0.25" />
                <text x="132" y="33" fontSize="11" fontWeight="700" fill="currentColor">REVIEW (20–55)</text>

                <rect x="240" y="18" width="112" height="22" rx="11" fill="#ef4444" fillOpacity="0.24" />
                <text x="252" y="33" fontSize="11" fontWeight="700" fill="currentColor">HIGH (&gt;= 55)</text>

                <polyline
                  fill="none"
                  stroke="#0e7490"
                  strokeWidth="2.5"
                  points="14,88 68,82 124,78 182,66 238,70 296,58 346,56"
                />
                <circle cx="14" cy="88" r="4" fill="#0e7490" />
                <circle cx="124" cy="78" r="4" fill="#0e7490" />
                <circle cx="238" cy="70" r="4" fill="#0e7490" />
                <circle cx="346" cy="56" r="4" fill="#10b981" />
              </svg>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: '8px' }}>
                <span>Current / Sample Index: <strong>{score.toFixed(1)}</strong></span>
                <span>SSIM Match: <strong>{sim.toFixed(3)}</strong></span>
              </div>
            </div>
          </div>

          <div>
            <h3 className="serif-heading" style={{ fontSize: '1.85rem' }}>
              Monitor Your Rack Health Without False Alarms
            </h3>
            <p className="section-sublead" style={{ marginTop: '12px' }}>
              Multi-frame confirmation ensures transient lighting flickers or brief technician movement do not trigger false alerts in live mode.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginTop: '18px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '0.88rem', color: 'var(--text-primary)' }}>
                <CheckCircle2 size={17} color="#10b981" />
                <span>Automatic alignment validation guards against extreme camera drift.</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '0.88rem', color: 'var(--text-primary)' }}>
                <CheckCircle2 size={17} color="#10b981" />
                <span>Confirmed live alerts auto-archive CSV, JSON, and annotated PNG snapshots.</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
