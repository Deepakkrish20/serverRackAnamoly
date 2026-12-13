import React from 'react';
import {
  UploadCloud,
  Video,
  ScanEye,
  Cpu,
  Layers,
  ShieldCheck,
  FileSpreadsheet,
  Sparkles,
} from 'lucide-react';
import TopNavbar from './TopNavbar.jsx';

function RibbedWaveArtwork() {
  return (
    <div className="hero-wave-wrap" aria-hidden="true">
      <svg
        viewBox="0 0 1440 160"
        preserveAspectRatio="none"
        style={{ width: '100%', height: '100%', display: 'block' }}
      >
        <defs>
          <linearGradient id="ribbonGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#357d8c" stopOpacity="0.18" />
            <stop offset="22%" stopColor="#8ed0dc" stopOpacity="0.65" />
            <stop offset="50%" stopColor="#bde8ef" stopOpacity="0.82" />
            <stop offset="78%" stopColor="#77c3d1" stopOpacity="0.62" />
            <stop offset="100%" stopColor="#266370" stopOpacity="0.16" />
          </linearGradient>
        </defs>
        {Array.from({ length: 14 }).map((_, i) => {
          const offset = i * 4.2;
          const yShift = (i - 7) * 2.4;
          return (
            <path
              key={i}
              d={`M -40 ${92 + yShift} C 240 ${20 + offset}, 460 ${150 - offset}, 720 ${82 + yShift} C 980 ${14 + offset}, 1200 ${145 - offset}, 1480 ${78 - yShift}`}
              fill="none"
              stroke="url(#ribbonGrad)"
              strokeWidth={i % 3 === 0 ? '2.2' : '1.25'}
              opacity={0.38 + (14 - Math.abs(i - 7)) * 0.04}
            />
          );
        })}
      </svg>
    </div>
  );
}

export default function HeroShowcase({
  theme,
  onToggleTheme,
  mode,
  onSelectMode,
  apiHealthy,
  onJumpTo,
}) {
  return (
    <section id="top" className="hero-band">
      <TopNavbar
        theme={theme}
        onToggleTheme={onToggleTheme}
        mode={mode}
        onSelectMode={onSelectMode}
        apiHealthy={apiHealthy}
        onJumpTo={onJumpTo}
      />

      <div className="hero-center">
        <div className="hero-eyebrow">
          <Sparkles size={13} />
          <span>Local Computer Vision Rack Inspection Platform</span>
        </div>

        <h1 className="hero-display">
          Detect Visual Rack Anomalies With Precision
        </h1>

        <p className="hero-lead">
          Compare baseline and inspection server rack imagery with ORB homography alignment,
          SSIM structural mapping, autonomous camera monitoring, and structured audit reports.
        </p>

        <div className="hero-cta-row">
          <button
            type="button"
            className="hero-solid-btn"
            onClick={() => {
              onSelectMode('upload');
              onJumpTo('workbench');
            }}
          >
            <UploadCloud size={16} />
            <span>Launch Image Inspection</span>
          </button>

          <button
            type="button"
            className="hero-ghost-btn"
            onClick={() => {
              onSelectMode('live');
              onJumpTo('workbench');
            }}
          >
            <Video size={16} />
            <span>Start Live Camera Monitor</span>
          </button>
        </div>
      </div>

      <RibbedWaveArtwork />

      <div className="container-xl">
        <div className="hero-trust-strip" aria-label="Core Engine Capabilities">
          <span className="trust-item">
            <ScanEye size={15} />
            <span>ORB &amp; RANSAC Registration</span>
          </span>
          <span className="trust-item">
            <Layers size={15} />
            <span>SSIM + Pixel AbsDiff Maps</span>
          </span>
          <span className="trust-item">
            <Cpu size={15} />
            <span>Zero-Lag MJPEG Threading</span>
          </span>
          <span className="trust-item">
            <ShieldCheck size={15} />
            <span>Multi-Frame Alert Confirmation</span>
          </span>
          <span className="trust-item">
            <FileSpreadsheet size={15} />
            <span>CSV &amp; JSON Audit Export</span>
          </span>
        </div>
      </div>
    </section>
  );
}
