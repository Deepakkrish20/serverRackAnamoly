import React from 'react';
import { Sun, Moon, ShieldCheck, Video, UploadCloud } from 'lucide-react';

export default function TopNavbar({
  theme,
  onToggleTheme,
  mode,
  onSelectMode,
  apiHealthy,
  onJumpTo,
}) {
  return (
    <header className="top-nav">
      <div className="container-xl top-nav-inner">
        <a
          className="brand-mark"
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            window.scrollTo({ top: 0, behavior: 'smooth' });
          }}
        >
          <span className="brand-icon-box">
            <ShieldCheck size={19} strokeWidth={2.3} />
          </span>
          <span>
            <span className="brand-name">ServerRack Vision</span>
            <span className="brand-tag">Data Centre CV Intelligence</span>
          </span>
        </a>

        <nav className="nav-links" aria-label="Primary Navigation">
          <button
            type="button"
            className="nav-link-btn"
            onClick={() => onJumpTo('capabilities')}
          >
            Capabilities
          </button>
          <button
            type="button"
            className={`nav-link-btn ${mode === 'upload' ? 'active' : ''}`}
            onClick={() => {
              onSelectMode('upload');
              onJumpTo('workbench');
            }}
          >
            Image Inspection
          </button>
          <button
            type="button"
            className={`nav-link-btn ${mode === 'live' ? 'active' : ''}`}
            onClick={() => {
              onSelectMode('live');
              onJumpTo('workbench');
            }}
          >
            Live Monitor
          </button>
          <button
            type="button"
            className="nav-link-btn"
            onClick={() => onJumpTo('architecture')}
          >
            CV Pipeline
          </button>
        </nav>

        <div className="nav-actions">
          <span className="nav-health-pill" title="Backend Computer Vision API Status">
            <span className={`status-dot ${apiHealthy ? 'ok' : 'err'}`} />
            <span>{apiHealthy ? 'Engine Online' : 'Connecting'}</span>
          </span>

          <button
            type="button"
            id="theme-toggle-btn"
            className="hero-ghost-btn"
            aria-label={`Switch to ${theme === 'light' ? 'Dark' : 'Light'} theme`}
            onClick={onToggleTheme}
          >
            {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
            <span>{theme === 'light' ? 'Dark' : 'Light'}</span>
          </button>

          <button
            type="button"
            className="hero-ghost-btn"
            onClick={() => {
              onSelectMode(mode === 'upload' ? 'live' : 'upload');
              onJumpTo('workbench');
            }}
          >
            {mode === 'upload' ? <Video size={15} /> : <UploadCloud size={15} />}
            <span>{mode === 'upload' ? 'Open Live Camera' : 'Open Image Lab'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
