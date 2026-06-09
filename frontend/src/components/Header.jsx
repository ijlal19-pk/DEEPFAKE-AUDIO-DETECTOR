import './Header.css'

function Header() {
  return (
    <header className="header" id="app-header">
      <div className="header-inner">
        <div className="header-brand">
          <div className="header-icon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="url(#headerGrad)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <defs>
                <linearGradient id="headerGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#00d4ff" />
                  <stop offset="100%" stopColor="#8b5cf6" />
                </linearGradient>
              </defs>
              <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
              <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
              <line x1="12" y1="19" x2="12" y2="22"></line>
            </svg>
          </div>
          <div>
            <h1 className="header-title">Deepfake Voice Detector</h1>
            <p className="header-subtitle">AI-Powered Audio Authenticity Analysis</p>
          </div>
        </div>
        <div className="header-badge">
          <span className="badge-dot"></span>
          <span className="badge-text">AI Model Active</span>
        </div>
      </div>
    </header>
  )
}

export default Header
