import { useEffect, useState } from 'react'
import './ResultDisplay.css'

function ResultDisplay({ result }) {
  const [animate, setAnimate] = useState(false)

  useEffect(() => {
    // Trigger animation slightly after mount
    const timer = setTimeout(() => setAnimate(true), 100)
    return () => clearTimeout(timer)
  }, [result])

  if (!result) return null

  const isFake = result.is_fake
  const typeClass = isFake ? 'is-fake' : 'is-real'
  const icon = isFake ? (
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
      <line x1="12" y1="9" x2="12" y2="13"></line>
      <line x1="12" y1="17" x2="12.01" y2="17"></line>
    </svg>
  ) : (
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
      <polyline points="22 4 12 14.01 9 11.01"></polyline>
    </svg>
  )

  return (
    <div className={`result-card ${typeClass} ${animate ? 'animate-in' : ''}`}>
      <div className="result-header">
        <div className="result-icon">
          {icon}
        </div>
        <div className="result-title-wrap">
          <h2 className="result-title">Analysis Complete</h2>
          <p className="result-subtitle">Our AI has evaluated the audio signature</p>
        </div>
      </div>

      <div className="verdict-banner">
        <div className="verdict-label">Verdict</div>
        <div className="verdict-value">
          {isFake ? 'AI GENERATED (DEEPFAKE)' : 'REAL HUMAN VOICE'}
        </div>
      </div>

      <div className="confidence-section">
        <div className="confidence-header">
          <span className="confidence-label">Confidence Score</span>
          <span className="confidence-value">{result.confidence.toFixed(1)}%</span>
        </div>

        <div className="progress-bar-bg">
          <div
            className="progress-bar-fill"
            style={{ width: animate ? `${result.confidence}%` : '0%' }}
          >
            <div className="progress-glow"></div>
          </div>
        </div>
      </div>

      <div className="details-grid">
        <div className="detail-item">
          <span className="detail-label">Fake Probability</span>
          <span className="detail-value">{result.fake_probability.toFixed(1)}%</span>
        </div>
        <div className="detail-item">
          <span className="detail-label">Real Probability</span>
          <span className="detail-value">{result.real_probability.toFixed(1)}%</span>
        </div>
        <div className="detail-item">
          <span className="detail-label">Model</span>
          <span className="detail-value">ResNet-1D CNN</span>
        </div>
        <div className="detail-item">
          <span className="detail-label">Audio Length</span>
          <span className="detail-value">{result.audio_duration}s</span>
        </div>
      </div>
    </div>
  )
}

export default ResultDisplay
