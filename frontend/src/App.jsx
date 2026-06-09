import { useState } from 'react'
import './App.css'
import Header from './components/Header'
import AudioUploader from './components/AudioUploader'
import WaveformVisualizer from './components/WaveformVisualizer'
import ResultDisplay from './components/ResultDisplay'
import ChatWidget from './components/chatbot/ChatWidget'

function App() {
  const [audioFile, setAudioFile] = useState(null)
  const [audioData, setAudioData] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleFileUpload = async (file) => {
    setAudioFile(file)
    setResult(null)
    setError(null)

    // Read audio data for waveform visualization
    const arrayBuffer = await file.arrayBuffer()
    const audioContext = new (window.AudioContext || window.webkitAudioContext)()
    try {
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer)
      setAudioData(audioBuffer)
    } catch (e) {
      console.log('Could not decode audio for visualization')
    }
  }

  const handleAnalyze = async () => {
    if (!audioFile) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', audioFile)

    try {
      const response = await fetch('http://localhost:8000/api/predict', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errData = await response.json()
        throw new Error(errData.detail || 'Prediction failed')
      }

      const data = await response.json()
      setResult(data.prediction)
    } catch (err) {
      setError(err.message || 'Failed to analyze audio. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => {
    setAudioFile(null)
    setAudioData(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="app">
      <Header />

      <main className="main-content">
        <div className="container">
          {/* Upload Section */}
          <section className="upload-section animate-fadeIn">
            <AudioUploader
              onFileUpload={handleFileUpload}
              audioFile={audioFile}
              onReset={handleReset}
            />
          </section>

          {/* Waveform Section */}
          {audioData && (
            <section className="waveform-section animate-slideUp" style={{ animationDelay: '0.1s' }}>
              <WaveformVisualizer audioData={audioData} />
            </section>
          )}

          {/* Analyze Button */}
          {audioFile && !result && (
            <section className="analyze-section animate-slideUp" style={{ animationDelay: '0.2s' }}>
              <button
                className={`analyze-btn ${loading ? 'loading' : ''}`}
                onClick={handleAnalyze}
                disabled={loading}
                id="analyze-button"
              >
                {loading ? (
                  <>
                    <span className="spinner"></span>
                    Analyzing...
                  </>
                ) : (
                  <>
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M9 19V6l12-3v13"></path>
                      <circle cx="6" cy="18" r="3"></circle>
                      <circle cx="18" cy="16" r="3"></circle>
                    </svg>
                    Analyze Voice
                  </>
                )}
              </button>
            </section>
          )}

          {/* Error Display */}
          {error && (
            <section className="error-section animate-fadeIn">
              <div className="error-card">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="15" y1="9" x2="9" y2="15"></line>
                  <line x1="9" y1="9" x2="15" y2="15"></line>
                </svg>
                <span>{error}</span>
              </div>
            </section>
          )}

          {/* Result Section */}
          {result && (
            <section className="result-section animate-slideUp" style={{ animationDelay: '0.1s' }}>
              <ResultDisplay result={result} />
            </section>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <p>Deepfake Voice Detector &bull; Powered by AI &bull; PFAI Project 2025</p>
      </footer>
      
      {/* Global AI Chatbot Widget */}
      <ChatWidget />
    </div>
  )
}

export default App
