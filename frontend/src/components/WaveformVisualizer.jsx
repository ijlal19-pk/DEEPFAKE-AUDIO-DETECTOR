import { useEffect, useRef, useState } from 'react'
import './WaveformVisualizer.css'

function WaveformVisualizer({ audioData }) {
  const canvasRef = useRef(null)
  const containerRef = useRef(null)
  const [dimensions, setDimensions] = useState({ width: 0, height: 100 })

  // Handle resize
  useEffect(() => {
    const handleResize = () => {
      if (containerRef.current) {
        setDimensions({
          width: containerRef.current.offsetWidth,
          height: 100
        })
      }
    }

    handleResize()
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [])

  // Draw waveform
  useEffect(() => {
    if (!audioData || !canvasRef.current || dimensions.width === 0) return

    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    const { width, height } = dimensions

    // Setup canvas for high DPI displays
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = height * dpr
    ctx.scale(dpr, dpr)
    canvas.style.width = `${width}px`
    canvas.style.height = `${height}px`

    // Clear canvas
    ctx.clearRect(0, 0, width, height)

    // Get audio data
    const channelData = audioData.getChannelData(0)

    // We want to draw ~100 bars max to keep it looking clean
    const numBars = Math.min(120, Math.floor(width / 6))
    const barWidth = (width / numBars) * 0.6
    const step = Math.ceil(channelData.length / numBars)

    // Calculate RMS for each chunk to get a nice visual
    const data = []
    let maxRms = 0

    for (let i = 0; i < numBars; i++) {
      let sumSquares = 0
      for (let j = 0; j < step && (i * step + j) < channelData.length; j++) {
        const val = channelData[i * step + j]
        sumSquares += val * val
      }
      const rms = Math.sqrt(sumSquares / step)
      data.push(rms)
      if (rms > maxRms) maxRms = rms
    }

    // Draw bars
    const centerY = height / 2

    // Create gradient
    const gradient = ctx.createLinearGradient(0, 0, width, 0)
    gradient.addColorStop(0, '#00d4ff')
    gradient.addColorStop(1, '#8b5cf6')

    ctx.fillStyle = gradient
    ctx.beginPath()

    for (let i = 0; i < numBars; i++) {
      // Normalize height relative to maxRms, with a min height of 2px
      let normalizedHeight = (data[i] / maxRms) * height * 0.8
      normalizedHeight = Math.max(2, normalizedHeight)

      const x = i * (width / numBars) + (width / numBars - barWidth) / 2
      const y = centerY - normalizedHeight / 2

      // Draw rounded rectangle
      const radius = Math.min(barWidth / 2, 2)
      ctx.moveTo(x + radius, y)
      ctx.lineTo(x + barWidth - radius, y)
      ctx.quadraticCurveTo(x + barWidth, y, x + barWidth, y + radius)
      ctx.lineTo(x + barWidth, y + normalizedHeight - radius)
      ctx.quadraticCurveTo(x + barWidth, y + normalizedHeight, x + barWidth - radius, y + normalizedHeight)
      ctx.lineTo(x + radius, y + normalizedHeight)
      ctx.quadraticCurveTo(x, y + normalizedHeight, x, y + normalizedHeight - radius)
      ctx.lineTo(x, y + radius)
      ctx.quadraticCurveTo(x, y, x + radius, y)
    }

    ctx.fill()

  }, [audioData, dimensions])

  return (
    <div className="waveform-card" ref={containerRef}>
      <div className="waveform-header">
        <h4 className="waveform-title">Audio Signature</h4>
        <div className="waveform-badges">
          <span className="badge-duration">
            {audioData ? (audioData.duration).toFixed(1) : '0.0'}s
          </span>
          <span className="badge-sr">
            {audioData ? (audioData.sampleRate / 1000).toFixed(1) : '0'}kHz
          </span>
        </div>
      </div>

      <div className="canvas-container">
        <canvas ref={canvasRef} className="waveform-canvas" />
        <div className="waveform-scan-line"></div>
      </div>
    </div>
  )
}

export default WaveformVisualizer
