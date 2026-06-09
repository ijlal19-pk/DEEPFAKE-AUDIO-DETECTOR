import { useState, useRef } from 'react'
import './AudioUploader.css'

function AudioUploader({ onFileUpload, audioFile, onReset }) {
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef(null)

  const handleDragEnter = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(true)
  }

  const handleDragLeave = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    e.stopPropagation()
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0]
      validateAndProcessFile(file)
    }
  }

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0]
      validateAndProcessFile(file)
    }
  }

  const validateAndProcessFile = (file) => {
    const validTypes = ['audio/wav', 'audio/x-wav', 'audio/mp3', 'audio/mpeg', 'audio/flac', 'audio/ogg', 'audio/aac', 'audio/x-m4a']

    // Some browsers don't identify flac correctly, so we check extension too
    const isValidExtension = file.name.match(/\.(wav|mp3|flac|ogg|m4a|aac)$/i)

    if (validTypes.includes(file.type) || isValidExtension) {
      onFileUpload(file)
    } else {
      alert('Please upload a valid audio file (WAV, MP3, FLAC, OGG, M4A, AAC)')
    }
  }

  const formatFileSize = (bytes) => {
    if (bytes === 0) return '0 Bytes'
    const k = 1024
    const sizes = ['Bytes', 'KB', 'MB', 'GB']
    const i = Math.floor(Math.log(bytes) / Math.log(k))
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
  }

  if (audioFile) {
    return (
      <div className="file-selected-card">
        <div className="file-info">
          <div className="file-icon">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M9 18V5l12-2v13"></path>
              <circle cx="6" cy="18" r="3"></circle>
              <circle cx="18" cy="16" r="3"></circle>
            </svg>
          </div>
          <div className="file-details">
            <h3 className="file-name">{audioFile.name}</h3>
            <p className="file-size">{formatFileSize(audioFile.size)}</p>
          </div>
        </div>
        <button className="reset-btn" onClick={onReset} title="Remove file">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="18" y1="6" x2="6" y2="18"></line>
            <line x1="6" y1="6" x2="18" y2="18"></line>
          </svg>
        </button>
      </div>
    )
  }

  return (
    <div
      className={`upload-zone ${isDragging ? 'dragging' : ''}`}
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
      onClick={() => fileInputRef.current.click()}
    >
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileInput}
        accept=".wav,.mp3,.flac,.ogg,.m4a,.aac,audio/*"
        style={{ display: 'none' }}
      />

      <div className="upload-content">
        <div className="upload-icon-wrapper">
          <div className="upload-icon-bg"></div>
          <svg className="upload-icon" width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="17 8 12 3 7 8"></polyline>
            <line x1="12" y1="3" x2="12" y2="15"></line>
          </svg>
        </div>

        <h2 className="upload-title">Upload Audio File</h2>
        <p className="upload-desc">Drag & drop your audio file here or click to browse</p>

        <div className="supported-formats">
          <span>WAV</span>
          <span>MP3</span>
          <span>FLAC</span>
          <span>OGG</span>
        </div>
      </div>
    </div>
  )
}

export default AudioUploader
