import { useState, useRef, useEffect } from 'react'
import './ChatWidget.css'

function ChatWidget() {
  const [isOpen, setIsOpen] = useState(false)
  const [messages, setMessages] = useState([
    { 
      text: "Hi! I'm the PFAI Assistant. Ask me anything about our deepfake voice detection project.", 
      isUser: false, 
      id: null,
      timestamp: new Date()
    }
  ])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [hasNewMessage, setHasNewMessage] = useState(false)
  
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }

  useEffect(() => {
    if (isOpen) {
      scrollToBottom()
      setHasNewMessage(false)
      // Focus input when chat opens
      setTimeout(() => inputRef.current?.focus(), 300)
    }
  }, [messages, isOpen])

  const formatTime = (date) => {
    return new Date(date).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  }

  const handleSend = async (e) => {
    e.preventDefault()
    if (!input.trim()) return

    const userMessage = input.trim()
    setInput('')
    
    // Add user message
    setMessages(prev => [...prev, { 
      text: userMessage, 
      isUser: true, 
      id: null,
      timestamp: new Date()
    }])
    setIsLoading(true)

    try {
      const response = await fetch('http://localhost:8001/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMessage })
      })

      if (!response.ok) throw new Error('Network response was not ok')
      
      const data = await response.json()
      
      setMessages(prev => [
        ...prev, 
        { 
          text: data.response, 
          isUser: false, 
          id: data.id,
          intent: data.intent,
          confidence: data.confidence_score,
          timestamp: new Date()
        }
      ])

      if (!isOpen) setHasNewMessage(true)
    } catch (error) {
      console.error("Chat error:", error)
      setMessages(prev => [
        ...prev, 
        { 
          text: "Sorry, I'm having trouble connecting right now. Please try again.", 
          isUser: false, 
          id: null,
          timestamp: new Date()
        }
      ])
    } finally {
      setIsLoading(false)
    }
  }

  const handleEscalate = async (messageId) => {
    if (!messageId) return
    
    try {
      await fetch('http://localhost:8001/escalate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: messageId })
      })
      alert("Query has been escalated to our human support team.")
    } catch (err) {
      alert("Failed to escalate query.")
    }
  }

  const handleQuickQuestion = (question) => {
    setInput(question)
    // Trigger send with a slight delay for UX
    setTimeout(() => {
      const fakeEvent = { preventDefault: () => {} }
      setInput('')
      setMessages(prev => [...prev, { 
        text: question, 
        isUser: true, 
        id: null,
        timestamp: new Date()
      }])
      setIsLoading(true)

      fetch('http://localhost:8001/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: question })
      })
        .then(res => res.json())
        .then(data => {
          setMessages(prev => [
            ...prev, 
            { 
              text: data.response, 
              isUser: false, 
              id: data.id,
              intent: data.intent,
              confidence: data.confidence_score,
              timestamp: new Date()
            }
          ])
        })
        .catch(() => {
          setMessages(prev => [
            ...prev, 
            { text: "Sorry, connection failed. Please try again.", isUser: false, id: null, timestamp: new Date() }
          ])
        })
        .finally(() => setIsLoading(false))
    }, 100)
  }

  const quickQuestions = [
    "How does the detector work?",
    "What formats are supported?",
    "How accurate is it?",
  ]

  return (
    <div className="chat-widget-container">
      {isOpen ? (
        <div className="chat-popup">
          {/* Header */}
          <div className="chat-header">
            <div className="chat-header-info">
              <div className="chat-avatar">
                <div className="chat-avatar-pulse"></div>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                  <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                  <line x1="12" y1="19" x2="12" y2="22"></line>
                </svg>
              </div>
              <div className="chat-header-text">
                <h4>PFAI Assistant</h4>
                <span className="chat-status">
                  <span className="status-dot"></span>
                  Online
                </span>
              </div>
            </div>
            <button className="chat-close-btn" onClick={() => setIsOpen(false)} aria-label="Close chat">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <line x1="18" y1="6" x2="6" y2="18"></line>
                <line x1="6" y1="6" x2="18" y2="18"></line>
              </svg>
            </button>
          </div>
          
          {/* Messages */}
          <div className="chat-messages">
            {messages.map((msg, idx) => (
              <div key={idx} className={`chat-message-wrapper ${msg.isUser ? 'user' : 'bot'}`}>
                {!msg.isUser && (
                  <div className="bot-avatar-small">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                      <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                      <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                    </svg>
                  </div>
                )}
                <div className="chat-message-content">
                  <div className="chat-message">
                    {msg.text}
                  </div>
                  <div className="chat-message-meta">
                    <span className="message-time">{formatTime(msg.timestamp)}</span>
                    {!msg.isUser && msg.id && (
                      <button 
                        className="escalate-btn" 
                        onClick={() => handleEscalate(msg.id)}
                        title="Escalate to Human Support"
                      >
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <path d="M7 17l9.2-9.2M17 17V7H7"></path>
                        </svg>
                        Escalate
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="chat-message-wrapper bot">
                <div className="bot-avatar-small">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                  </svg>
                </div>
                <div className="chat-message-content">
                  <div className="chat-message typing-message">
                    <div className="typing-indicator">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Quick Questions (only show at beginning) */}
          {messages.length <= 1 && !isLoading && (
            <div className="quick-questions">
              {quickQuestions.map((q, idx) => (
                <button key={idx} className="quick-q-btn" onClick={() => handleQuickQuestion(q)}>
                  {q}
                </button>
              ))}
            </div>
          )}

          {/* Input Area */}
          <form className="chat-input-area" onSubmit={handleSend}>
            <input 
              ref={inputRef}
              type="text" 
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about the project..."
              disabled={isLoading}
              id="chat-input"
            />
            <button type="submit" disabled={isLoading || !input.trim()} id="chat-send-btn" aria-label="Send message">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="22" y1="2" x2="11" y2="13"></line>
                <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
              </svg>
            </button>
          </form>
        </div>
      ) : (
        <button className="chat-fab" onClick={() => setIsOpen(true)} id="chat-fab-btn" aria-label="Open chat">
          {hasNewMessage && <span className="chat-fab-badge"></span>}
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
          </svg>
        </button>
      )}
    </div>
  )
}

export default ChatWidget
