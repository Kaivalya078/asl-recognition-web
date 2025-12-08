import React, { useRef, useEffect, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import axios from 'axios';
import './App.css';

function App() {
  const webcamRef = useRef(null);
  const [isRunning, setIsRunning] = useState(false);
  const [prediction, setPrediction] = useState('...');
  const [confidence, setConfidence] = useState(0);
  const [sentence, setSentence] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [fps, setFps] = useState(0);
  const [lastAddedLetter, setLastAddedLetter] = useState('');
  const [autoAddCount, setAutoAddCount] = useState(0);
  const [showAutoAddFeedback, setShowAutoAddFeedback] = useState(false);

  const captureFrame = useCallback(async () => {
    if (!webcamRef.current || isProcessing) return;

    const imageSrc = webcamRef.current.getScreenshot();
    if (!imageSrc) return;

    setIsProcessing(true);

    try {
      const blob = await fetch(imageSrc).then(r => r.blob());
      const formData = new FormData();
      formData.append('file', blob, 'frame.jpg');

      const response = await axios.post('http://localhost:8000/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 5000,
      });

      const data = response.data;
      
      console.log('📊', data.prediction, (data.confidence * 100).toFixed(1) + '%');
      
      if (data.prediction && data.confidence > 0.3) {
        setPrediction(data.prediction);
        setConfidence(data.confidence);
        
        // Auto-add logic - exclude "nothing", "del", and duplicates (case-insensitive)
        const predLower = data.prediction.toLowerCase();
        
        if (data.confidence >= 0.90 && 
            data.prediction !== lastAddedLetter && 
            predLower !== 'nothing' && 
            predLower !== 'del' &&
            data.prediction !== '...') {
          
          // Handle special commands
          if (predLower === 'space') {
            setSentence(prev => prev + ' ');
          } else {
            setSentence(prev => prev + data.prediction);
          }
          
          setLastAddedLetter(data.prediction);
          setAutoAddCount(prev => prev + 1);
          
          setShowAutoAddFeedback(true);
          setTimeout(() => setShowAutoAddFeedback(false), 800);
          
          console.log(`🎯 AUTO-ADDED: ${data.prediction}`);
        }
        
        // Handle delete sign (case-insensitive)
        if (predLower === 'del' && data.confidence >= 0.90 && lastAddedLetter !== data.prediction) {
          setSentence(prev => prev.slice(0, -1));
          setLastAddedLetter(data.prediction);
          console.log('🗑️ AUTO-DELETED last character');
        }
      }
      
    } catch (error) {
      if (error.code !== 'ECONNABORTED') {
        console.error('❌ Error:', error.message);
      }
    } finally {
      setIsProcessing(false);
    }
  }, [isProcessing, lastAddedLetter]);

  useEffect(() => {
    let interval;
    let frameCount = 0;
    let lastTime = Date.now();
    
    if (isRunning) {
      interval = setInterval(() => {
        captureFrame();
        frameCount++;
        
        const now = Date.now();
        if (now - lastTime >= 1000) {
          setFps(frameCount);
          frameCount = 0;
          lastTime = now;
        }
      }, 1000); // Capture every 1 second
    }

    return () => {
      if (interval) clearInterval(interval);
    };
  }, [isRunning, captureFrame]);

  const handleStart = () => {
    setIsRunning(true);
    setPrediction('...');
    setConfidence(0);
    setFps(0);
    setLastAddedLetter('');
    setAutoAddCount(0);
  };

  const handleStop = () => {
    setIsRunning(false);
    setPrediction('...');
    setConfidence(0);
    setIsProcessing(false);
    setFps(0);
    setLastAddedLetter('');
  };

  const manualAddToSentence = () => {
    const predLower = prediction.toLowerCase();
    
    if (prediction && prediction !== '...' && predLower !== 'nothing' && confidence > 0.5) {
      if (predLower === 'space') {
        setSentence(prev => prev + ' ');
      } else if (predLower === 'del') {
        setSentence(prev => prev.slice(0, -1));
      } else {
        setSentence(prev => prev + prediction);
      }
      setLastAddedLetter(prediction);
    }
  };

  const addSpace = () => {
    setSentence(prev => prev + ' ');
    setLastAddedLetter('');
  };
  
  const backspace = () => {
    setSentence(prev => prev.slice(0, -1));
    setLastAddedLetter('');
  };
  
  const clearSentence = () => {
    setSentence('');
    setLastAddedLetter('');
    setAutoAddCount(0);
  };

  const getConfidenceColor = () => {
    if (confidence >= 0.9) return '#4caf50';
    if (confidence >= 0.7) return '#2196f3';
    if (confidence >= 0.5) return '#ff9800';
    return '#f44336';
  };

  const getConfidenceLabel = () => {
    if (confidence >= 0.9) return '🔥 EXCELLENT';
    if (confidence >= 0.7) return '✅ GOOD';
    if (confidence >= 0.5) return '⚠️ OK';
    return '❌ LOW';
  };

  return (
    <div className="App">
      {/* Header */}
      <header className="app-header">
        <div className="logo">
          <span className="logo-icon">🤟</span>
          <h1>SignScribe Pro</h1>
        </div>
        <div className="header-stats">
          {isRunning && autoAddCount > 0 && (
            <div className="auto-add-counter">
              ⚡ Auto-added: {autoAddCount}
            </div>
          )}
          <div className="status-badge" style={{ backgroundColor: isRunning ? '#4caf50' : '#666' }}>
            {isRunning ? '● LIVE' : '○ IDLE'}
          </div>
        </div>
      </header>

      <div className="container">
        {/* Left Panel - Webcam */}
        <div className="panel left-panel">
          <div className="panel-header">
            <h2>📹 Live Camera</h2>
            {isRunning && <div className="fps-counter">{fps} FPS</div>}
          </div>
          
          <div className="webcam-wrapper">
            <Webcam
              ref={webcamRef}
              audio={false}
              screenshotFormat="image/jpeg"
              className="webcam-feed"
              videoConstraints={{
                width: 640,
                height: 480,
                facingMode: "user"
              }}
              mirrored={true}
            />
            
            {isRunning && (
              <div className="webcam-overlay">
                <div className="recording-dot"></div>
                {showAutoAddFeedback && (
                  <div className="auto-add-feedback">
                    ✨ AUTO-ADDED "{prediction}"
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="controls">
            {!isRunning ? (
              <button className="btn btn-start" onClick={handleStart}>
                <span className="btn-icon">▶</span>
                Start Recognition
              </button>
            ) : (
              <button className="btn btn-stop" onClick={handleStop}>
                <span className="btn-icon">⏹</span>
                Stop
              </button>
            )}
          </div>
        </div>

        {/* Right Panel - Results */}
        <div className="panel right-panel">
          <div className="panel-header">
            <h2>🎯 Recognition Results</h2>
          </div>

          {/* Prediction Display */}
          <div className="prediction-display">
            <div className="prediction-letter-large">
              {prediction}
            </div>
            
            <div className="prediction-stats">
              <div className="stat-item">
                <span className="stat-label">Confidence</span>
                <div className="confidence-bar-container">
                  <div 
                    className="confidence-bar-fill"
                    style={{ 
                      width: `${confidence * 100}%`,
                      backgroundColor: getConfidenceColor()
                    }}
                  ></div>
                </div>
                <span className="stat-value" style={{ color: getConfidenceColor() }}>
                  {Math.round(confidence * 100)}% - {getConfidenceLabel()}
                </span>
              </div>
            </div>

            {confidence >= 0.9 && prediction.toLowerCase() !== 'nothing' && prediction !== '...' ? (
              <div className="auto-add-notice">
                ⚡ AUTO-ADDING (≥90% confidence)
              </div>
            ) : (
              <button 
                className="btn btn-add-letter"
                onClick={manualAddToSentence}
                disabled={!isRunning || confidence < 0.5 || prediction === '...' || prediction.toLowerCase() === 'nothing'}
              >
                <span className="btn-icon">➕</span>
                Add "{prediction}" Manually
              </button>
            )}
          </div>

          {/* Sentence Builder */}
          <div className="sentence-builder">
            <div className="section-header">
              <h3>📝 Sentence Builder</h3>
            </div>
            
            <div className="sentence-display">
              {sentence || 'Start signing to build your message...'}
            </div>

            <div className="sentence-controls">
              <button className="btn btn-secondary" onClick={addSpace}>
                <span className="btn-icon">␣</span>
                Space
              </button>
              <button className="btn btn-secondary" onClick={backspace}>
                <span className="btn-icon">⌫</span>
                Delete
              </button>
              <button className="btn btn-danger" onClick={clearSentence}>
                <span className="btn-icon">🗑</span>
                Clear All
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="app-footer">
        <p>ASL Alphabet Recognition • PyTorch Hybrid Model • 99.52% Accuracy • Auto-add at ≥90%</p>
      </footer>
    </div>
  );
}

export default App;
