
import React, { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgl';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { Camera, Download, Eye, Grid3x3, Mic, Pause, Play, Settings, Square, Zap } from 'lucide-react';

const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
  'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
  'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
  'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
  'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'watch', 'vase', 'scissors', 'teddy bear', 'hair drier',
  'toothbrush'
];

const ObjectDetectionApp = () => {
  const [isStreaming, setIsStreaming] = useState(false);
  const [detectedObjects, setDetectedObjects] = useState([]);
  const [selectedModel, setSelectedModel] = useState('coco-ssd');
  const [confidence, setConfidence] = useState(0.6);
  const [showSettings, setShowSettings] = useState(false);
  const [fps, setFps] = useState(0);
  const [stats, setStats] = useState({ total: 0, unique: 0 });
  const [modelStatus, setModelStatus] = useState('loading');
  const [activeTab, setActiveTab] = useState('objects');
  const [complianceEnabled, setComplianceEnabled] = useState(true);
  const [requiredItems, setRequiredItems] = useState(['person', 'backpack']);
  const [complianceDetected, setComplianceDetected] = useState([]);
  const [alertLog, setAlertLog] = useState([]);
  const [voiceFeedbackEnabled, setVoiceFeedbackEnabled] = useState(true);
  const [voiceAlertsEnabled, setVoiceAlertsEnabled] = useState(true);
  const [zoneEnabled, setZoneEnabled] = useState(true);
  const [zoneCenter, setZoneCenter] = useState({ x: 0.5, y: 0.5 });
  const [zoneSize, setZoneSize] = useState({ w: 0.6, h: 0.6 });
  const [speechSupported, setSpeechSupported] = useState(true);
  const [speechLang, setSpeechLang] = useState('fr-FR');
  const [isListening, setIsListening] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [interimTranscript, setInterimTranscript] = useState('');
  const [speechError, setSpeechError] = useState('');

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const modelRef = useRef(null);

  const animationRef = useRef(null);

  const isStreamingRef = useRef(false);
  const isDetectingRef = useRef(false);
  const lastDetectRef = useRef(0);
  const lastFrameRef = useRef(0);
  const complianceEnabledRef = useRef(complianceEnabled);
  const requiredItemsRef = useRef(requiredItems);
  const zoneRef = useRef({ enabled: zoneEnabled, center: zoneCenter, size: zoneSize });
  const voiceAlertsEnabledRef = useRef(voiceAlertsEnabled);
  const lastAlertRef = useRef(0);

  const speechRef = useRef(null);
  const isListeningRef = useRef(false);

  useEffect(() => {
    let cancelled = false;

    const loadModel = async () => {
      try {
        setModelStatus('loading');
        const model = await cocoSsd.load();
        if (cancelled) return;
        modelRef.current = model;
        setModelStatus('ready');
      } catch (err) {
        console.error('Model load error:', err);
        setModelStatus('error');
      }
    };

    loadModel();
    return () => {
      cancelled = true;
    };
  }, []);
  useEffect(() => {
    const setupBackend = async () => {
      try {
        await tf.setBackend('webgl');
        await tf.ready();
      } catch (err) {
        // ignore backend warning
      }
    };

    setupBackend();
  }, []);

  useEffect(() => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setSpeechSupported(false);
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = speechLang;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event) => {
      let interim = '';
      let finalText = '';
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        if (result.isFinal) {
          finalText += result[0].transcript;
        } else {
          interim += result[0].transcript;
        }
      }
      if (finalText) {
        setTranscript((prev) => (prev ? `${prev} ${finalText}` : finalText));
        runVoiceCommand(finalText);
      }
      setInterimTranscript(interim);
    };

    recognition.onerror = (event) => {
      setSpeechError(event.error || 'Micro error');
      setIsListening(false);
      isListeningRef.current = false;
    };

    recognition.onend = () => {
      if (isListeningRef.current) {
        try {
          recognition.start();
        } catch (err) {
          setIsListening(false);
          isListeningRef.current = false;
        }
      }
    };

    speechRef.current = recognition;
  }, []);

  useEffect(() => {
    complianceEnabledRef.current = complianceEnabled;
  }, [complianceEnabled]);

  useEffect(() => {
    requiredItemsRef.current = requiredItems;
  }, [requiredItems]);

  useEffect(() => {
    zoneRef.current = {
      enabled: zoneEnabled,
      center: zoneCenter,
      size: zoneSize
    };
  }, [zoneEnabled, zoneCenter, zoneSize]);

  useEffect(() => {
    voiceAlertsEnabledRef.current = voiceAlertsEnabled;
  }, [voiceAlertsEnabled]);

  useEffect(() => {
    if (!speechRef.current) return;
    speechRef.current.lang = speechLang;
    if (isListeningRef.current) {
      try {
        speechRef.current.stop();
        setTimeout(() => {
          try {
            speechRef.current.start();
          } catch (err) {
            // ignore
          }
        }, 150);
      } catch (err) {
        // ignore
      }
    }
  }, [speechLang]);

  const runVoiceCommand = (rawText) => {
    const text = normalizeSpeech(rawText);

    const startPhrases = [
      'demarrer camera',
      'demarre camera',
      'demarrer la camera',
      'lance la camera',
      'lancer camera',
      'start camera',
      'start the camera'
    ];
    const stopPhrases = [
      'arreter camera',
      'arrete camera',
      'arreter la camera',
      'stop camera',
      'stop the camera',
      'coupe la camera'
    ];
    const capturePhrases = [
      'capture',
      'capturer',
      'prends une photo',
      'prendre une photo',
      'screenshot',
      'take a screenshot',
      'take a photo'
    ];
    const clearPhrases = [
      'effacer transcription',
      'efface transcription',
      'clear transcript',
      'clear transcription'
    ];
    const openSettings = [
      'ouvrir parametres',
      'ouvre les parametres',
      'open settings'
    ];
    const closeSettings = [
      'fermer parametres',
      'ferme les parametres',
      'close settings'
    ];
    const enableCompliance = [
      'activer conformite',
      'active conformite',
      'enable compliance'
    ];
    const disableCompliance = [
      'desactiver conformite',
      'desactive conformite',
      'disable compliance'
    ];
    const enableZone = [
      'activer zone',
      'active zone',
      'enable zone'
    ];
    const disableZone = [
      'desactiver zone',
      'desactive zone',
      'disable zone'
    ];
    const setFrench = [
      'passe en francais',
      'langue francaise',
      'francais',
      'switch to french'
    ];
    const setEnglish = [
      'passe en anglais',
      'langue anglaise',
      'anglais',
      'english',
      'switch to english'
    ];
    const showObjects = [
      'onglet objets',
      'mode objets',
      'show objects',
      'tab objects'
    ];
    const showSpeech = [
      'onglet speech',
      'mode speech',
      'show speech',
      'tab speech'
    ];

    if (matchAny(text, startPhrases)) {
      if (!isStreamingRef.current) {
        startCamera();
        speak('Caméra démarrée');
      }
      return true;
    }
    if (matchAny(text, stopPhrases)) {
      if (isStreamingRef.current) {
        stopCamera();
        speak('Caméra arrêtée');
      }
      return true;
    }
    if (matchAny(text, capturePhrases)) {
      if (isStreamingRef.current) {
        captureFrame();
        speak('Capture enregistrée');
      }
      return true;
    }
    if (matchAny(text, clearPhrases)) {
      setTranscript('');
      setInterimTranscript('');
      speak('Transcription effacée');
      return true;
    }
    if (matchAny(text, openSettings)) {
      setShowSettings(true);
      speak('Paramètres ouverts');
      return true;
    }
    if (matchAny(text, closeSettings)) {
      setShowSettings(false);
      speak('Paramètres fermés');
      return true;
    }
    if (matchAny(text, enableCompliance)) {
      setComplianceEnabled(true);
      speak('Conformité activée');
      return true;
    }
    if (matchAny(text, disableCompliance)) {
      setComplianceEnabled(false);
      speak('Conformité désactivée');
      return true;
    }
    if (matchAny(text, enableZone)) {
      setZoneEnabled(true);
      speak('Zone activée');
      return true;
    }
    if (matchAny(text, disableZone)) {
      setZoneEnabled(false);
      speak('Zone désactivée');
      return true;
    }
    if (matchAny(text, setFrench)) {
      setSpeechLang('fr-FR');
      speak('Langue française');
      return true;
    }
    if (matchAny(text, setEnglish)) {
      setSpeechLang('en-US');
      speak('English selected');
      return true;
    }
    if (matchAny(text, showObjects)) {
      setActiveTab('objects');
      speak('Mode objets');
      return true;
    }
    if (matchAny(text, showSpeech)) {
      setActiveTab('speech');
      speak('Mode vocal');
      return true;
    }
    return false;
  };

  const startListening = () => {
    if (!speechRef.current) return;
    setSpeechError('');
    setInterimTranscript('');
    isListeningRef.current = true;
    setIsListening(true);
    try {
      speechRef.current.start();
    } catch (err) {
      setSpeechError('Cannot start microphone');
      setIsListening(false);
      isListeningRef.current = false;
    }
  };

  const stopListening = () => {
    if (!speechRef.current) return;
    isListeningRef.current = false;
    setIsListening(false);
    setInterimTranscript('');
    try {
      speechRef.current.stop();
    } catch (err) {
      // ignore
    }
  };

  const speak = (message) => {
    if (!voiceFeedbackEnabled || !('speechSynthesis' in window)) return;
    if (!message) return;
    const utterance = new SpeechSynthesisUtterance(message);
    utterance.lang = speechLang;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  };

  const normalizeSpeech = (text) =>
    text
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();

  const matchAny = (text, phrases) => phrases.some((phrase) => text.includes(phrase));

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 24 },
          facingMode: 'user'
        }
      });

      if (videoRef.current) {
        const video = videoRef.current;
        video.srcObject = stream;
        streamRef.current = stream;
        isStreamingRef.current = true;
        setIsStreaming(true);

        const startLoop = () => {
          if (!animationRef.current) {
            lastFrameRef.current = performance.now();
            animationRef.current = requestAnimationFrame(detectObjects);
          }
        };

        video.play().catch(() => {});

        if (video.readyState >= 2) {
          startLoop();
        } else {
          video.addEventListener('loadeddata', startLoop, { once: true });
          video.addEventListener('loadedmetadata', startLoop, { once: true });
          video.addEventListener('canplay', startLoop, { once: true });
        }
      }
    } catch (err) {
      console.error('Camera error:', err);
      alert('Cannot access camera. Check permissions.');
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }

    isStreamingRef.current = false;
    setIsStreaming(false);
    setDetectedObjects([]);
  };

  const addAlert = (message) => {
    const timestamp = new Date();
    const entry = {
      time: timestamp.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' }),
      message
    };
    setAlertLog((prev) => [entry, ...prev].slice(0, 6));
  };

  const detectObjects = async (time) => {
    if (!isStreamingRef.current) return;
    if (!videoRef.current || !canvasRef.current) return;
    if (!modelRef.current) {
      animationRef.current = requestAnimationFrame(detectObjects);
      return;
    }

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    if (video.videoWidth === 0 || video.videoHeight === 0) {
      animationRef.current = requestAnimationFrame(detectObjects);
      return;
    }

    const now = typeof time === 'number' ? time : performance.now();
    if (now - lastDetectRef.current < 300) {
      animationRef.current = requestAnimationFrame(detectObjects);
      return;
    }

    if (isDetectingRef.current) {
      animationRef.current = requestAnimationFrame(detectObjects);
      return;
    }

    isDetectingRef.current = true;

    try {
      const predictions = await modelRef.current.detect(video);
      const objects = predictions
        .filter((pred) => pred.score >= confidence)
        .map((pred) => ({
          class: pred.class,
          confidence: pred.score,
          bbox: {
            x: pred.bbox[0],
            y: pred.bbox[1],
            width: pred.bbox[2],
            height: pred.bbox[3]
          }
        }));

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const zoneConfig = zoneRef.current;
      let zoneRect = null;
      if (zoneConfig.enabled) {
        const zoneW = zoneConfig.size.w * canvas.width;
        const zoneH = zoneConfig.size.h * canvas.height;
        const zoneX = zoneConfig.center.x * canvas.width - zoneW / 2;
        const zoneY = zoneConfig.center.y * canvas.height - zoneH / 2;
        zoneRect = {
          x: Math.max(0, zoneX),
          y: Math.max(0, zoneY),
          width: Math.min(canvas.width, zoneW),
          height: Math.min(canvas.height, zoneH)
        };

        ctx.save();
        ctx.setLineDash([10, 8]);
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
        ctx.lineWidth = 2;
        ctx.strokeRect(zoneRect.x, zoneRect.y, zoneRect.width, zoneRect.height);
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(34, 211, 238, 0.08)';
        ctx.fillRect(zoneRect.x, zoneRect.y, zoneRect.width, zoneRect.height);
        ctx.restore();
      }

      objects.forEach((obj) => {
        const { x, y, width, height } = obj.bbox;
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, width, height);

        const labelHeight = 24;
        let labelY = y - labelHeight;
        if (labelY < 0) labelY = y + 6;
        if (labelY + labelHeight > canvas.height) {
          labelY = canvas.height - labelHeight;
        }

        ctx.fillStyle = 'rgba(0, 255, 0, 0.8)';
        ctx.fillRect(x, labelY, width, labelHeight);

        ctx.fillStyle = '#000';
        ctx.font = 'bold 16px Arial';
        ctx.fillText(
          `${obj.class} ${(obj.confidence * 100).toFixed(0)}%`,
          x + 5,
          labelY + 16
        );
      });

      const complianceObjects = complianceEnabledRef.current && zoneRect
        ? objects.filter((obj) => {
            const cx = obj.bbox.x + obj.bbox.width / 2;
            const cy = obj.bbox.y + obj.bbox.height / 2;
            return (
              cx >= zoneRect.x &&
              cx <= zoneRect.x + zoneRect.width &&
              cy >= zoneRect.y &&
              cy <= zoneRect.y + zoneRect.height
            );
          })
        : objects;

      setDetectedObjects(objects);
      setComplianceDetected(complianceObjects);
      setStats({
        total: objects.length,
        unique: new Set(objects.map((o) => o.class)).size
      });

      const delta = now - lastFrameRef.current;
      if (delta > 0) {
        const nextFps = 1000 / delta;
        setFps((prev) => Math.round(prev * 0.9 + nextFps * 0.1));
      }
      lastFrameRef.current = now;
      lastDetectRef.current = now;
    } catch (err) {
      console.error('Detection error:', err);
    } finally {
      isDetectingRef.current = false;
      animationRef.current = requestAnimationFrame(detectObjects);
    }
  };
  const captureFrame = () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const link = document.createElement('a');
    link.download = `capture_${Date.now()}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  const ObjectCard = ({ obj, index }) => (
    <div className="ui-card" style={{ animationDelay: `${index * 0.05}s` }}>
      <div className="ui-card__icon">
        <Eye className="w-5 h-5 text-white" />
      </div>
      <div className="flex-1 min-w-0">
        <div className="ui-card__title">{obj.class}</div>
        <div className="ui-card__meta">
          Confidence: {(obj.confidence * 100).toFixed(1)}%
        </div>
      </div>
      <div className="ui-card__bar">
        <div
          className="ui-card__bar-fill"
          style={{ width: `${obj.confidence * 100}%` }}
        />
      </div>
    </div>
  );

  const detectedSet = new Set(detectedObjects.map((obj) => obj.class));
  const complianceSet = new Set(complianceDetected.map((obj) => obj.class));
  if (complianceSet.has('clock')) {
    complianceSet.add('watch');
  }
  const missingItems = complianceEnabled
    ? requiredItems.filter((item) => !complianceSet.has(item))
    : [];
  const complianceStatus = !complianceEnabled
    ? 'Disabled'
    : requiredItems.length === 0
      ? 'Select required items to start'
      : missingItems.length === 0
        ? 'Compliant'
        : `Missing: ${missingItems.join(', ')}`;
  const missingKey = missingItems.join('|');

  useEffect(() => {
    if (!complianceEnabled || !isStreaming) return;
    if (!voiceAlertsEnabledRef.current) return;
    if (!missingItems.length) return;
    const now = Date.now();
    if (now - lastAlertRef.current < 7000) return;
    lastAlertRef.current = now;
    const message = `Attention: objet manquant ${missingItems.join(', ')}`;
    addAlert(message);
    speak(message);
  }, [complianceEnabled, isStreaming, missingKey, voiceAlertsEnabled, voiceFeedbackEnabled]);

  return (
    <div className="min-h-screen ui-shell">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Syne:wght@600;700&display=swap');
        :root {
          color-scheme: dark;
        }
        .ui-shell {
          position: relative;
          overflow: hidden;
          background: #0a0f1d;
          color: #e5e7eb;
          font-family: "Space Grotesk", ui-sans-serif, system-ui, sans-serif;
        }
        .ui-bg {
          position: absolute;
          inset: 0;
          background:
            radial-gradient(800px 500px at 12% 10%, rgba(34, 211, 238, 0.28), transparent 60%),
            radial-gradient(800px 500px at 88% 0%, rgba(251, 191, 36, 0.25), transparent 62%),
            radial-gradient(700px 420px at 50% 100%, rgba(129, 140, 248, 0.18), transparent 65%),
            linear-gradient(180deg, #0a0f1d 0%, #0b122a 40%, #0a0f1d 100%);
        }
        .ui-grid {
          position: absolute;
          inset: -10%;
          background-image:
            linear-gradient(90deg, rgba(148, 163, 184, 0.08) 1px, transparent 1px),
            linear-gradient(180deg, rgba(148, 163, 184, 0.08) 1px, transparent 1px);
          background-size: 48px 48px;
          opacity: 0.25;
          pointer-events: none;
        }
        .ui-shell .ui-content {
          position: relative;
          z-index: 1;
          padding: 28px;
        }
        .ui-header {
          display: flex;
          flex-wrap: wrap;
          gap: 16px;
          align-items: center;
          justify-content: space-between;
        }
        .ui-title {
          font-family: "Syne", "Space Grotesk", ui-sans-serif, system-ui, sans-serif;
          letter-spacing: 0.02em;
        }
        .ui-subtitle {
          color: rgba(226, 232, 240, 0.72);
        }
        .ui-icon {
          width: 48px;
          height: 48px;
          border-radius: 14px;
          background: linear-gradient(140deg, #22d3ee, #a855f7);
          box-shadow: 0 12px 30px rgba(34, 211, 238, 0.25);
          display: grid;
          place-items: center;
        }
        .ui-ghost {
          border-radius: 12px;
          border: 1px solid rgba(148, 163, 184, 0.2);
          background: rgba(15, 23, 42, 0.4);
          padding: 10px;
          transition: all 0.2s ease;
        }
        .ui-ghost:hover {
          border-color: rgba(56, 189, 248, 0.5);
          box-shadow: 0 10px 20px rgba(15, 23, 42, 0.4);
        }
        .ui-panel {
          border-radius: 18px;
          border: 1px solid rgba(148, 163, 184, 0.2);
          background: rgba(15, 23, 42, 0.6);
          box-shadow: 0 18px 40px rgba(15, 23, 42, 0.45);
          backdrop-filter: blur(12px);
        }
        .ui-chip {
          border-radius: 999px;
          padding: 10px 18px;
          border: 1px solid rgba(148, 163, 184, 0.24);
          background: rgba(15, 23, 42, 0.35);
          color: #e2e8f0;
          font-weight: 600;
          transition: transform 0.2s ease, border 0.2s ease, background 0.2s ease;
        }
        .ui-chip:hover {
          transform: translateY(-1px);
          border-color: rgba(251, 191, 36, 0.5);
        }
        .ui-chip--active {
          background: linear-gradient(120deg, rgba(34, 211, 238, 0.9), rgba(59, 130, 246, 0.9));
          color: #08121f;
          border-color: transparent;
          box-shadow: 0 12px 24px rgba(34, 211, 238, 0.35);
        }
        .ui-chip--active-alt {
          background: linear-gradient(120deg, rgba(251, 191, 36, 0.95), rgba(251, 146, 60, 0.95));
          color: #160b02;
        }
        .ui-stat {
          border-radius: 16px;
          padding: 16px;
          background: rgba(15, 23, 42, 0.7);
          border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .ui-stat__label {
          display: flex;
          align-items: center;
          gap: 8px;
          color: rgba(226, 232, 240, 0.7);
          font-size: 12px;
          text-transform: uppercase;
          letter-spacing: 0.16em;
        }
        .ui-stat__value {
          font-size: 32px;
          font-weight: 700;
          color: #f8fafc;
          margin-top: 6px;
        }
        .ui-frame {
          border-radius: 24px;
          border: 1px solid rgba(148, 163, 184, 0.25);
          background: rgba(2, 6, 23, 0.85);
          box-shadow: 0 25px 60px rgba(2, 6, 23, 0.6);
        }
        .ui-live {
          background: rgba(239, 68, 68, 0.9);
          color: white;
          padding: 4px 12px;
          border-radius: 999px;
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.08em;
        }
        .ui-button {
          border-radius: 14px;
          padding: 14px 18px;
          font-size: 14px;
          font-weight: 700;
          transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .ui-button:hover {
          transform: translateY(-1px);
        }
        .ui-button--start {
          background: linear-gradient(120deg, #34d399, #22d3ee);
          color: #03131a;
          box-shadow: 0 14px 26px rgba(34, 211, 238, 0.35);
        }
        .ui-button--stop {
          background: linear-gradient(120deg, #f87171, #f97316);
          color: #1f0905;
          box-shadow: 0 14px 26px rgba(248, 113, 113, 0.35);
        }
        .ui-button--ghost {
          border: 1px solid rgba(148, 163, 184, 0.24);
          background: rgba(15, 23, 42, 0.4);
          color: #e2e8f0;
        }
        .ui-card {
          display: flex;
          align-items: center;
          gap: 14px;
          padding: 14px;
          border-radius: 16px;
          border: 1px solid rgba(148, 163, 184, 0.15);
          background: rgba(15, 23, 42, 0.6);
        }
        .ui-card__icon {
          width: 44px;
          height: 44px;
          border-radius: 14px;
          background: linear-gradient(140deg, rgba(34, 211, 238, 0.3), rgba(129, 140, 248, 0.3));
          display: grid;
          place-items: center;
        }
        .ui-card__title {
          font-weight: 700;
          color: #f8fafc;
          text-transform: capitalize;
        }
        .ui-card__meta {
          font-size: 12px;
          color: rgba(226, 232, 240, 0.6);
        }
        .ui-card__bar {
          width: 72px;
          height: 8px;
          border-radius: 999px;
          background: rgba(148, 163, 184, 0.2);
          overflow: hidden;
        }
        .ui-card__bar-fill {
          height: 100%;
          background: linear-gradient(90deg, #22d3ee, #a855f7);
        }
        .ui-input,
        .ui-select {
          width: 100%;
          border-radius: 12px;
          border: 1px solid rgba(148, 163, 184, 0.24);
          background: rgba(2, 6, 23, 0.6);
          color: #e2e8f0;
          padding: 10px 12px;
        }
        .ui-terminal {
          border-radius: 14px;
          background: rgba(2, 6, 23, 0.75);
          border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .video-mirror {
          transform: scaleX(-1);
        }
      `}</style>
      <div className="ui-bg" aria-hidden="true" />
      <div className="ui-grid" aria-hidden="true" />
      <div className="ui-content max-w-6xl mx-auto space-y-6">
        <header className="ui-header">
          <div className="flex items-center gap-3">
            <div className="ui-icon">
              <Camera className="w-6 h-6 text-slate-900" />
            </div>
            <div>
              <h1 className="text-3xl font-bold ui-title">Object & Voice Studio</h1>
              <p className="text-sm ui-subtitle">
                Real time perception with voice control
              </p>
            </div>
          </div>
          <button
            onClick={() => setShowSettings(!showSettings)}
            className="ui-ghost"
          >
            <Settings className="w-5 h-5" />
          </button>
        </header>

        {showSettings && (
          <div className="ui-panel p-5">
            <h3 className="text-lg font-semibold mb-4">Detection settings</h3>
            <div className="grid md:grid-cols-2 gap-6">
              <div>
                <label className="block text-sm text-slate-300 mb-2">Detection model</label>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="ui-select text-sm"
                >
                  <option value="coco-ssd">COCO-SSD (General)</option>
                  <option value="yolo">YOLO v5 (Fast)</option>
                  <option value="mobilenet">MobileNet (Light)</option>
                </select>
              </div>
              <div>
                <label className="block text-sm text-slate-300 mb-2">
                  Confidence: {(confidence * 100).toFixed(0)}%
                </label>
                <input
                  type="range"
                  min="0.1"
                  max="1"
                  step="0.05"
                  value={confidence}
                  onChange={(e) => setConfidence(parseFloat(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
            <div className="mt-6 grid md:grid-cols-2 gap-4 text-sm text-slate-300">
              <label className="flex items-center gap-3">
                <input
                  type="checkbox"
                  checked={voiceFeedbackEnabled}
                  onChange={(e) => setVoiceFeedbackEnabled(e.target.checked)}
                />
                Voice feedback
              </label>
              <label className="flex items-center gap-3">
                <input
                  type="checkbox"
                  checked={voiceAlertsEnabled}
                  onChange={(e) => setVoiceAlertsEnabled(e.target.checked)}
                />
                Compliance voice alerts
              </label>
              <label className="flex items-center gap-3">
                <input
                  type="checkbox"
                  checked={complianceEnabled}
                  onChange={(e) => setComplianceEnabled(e.target.checked)}
                />
                Compliance mode
              </label>
              <label className="flex items-center gap-3">
                <input
                  type="checkbox"
                  checked={zoneEnabled}
                  onChange={(e) => setZoneEnabled(e.target.checked)}
                />
                Control zone overlay
              </label>
            </div>
          </div>
        )}

        <div className="flex flex-wrap gap-3">
          <button
            onClick={() => setActiveTab('objects')}
            className={`ui-chip ${activeTab === 'objects' ? 'ui-chip--active' : ''}`}
          >
            Objects
          </button>
          <button
            onClick={() => setActiveTab('speech')}
            className={`ui-chip ${activeTab === 'speech' ? 'ui-chip--active ui-chip--active-alt' : ''}`}
          >
            Speech
          </button>
        </div>

        <div className="grid lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 space-y-4">
            <div className="grid grid-cols-3 gap-4">
              <div className="ui-stat">
                <div className="ui-stat__label">
                  <Zap className="w-4 h-4" />
                  FPS
                </div>
                <div className="ui-stat__value">{fps}</div>
              </div>
              <div className="ui-stat">
                <div className="ui-stat__label">
                  <Eye className="w-4 h-4" />
                  Objects
                </div>
                <div className="ui-stat__value">{stats.total}</div>
              </div>
              <div className="ui-stat">
                <div className="ui-stat__label">
                  <Grid3x3 className="w-4 h-4" />
                  Types
                </div>
                <div className="ui-stat__value">{stats.unique}</div>
              </div>
            </div>

            <div className="relative overflow-hidden ui-frame">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full h-auto video-mirror"
                style={{ display: isStreaming ? 'block' : 'none' }}
              />

              <canvas
                ref={canvasRef}
                className="absolute top-0 left-0 w-full h-full video-mirror pointer-events-none z-10"
                style={{ display: isStreaming && activeTab === 'objects' ? 'block' : 'none' }}
              />

              {!isStreaming && (
                <div className="flex h-96 items-center justify-center text-slate-400">
                  Camera is off
                </div>
              )}

              {isStreaming && (
                <div className="absolute top-3 right-3 ui-live">LIVE</div>
              )}
            </div>

            <div className="flex gap-3">
              <button
                onClick={isStreaming ? stopCamera : startCamera}
                className={`flex-1 ui-button ${isStreaming ? 'ui-button--stop' : 'ui-button--start'}`}
              >
                {isStreaming ? (
                  <span className="flex items-center justify-center gap-2">
                    <Pause className="w-5 h-5" />
                    Stop
                  </span>
                ) : (
                  <span className="flex items-center justify-center gap-2">
                    <Play className="w-5 h-5" />
                    Start
                  </span>
                )}
              </button>
              <button
                onClick={captureFrame}
                disabled={!isStreaming}
                className="ui-button ui-button--ghost disabled:opacity-50"
              >
                <Download className="w-5 h-5" />
              </button>
            </div>
          </div>
          <div className="space-y-4">
            {activeTab === 'objects' && (
              <div className="ui-panel p-6">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <Square className="w-5 h-5" />
                  Detected objects
                </h3>
                <div className="space-y-3 max-h-[600px] overflow-y-auto pr-2">
                  {detectedObjects.length > 0 ? (
                    detectedObjects.map((obj, idx) => (
                      <ObjectCard key={idx} obj={obj} index={idx} />
                    ))
                  ) : (
                    <div className="text-sm text-slate-400">
                      {isStreaming ? 'Scanning...' : 'Start the camera'}
                    </div>
                  )}
                </div>
              </div>
            )}

            {activeTab === 'objects' && (
              <div className="ui-panel p-6">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-lg font-semibold">Safety compliance</h3>
                  <button
                    onClick={() => setComplianceEnabled((prev) => !prev)}
                    className={`ui-chip ${complianceEnabled ? 'ui-chip--active' : ''}`}
                    type="button"
                  >
                    {complianceEnabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>

                <div className="text-sm text-slate-300 mb-3">
                  Monitor key objects inside a control zone. This model detects COCO classes only
                  (helmets/badges need a custom model). Watch maps to the COCO "clock" label.
                </div>

                <div className="flex flex-wrap gap-2 mb-4">
                  <button
                    type="button"
                    className="ui-chip ui-chip--active"
                    onClick={() => setRequiredItems(['person', 'backpack', 'handbag'])}
                  >
                    Entry kit
                  </button>
                  <button
                    type="button"
                    className="ui-chip"
                    onClick={() => setRequiredItems(['person', 'laptop', 'keyboard', 'mouse'])}
                  >
                    Workstation
                  </button>
                  <button
                    type="button"
                    className="ui-chip"
                    onClick={() => setRequiredItems([])}
                  >
                    Clear
                  </button>
                </div>

                <div className="text-sm font-semibold mb-2">Required items</div>
                <div className="grid grid-cols-2 gap-2 max-h-[180px] overflow-y-auto pr-1 text-sm">
                  {COCO_CLASSES.map((item) => {
                    const isChecked = requiredItems.includes(item);
                    return (
                      <label key={item} className="flex items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => {
                            setRequiredItems((prev) =>
                              isChecked
                                ? prev.filter((value) => value !== item)
                                : [...prev, item]
                            );
                          }}
                        />
                        <span className="capitalize">{item}</span>
                      </label>
                    );
                  })}
                </div>

                <div className="mt-4 rounded-xl border border-white/10 bg-black/40 p-3 text-sm">
                  <div className="flex items-center justify-between">
                    <span>Status</span>
                    <span
                      className={
                        !complianceEnabled
                          ? 'text-slate-400'
                          : missingItems.length === 0
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                      }
                    >
                      {complianceStatus}
                    </span>
                  </div>
                  <div className="text-xs text-slate-400 mt-2">
                    Detected (zone): {complianceEnabled ? (Array.from(complianceSet).join(', ') || 'None') : 'Disabled'}
                  </div>
                </div>

                <div className="mt-4 rounded-xl border border-white/10 bg-black/40 p-3 text-sm">
                  <div className="flex items-center justify-between mb-3">
                    <span>Control zone</span>
                    <label className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={zoneEnabled}
                        onChange={(e) => setZoneEnabled(e.target.checked)}
                      />
                      Enabled
                    </label>
                  </div>
                  <div className="grid gap-3 text-xs text-slate-300">
                    <label className="flex items-center justify-between gap-3">
                      X
                      <input
                        type="range"
                        min="0.1"
                        max="0.9"
                        step="0.05"
                        value={zoneCenter.x}
                        onChange={(e) =>
                          setZoneCenter((prev) => ({ ...prev, x: parseFloat(e.target.value) }))
                        }
                        className="flex-1"
                      />
                    </label>
                    <label className="flex items-center justify-between gap-3">
                      Y
                      <input
                        type="range"
                        min="0.1"
                        max="0.9"
                        step="0.05"
                        value={zoneCenter.y}
                        onChange={(e) =>
                          setZoneCenter((prev) => ({ ...prev, y: parseFloat(e.target.value) }))
                        }
                        className="flex-1"
                      />
                    </label>
                    <label className="flex items-center justify-between gap-3">
                      Width
                      <input
                        type="range"
                        min="0.2"
                        max="1"
                        step="0.05"
                        value={zoneSize.w}
                        onChange={(e) =>
                          setZoneSize((prev) => ({ ...prev, w: parseFloat(e.target.value) }))
                        }
                        className="flex-1"
                      />
                    </label>
                    <label className="flex items-center justify-between gap-3">
                      Height
                      <input
                        type="range"
                        min="0.2"
                        max="1"
                        step="0.05"
                        value={zoneSize.h}
                        onChange={(e) =>
                          setZoneSize((prev) => ({ ...prev, h: parseFloat(e.target.value) }))
                        }
                        className="flex-1"
                      />
                    </label>
                  </div>
                </div>

                <div className="mt-4 rounded-xl border border-white/10 bg-black/40 p-3 text-sm">
                  <div className="flex items-center justify-between">
                    <span>Alert history</span>
                    <button
                      type="button"
                      onClick={() => setAlertLog([])}
                      className="text-xs text-slate-400 hover:text-white"
                    >
                      Clear
                    </button>
                  </div>
                  <div className="mt-2 space-y-2 text-xs text-slate-300 max-h-[120px] overflow-y-auto pr-1">
                    {alertLog.length === 0 ? (
                      <div className="text-slate-400">No alerts yet.</div>
                    ) : (
                      alertLog.map((entry, idx) => (
                        <div key={`${entry.time}-${idx}`} className="flex justify-between gap-3">
                          <span className="text-slate-400">{entry.time}</span>
                          <span className="flex-1">{entry.message}</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'speech' && (
              <div className="ui-panel p-6">
                <h3 className="text-lg font-semibold mb-4">Speech recognition</h3>

                {!speechSupported ? (
                  <p className="text-sm text-red-200">
                    Speech recognition not supported in this browser.
                  </p>
                ) : (
                  <>
                    <div className="flex items-center gap-3 mb-4">
                      <label className="text-xs text-slate-300">Lang</label>
                      <select
                        value={speechLang}
                        onChange={(e) => setSpeechLang(e.target.value)}
                        className="ui-select text-sm"
                      >
                        <option value="fr-FR">Francais</option>
                        <option value="en-US">English</option>
                      </select>
                    </div>

                    <div className="flex gap-3 mb-4">
                      <button
                        onClick={isListening ? stopListening : startListening}
                        className={`flex-1 ui-button ${isListening ? 'ui-button--stop' : 'ui-button--start'}`}
                      >
                        {isListening ? 'Stop' : 'Listen'}
                      </button>
                      <button
                        onClick={() => { setTranscript(''); setInterimTranscript(''); }}
                        className="ui-button ui-button--ghost"
                      >
                        Clear
                      </button>
                    </div>

                    {speechError && (
                      <div className="mb-3 text-sm text-red-200">{speechError}</div>
                    )}

                    <div className="min-h-[96px] ui-terminal p-3 text-sm">
                      <span>{transcript}</span>
                      {interimTranscript && (
                        <span className="text-slate-300"> {interimTranscript}</span>
                      )}
                      {!transcript && !interimTranscript && (
                        <span className="text-slate-400">No transcript yet.</span>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ObjectDetectionApp;
