import { useEffect, useMemo, useRef, useState } from "react";

import PredictionPanel from "../components/PredictionPanel";
import WebcamPanel from "../components/WebcamPanel";

const WS_URL = import.meta.env.VITE_WS_URL ?? "ws://localhost:8000/ws/stream";
const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000/api";
const FRAME_INTERVAL_MS = 100;

const initialState = {
  prediction: null,
  confidence: 0,
  top_k: [],
  sentence: "",
  tokens: [],
  audio_base64: null,
  latency_ms: 0,
  window_fill: 0,
  window_target: 16,
  status: "warming-up",
  mode: "warming-up",
  detections: null,
};

export default function HomePage() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const streamRef = useRef(null);
  const lastAudioRef = useRef("");

  const [connectionStatus, setConnectionStatus] = useState("connecting");
  const [cameraReady, setCameraReady] = useState(false);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [error, setError] = useState("");
  const [state, setState] = useState(initialState);

  useEffect(() => {
    let active = true;

    async function startCamera() {
      try {
        const mediaStream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 960 },
            height: { ideal: 540 },
            facingMode: "user",
          },
          audio: false,
        });

        if (!active) {
          mediaStream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = mediaStream;
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }

        setCameraReady(true);
      } catch (cameraError) {
        setConnectionStatus("camera-error");
        setError(cameraError.message || "Unable to access webcam.");
      }
    }

    startCamera();

    return () => {
      active = false;
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    const socket = new WebSocket(WS_URL);
    wsRef.current = socket;

    socket.onopen = () => {
      setConnectionStatus("connected");
      setError("");
    };

    socket.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      if (payload.type === "prediction") {
        setState((current) => ({ ...current, ...payload }));
      }
      if (payload.type === "error") {
        setError(payload.message);
      }
    };

    socket.onerror = () => {
      setConnectionStatus("error");
      setError("WebSocket connection failed.");
    };

    socket.onclose = () => {
      setConnectionStatus("disconnected");
    };

    return () => socket.close();
  }, []);

  useEffect(() => {
    if (!cameraReady || connectionStatus !== "connected") {
      return undefined;
    }

    const timer = window.setInterval(() => {
      const socket = wsRef.current;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!socket || socket.readyState !== WebSocket.OPEN || !video || !canvas) {
        return;
      }

      if (socket.bufferedAmount > 200000) {
        return;
      }

      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context || video.videoWidth === 0 || video.videoHeight === 0) {
        return;
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);

      const frame = canvas.toDataURL("image/jpeg", 0.65);
      socket.send(JSON.stringify({ type: "frame", frame, timestamp: Date.now() }));
    }, FRAME_INTERVAL_MS);

    return () => window.clearInterval(timer);
  }, [cameraReady, connectionStatus]);

  useEffect(() => {
    if (!audioEnabled || !state.audio_base64 || state.audio_base64 === lastAudioRef.current) {
      return;
    }

    lastAudioRef.current = state.audio_base64;
    const audio = new Audio(`data:audio/mpeg;base64,${state.audio_base64}`);
    audio.play().catch(() => {});
  }, [audioEnabled, state.audio_base64]);

  async function replaySpeech() {
    if (!state.sentence) {
      return;
    }

    try {
      const response = await fetch(`${API_URL}/tts`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: state.sentence }),
      });

      if (!response.ok) {
        throw new Error("Unable to synthesize speech.");
      }

      const payload = await response.json();
      const audio = new Audio(`data:${payload.mime_type};base64,${payload.audio_base64}`);
      await audio.play();
    } catch (replayError) {
      setError(replayError.message || "Replay failed.");
    }
  }

  function resetPipeline() {
    setState(initialState);
    lastAudioRef.current = "";
    wsRef.current?.send(JSON.stringify({ type: "reset" }));
  }

  const statusMessage = useMemo(() => {
    if (error) {
      return error;
    }
    if (connectionStatus !== "connected") {
      return "Connecting to the backend stream.";
    }
    if (!cameraReady) {
      return "Waiting for webcam initialization.";
    }
    return "Streaming frames to the backend with live MediaPipe + CNN-LSTM inference.";
  }, [cameraReady, connectionStatus, error]);

  return (
    <main className="page-shell">
      <section className="hero-section">
        <div className="hero-copy">
          <p className="eyebrow">Indian Sign Language Recognition</p>
          <h1>Real-time ISL to text and speech conversion with a browser-first interface.</h1>
          <p className="hero-description">
            This client streams webcam frames over WebSockets, receives live predictions,
            forms sentences from stable gestures, and plays synthesized speech from the backend.
          </p>
        </div>
        <div className="status-panel">
          <span className="status-label">Pipeline status</span>
          <strong>{statusMessage}</strong>
        </div>
      </section>

      <section className="content-grid">
        <WebcamPanel
          status={connectionStatus}
          videoRef={videoRef}
          canvasRef={canvasRef}
          isCameraReady={cameraReady}
          audioEnabled={audioEnabled}
          onToggleAudio={() => setAudioEnabled((current) => !current)}
          onReset={resetPipeline}
        />
        <PredictionPanel state={state} onReplay={replaySpeech} />
      </section>
    </main>
  );
}

