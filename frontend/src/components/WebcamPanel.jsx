import ConnectionBadge from "./ConnectionBadge";

export default function WebcamPanel({
  status,
  videoRef,
  canvasRef,
  isCameraReady,
  audioEnabled,
  onToggleAudio,
  onReset,
}) {
  return (
    <section className="panel webcam-panel">
      <div className="panel-header">
        <div>
          <p className="eyebrow">Live Webcam</p>
          <h2>Capture ISL gestures in real time</h2>
        </div>
        <ConnectionBadge status={status} />
      </div>

      <div className="video-shell">
        <video ref={videoRef} className="video-feed" autoPlay playsInline muted />
        <canvas ref={canvasRef} className="hidden-canvas" />
        <div className="video-overlay">
          <span>{isCameraReady ? "Camera ready" : "Requesting webcam access"}</span>
          <span>Keep both hands and upper body visible when possible</span>
        </div>
      </div>

      <div className="action-row">
        <button className="primary-button" type="button" onClick={onReset}>
          Reset sentence
        </button>
        <button className="secondary-button" type="button" onClick={onToggleAudio}>
          {audioEnabled ? "Mute auto speech" : "Enable auto speech"}
        </button>
      </div>
    </section>
  );
}

