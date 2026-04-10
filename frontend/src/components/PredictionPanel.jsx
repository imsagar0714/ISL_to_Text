import StatCard from "./StatCard";

function renderDetectionState(detections) {
  if (!detections) {
    return "Waiting for landmarks";
  }

  const face = detections.face_detected ? "Face" : "No face";
  const pose = detections.pose_detected ? "Pose" : "No pose";
  const hands = `${detections.hands_detected ?? 0} hand(s)`;
  return `${hands} | ${face} | ${pose}`;
}

export default function PredictionPanel({ state, onReplay }) {
  const confidence = `${Math.round((state.confidence ?? 0) * 100)}%`;
  const topPredictions = state.top_k ?? [];

  return (
    <section className="panel prediction-panel">
      <div className="panel-header">
        <div>
          <p className="eyebrow">Recognition Output</p>
          <h2>Text, confidence, and sentence formation</h2>
        </div>
        <span className="mode-chip">{state.mode ?? "warming-up"}</span>
      </div>

      <div className="hero-output">
        <span className="hero-label">Detected gesture</span>
        <strong className="hero-text">{state.prediction ?? "Collecting context..."}</strong>
        <span className="hero-subtext">{renderDetectionState(state.detections)}</span>
      </div>

      <div className="stats-grid">
        <StatCard label="Confidence" value={confidence} detail="Highest softmax score" />
        <StatCard
          label="Latency"
          value={`${state.latency_ms ?? 0} ms`}
          detail="End-to-end backend inference"
        />
        <StatCard
          label="Sequence"
          value={`${state.window_fill ?? 0}/${state.window_target ?? 16}`}
          detail="Sliding window fill level"
        />
      </div>

      <div className="transcript-card">
        <span className="transcript-label">Sentence output</span>
        <p className="transcript-text">{state.sentence || "Your detected words will appear here."}</p>
        <div className="token-row">
          {(state.tokens ?? []).length ? (
            state.tokens.map((token, index) => (
              <span key={`${token}-${index}`} className="token-pill">
                {token.replaceAll("_", " ")}
              </span>
            ))
          ) : (
            <span className="empty-token">No committed gestures yet</span>
          )}
        </div>
      </div>

      <div className="topk-card">
        <div className="topk-header">
          <span>Top predictions</span>
          <button className="secondary-button" type="button" onClick={onReplay} disabled={!state.sentence}>
            Replay speech
          </button>
        </div>
        <div className="topk-list">
          {topPredictions.length ? (
            topPredictions.map((item) => (
              <div key={item.label} className="topk-item">
                <span>{item.label.replaceAll("_", " ")}</span>
                <strong>{Math.round(item.confidence * 100)}%</strong>
              </div>
            ))
          ) : (
            <span className="empty-token">Predictions will appear after 16 frames.</span>
          )}
        </div>
      </div>
    </section>
  );
}
