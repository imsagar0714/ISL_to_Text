const STATUS_MAP = {
  connecting: "Connecting",
  connected: "Live",
  disconnected: "Offline",
  "camera-error": "Camera Error",
  error: "Error",
};

export default function ConnectionBadge({ status }) {
  const label = STATUS_MAP[status] ?? "Unknown";

  return (
    <div className={`connection-badge connection-${status}`}>
      <span className="connection-dot" />
      <span>{label}</span>
    </div>
  );
}
