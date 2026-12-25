export default function LoadingIndicator() {
  return (
    <div className="message message-assistant" role="status" aria-live="polite">
      <div className="avatar" aria-hidden="true">F</div>
      <div className="bubble bubble-assistant loading">
        <span className="dot" />
        <span className="dot" />
        <span className="dot" />
        <span className="loading-text">Searching FinBase policies…</span>
      </div>
    </div>
  );
}
