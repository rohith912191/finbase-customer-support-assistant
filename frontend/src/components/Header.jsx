export default function Header({ onReset, canReset }) {
  return (
    <header className="header">
      <div className="brand">
        <div className="brand-logo" aria-hidden="true">F</div>
        <div>
          <div className="brand-title">
            FinBase Support <span className="status-dot" aria-hidden="true" /> <span className="status-text">Online</span>
          </div>
          <div className="brand-subtitle">AI-powered financial assistance</div>
        </div>
      </div>
      <button type="button" className="btn-secondary" onClick={onReset} disabled={!canReset}>
        New conversation
      </button>
    </header>
  );
}
