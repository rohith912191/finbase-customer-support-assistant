import SourceReferences from "./SourceReferences.jsx";

// Renders plain text with "- " bullet lines as a list (the LLM is instructed to use only that format).
function FormattedText({ text }) {
  const blocks = [];
  let list = [];
  text.split("\n").forEach((line) => {
    const trimmed = line.trim();
    if (/^[-•*]\s+/.test(trimmed)) {
      list.push(trimmed.replace(/^[-•*]\s+/, ""));
      return;
    }
    if (list.length) {
      blocks.push({ type: "list", items: list });
      list = [];
    }
    if (trimmed) blocks.push({ type: "p", text: trimmed });
  });
  if (list.length) blocks.push({ type: "list", items: list });
  return blocks.map((b, i) =>
    b.type === "list" ? (
      <ul key={i}>{b.items.map((item, j) => <li key={j}>{item}</li>)}</ul>
    ) : (
      <p key={i}>{b.text}</p>
    )
  );
}

export default function ChatMessage({ message }) {
  if (message.role === "user") {
    return (
      <div className="message message-user">
        <div className="bubble bubble-user">{message.text}</div>
      </div>
    );
  }
  const notFound = message.grounded === false;
  return (
    <div className="message message-assistant">
      <div className="avatar" aria-hidden="true">F</div>
      <div className={`bubble bubble-assistant${notFound ? " bubble-notfound" : ""}`}>
        <div className="assistant-label">
          FinBase Assistant
          {notFound && <span className="badge badge-warn">Not found in knowledge base</span>}
          {message.grounded && <span className="badge badge-ok">Grounded in policy documents</span>}
        </div>
        <div className="answer-text">
          <FormattedText text={message.text} />
        </div>
        {message.unverified?.length > 0 && (
          <div className="verify-warning">
            Please double-check: {message.unverified.join(", ")} could not be matched to the cited documents.
          </div>
        )}
        <SourceReferences sources={message.sources} />
      </div>
    </div>
  );
}
