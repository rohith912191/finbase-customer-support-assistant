import { useEffect, useRef } from "react";
import ChatMessage from "./ChatMessage.jsx";
import LoadingIndicator from "./LoadingIndicator.jsx";

export default function ChatWindow({ messages, loading }) {
  const endRef = useRef(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  return (
    <div className="chat-window" aria-live="polite">
      <div className="message message-assistant">
        <div className="avatar" aria-hidden="true">F</div>
        <div className="bubble bubble-assistant">
          <div className="assistant-label">FinBase Assistant</div>
          <p>Hello! Ask me anything about FinBase's financial products and services.</p>
        </div>
      </div>
      {messages.map((m) => (
        <ChatMessage key={m.id} message={m} />
      ))}
      {loading && <LoadingIndicator />}
      <div ref={endRef} />
    </div>
  );
}
