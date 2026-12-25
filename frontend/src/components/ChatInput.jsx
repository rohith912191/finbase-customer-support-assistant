import { useState } from "react";

const MAX_LENGTH = 1000;

export default function ChatInput({ onSend, disabled }) {
  const [value, setValue] = useState("");
  const [hint, setHint] = useState("");

  const submit = (e) => {
    e.preventDefault();
    const question = value.trim();
    if (!question) {
      setHint("Please type a question first.");
      return;
    }
    setHint("");
    onSend(question);
    setValue("");
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) submit(e);
  };

  return (
    <form className="chat-input" onSubmit={submit}>
      <textarea
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          if (hint) setHint("");
        }}
        onKeyDown={onKeyDown}
        placeholder="Ask your question…"
        rows={1}
        maxLength={MAX_LENGTH}
        aria-label="Your question"
        disabled={disabled}
      />
      <button type="submit" className="btn-primary" disabled={disabled}>
        Send
      </button>
      {hint && <div className="input-hint">{hint}</div>}
    </form>
  );
}
