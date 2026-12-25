import { useCallback, useState } from "react";
import Header from "../components/Header.jsx";
import ChatWindow from "../components/ChatWindow.jsx";
import ChatInput from "../components/ChatInput.jsx";
import SuggestedQuestions from "../components/SuggestedQuestions.jsx";
import ErrorMessage from "../components/ErrorMessage.jsx";
import { resetConversation, sendQuestion } from "../services/api.js";

const newConversationId = () =>
  globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;

let messageCounter = 0;
const nextId = () => ++messageCounter;

export default function ChatPage() {
  const [conversationId, setConversationId] = useState(newConversationId);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastQuestion, setLastQuestion] = useState("");

  const ask = useCallback(
    async (question, { retry = false } = {}) => {
      if (!question.trim() || loading) return;
      setError("");
      setLastQuestion(question);
      if (!retry) setMessages((prev) => [...prev, { id: nextId(), role: "user", text: question }]);
      setLoading(true);
      try {
        const data = await sendQuestion(question, conversationId);
        setMessages((prev) => [
          ...prev,
          {
            id: nextId(),
            role: "assistant",
            text: data.answer,
            sources: data.sources,
            grounded: data.grounded,
            unverified: data.unverified_figures,
          },
        ]);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    },
    [conversationId, loading]
  );

  const reset = async () => {
    const old = conversationId;
    setMessages([]);
    setError("");
    setConversationId(newConversationId());
    try {
      await resetConversation(old);
    } catch {
      /* the server forgets idle conversations anyway */
    }
  };

  return (
    <div className="app">
      <Header onReset={reset} canReset={messages.length > 0 && !loading} />
      <main className="main">
        {messages.length === 0 && <SuggestedQuestions onSelect={(q) => ask(q)} disabled={loading} />}
        <ChatWindow messages={messages} loading={loading} />
        <ErrorMessage
          message={error}
          onRetry={lastQuestion ? () => ask(lastQuestion, { retry: true }) : null}
          onDismiss={() => setError("")}
        />
      </main>
      <footer className="footer">
        <ChatInput onSend={ask} disabled={loading} />
        <div className="disclaimer">
          Answers are generated only from FinBase policy documents (effective October 1, 2026) and cite their sources.
        </div>
      </footer>
    </div>
  );
}
