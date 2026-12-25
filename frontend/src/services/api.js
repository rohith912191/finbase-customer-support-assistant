// Base URL of the FastAPI backend. Empty = same origin (production build served by FastAPI,
// or the Vite dev proxy). Set VITE_API_URL when the frontend is hosted separately.
export const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
  } catch {
    throw new Error("Cannot reach the FinBase support service. Check your connection and try again.");
  }
  let data = null;
  try {
    data = await response.json();
  } catch {
    /* empty or non-JSON body */
  }
  if (!response.ok) {
    throw new Error(data?.detail || `Request failed (${response.status})`);
  }
  return data;
}

export function sendQuestion(question, conversationId) {
  return request("/api/chat", {
    method: "POST",
    body: JSON.stringify({ question, conversation_id: conversationId }),
  });
}

export function resetConversation(conversationId) {
  return request(`/api/chat/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
}

export function documentUrl(url) {
  return `${API_BASE}${url}`;
}
