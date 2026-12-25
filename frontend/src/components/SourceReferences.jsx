import { useState } from "react";
import { documentUrl } from "../services/api.js";

function SourceCard({ source, index }) {
  const [open, setOpen] = useState(false);
  const location = [source.section, source.subsection, source.faq_id].filter(Boolean).join(" › ");
  return (
    <li className="source-card">
      <div className="source-head">
        <span className="source-index">{index}</span>
        <div className="source-main">
          <div className="source-title">
            {source.title} <span className="source-file">({source.document})</span>
          </div>
          <div className="source-location">{location}</div>
          <div className="source-meta">
            <span>Page {source.page}</span>
            {source.clause_ref && <span>Clause {source.clause_ref}</span>}
            <span title="Cosine similarity between your question and this passage">
              Relevance {Math.round(source.relevance * 100)}%
            </span>
          </div>
        </div>
      </div>
      <div className="source-actions">
        <button type="button" className="link-button" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          {open ? "Hide excerpt" : "Show excerpt"}
        </button>
        <a href={documentUrl(source.url)} target="_blank" rel="noreferrer" className="link-button">
          Open PDF page ↗
        </a>
      </div>
      {open && <blockquote className="source-excerpt">{source.excerpt}</blockquote>}
    </li>
  );
}

export default function SourceReferences({ sources }) {
  if (!sources?.length) return null;
  return (
    <div className="sources">
      <div className="sources-label">Sources</div>
      <ol className="source-list">
        {sources.map((s, i) => (
          <SourceCard key={`${s.document}-${s.section}-${s.subsection}-${s.faq_id}`} source={s} index={i + 1} />
        ))}
      </ol>
    </div>
  );
}
