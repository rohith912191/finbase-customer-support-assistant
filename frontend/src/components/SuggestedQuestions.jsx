export const CATEGORIES = [
  { title: "Fixed Deposits", hint: "Interest rates and maturity", question: "What is the interest rate for senior citizens on a 1-year fixed deposit?" },
  { title: "Payments & UPI", hint: "Limits, failures and refunds", question: "My UPI payment failed but money was debited. When will I get it back?" },
  { title: "Credit Cards", hint: "Fees and rewards", question: "What are the annual fee and cashback on the FinBase Neo credit card?" },
  { title: "Savings Account", hint: "Balance, interest and ATM", question: "Is there a minimum balance for the FinBase savings account?" },
  { title: "Personal Loans", hint: "EMI and foreclosure", question: "What is the foreclosure charge if I close my personal loan within 18 months?" },
  { title: "KYC & Security", hint: "Verification and fraud", question: "What documents do I need for Video KYC?" },
];

export default function SuggestedQuestions({ onSelect, disabled }) {
  return (
    <section className="welcome" aria-label="Suggested topics">
      <h1>How can we help you?</h1>
      <p>Ask questions about FinBase financial products and services. Every answer shows the policy document it came from.</p>
      <div className="category-grid">
        {CATEGORIES.map((c) => (
          <button key={c.title} type="button" className="category-card" disabled={disabled} onClick={() => onSelect(c.question)}>
            <span className="category-title">{c.title}</span>
            <span className="category-hint">{c.hint}</span>
            <span className="category-question">“{c.question}”</span>
          </button>
        ))}
      </div>
    </section>
  );
}
