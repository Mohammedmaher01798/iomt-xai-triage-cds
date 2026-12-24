import React, { useEffect, useRef, useState } from 'react';
import { Icon, T } from './Signals';

/** Questions about this patient. The backend answers (fixed answer or LLM) and stores both messages. */

const clean = (s = '') =>
  s
    .replace(/\*\*/g, '')
    .replace(/^\s*[*-]\s+/gm, '• ')
    .replace(/\$?\\geq?(?![a-zA-Z])\$?/g, '≥')
    .replace(/\$?\\leq?(?![a-zA-Z])\$?/g, '≤')
    .replace(/\$([^$\n]{1,24})\$/g, '$1')
    .replace(/\s*\[citation removed: not in verified store\]/g, '')
    .replace(/\b(P|p)atient anon-[0-9a-f]{10}\b/g, (_, p) => (p === 'P' ? 'The patient' : 'the patient'))
    .replace(/\banon-[0-9a-f]{10}\b/g, 'this patient');

const source = (m) => {
  if (m.sender !== 'ai') return m.author.split(' • ')[0];
  if (/^System/.test(m.author)) return 'System note';
  if (m.route?.llmFallback) return 'Fixed answer. The LLM did not reply.';
  return m.route && !m.route.deterministic && m.route.method !== 'exact' ? 'Written by the LLM' : 'Fixed answer from the model output and the limits';
};

export default function AskPanel({ patient, onAsk, lastOnly = false }) {
  const [q, setQ] = useState('');
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState('');
  const list = useRef(null);
  const chat = patient.savedChat || [];
  const lastQ = chat.map((m) => m.sender).lastIndexOf('doctor');
  const shown = lastOnly ? chat.slice(Math.max(0, lastQ)) : chat;

  useEffect(() => {
    const el = list.current;
    if (!el) return;
    // show the newest question at the top of the box, so a long answer is read from its first line
    const qs = el.querySelectorAll('.q');
    const last = qs[qs.length - 1];
    if (last) el.scrollTop = last.offsetTop - el.offsetTop - 8;
  }, [chat.length, busy, patient.id]);

  const ask = async (text) => {
    const question = text.trim();
    if (!question || busy) return;
    setBusy(question);
    setError('');
    try {
      await onAsk(patient.id, question);
      setQ('');
    } catch (e) {
      setError(`No answer: ${e.message}`);
    }
    setBusy(null);
  };

  const quick = [
    [`Why ${patient.v2.model.label}?`, 'Which features drive this prediction?'],
    ['BP limits', 'Is the blood pressure critical?'],
    ['Range match', 'How well do the AI-observed ranges align with the guidelines?'],
  ];

  return (
    <section className={`mt-panel mt-ask ${lastOnly ? 'compact' : ''}`} aria-label="Ask about this patient">
      <h2>Ask about this patient</h2>
      <div className="quick">
        {quick.map(([label, text]) => (
          <button type="button" key={label} disabled={Boolean(busy)} onClick={() => ask(text)}>
            {label}
          </button>
        ))}
      </div>
      {(shown.length > 0 || busy) && (
        <div className="talk" ref={list} aria-live="polite" tabIndex={0}>
          {shown.map((m, i) => (
            <div key={m.seq ?? i} className={m.sender === 'ai' ? 'a' : 'q'}>
              <p>
                <T>{clean(m.text)}</T>
              </p>
              <small>{source(m)}</small>
            </div>
          ))}
          {busy && (
            <div className="q">
              <p>{busy}</p>
              <small>Waiting for the answer…</small>
            </div>
          )}
        </div>
      )}
      {error && (
        <p className="mt-error" role="alert">
          {error}
        </p>
      )}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
      >
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Type a question" aria-label="Type a question" />
        <button type="submit" aria-label="Send" disabled={!q.trim() || Boolean(busy)}>
          <Icon name="send" />
        </button>
      </form>
    </section>
  );
}
