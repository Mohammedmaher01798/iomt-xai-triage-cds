import React, { useEffect, useRef, useState } from 'react';
import { Icon, SignalChip, clock, isLive, useNow } from './Signals';

function useOutside(onLeave) {
  const ref = useRef(null);
  useEffect(() => {
    const f = (e) => ref.current && !ref.current.contains(e.target) && onLeave();
    document.addEventListener('mousedown', f);
    return () => document.removeEventListener('mousedown', f);
  });
  return ref;
}

function Search({ patients, onOpen }) {
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false); // small screens: the field opens from its icon
  const input = useRef(null);
  const close = () => {
    setQ('');
    setOpen(false);
  };
  const ref = useOutside(close);
  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);

  const text = q.trim().toLowerCase();
  const digits = text.replace(/^bed\s*/, '');
  const hits = text
    ? patients.filter(
        (p) => p.name.toLowerCase().includes(text) || (digits && p.v2.bed.replace(/^0/, '').startsWith(digits.replace(/^0/, ''))) || p.id.toLowerCase().includes(text)
      )
    : [];
  const go = (p) => {
    close();
    onOpen(p);
  };

  return (
    <div className={`mt-search ${open ? 'open' : ''}`} ref={ref}>
      <button type="button" className="mt-iconbtn" aria-label="Find a patient" onClick={() => setOpen(true)}>
        <Icon name="search" size={22} />
      </button>
      <form
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          if (hits[0]) go(hits[0]);
        }}
      >
        <Icon name="search" className="soft" />
        <input
          ref={input}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === 'Escape' && close()}
          placeholder="Find a patient by name or bed"
          aria-label="Find a patient by name or bed"
        />
      </form>
      {text && (
        <div className="mt-pop results">
          {hits.map((p) => (
            <button type="button" key={p.id} onClick={() => go(p)}>
              <b>{p.v2.bed}</b>
              <span>
                {p.name}
                <small>{p.v2.ward}</small>
              </span>
              <SignalChip source="guideline" level={p.v2.guideline.label} current={isLive(p)} />
            </button>
          ))}
          {!hits.length && <p>No patient found</p>}
        </div>
      )}
    </div>
  );
}

export default function TopBar({ patients, doctor, theme, onToggleTheme, onOpenPatient, onOpenEvaluation, onSignOut }) {
  const now = useNow();
  const [menu, setMenu] = useState(false);
  const ref = useOutside(() => setMenu(false));
  const night = theme === 'night';
  return (
    <header className="mt-top">
      <div className="mt-product">
        <b>MedTriage</b>
        <span className="soft">Simulated sensor feed</span>
      </div>
      <Search patients={patients} onOpen={onOpenPatient} />
      <button type="button" role="switch" aria-checked={night} aria-label="Night mode" className="mt-switch" onClick={onToggleTheme}>
        <Icon name="sun" size={18} />
        <Icon name="moon" size={18} />
        <span className="knob">
          <Icon name={night ? 'moon' : 'sun'} size={18} />
        </span>
      </button>
      <div className="mt-clock">
        <b>{clock(now)}</b>
        <span className="soft">{new Date(now).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }).replace(',', '')}</span>
      </div>
      <div className="mt-account" ref={ref}>
        <button type="button" aria-expanded={menu} onClick={() => setMenu((m) => !m)}>
          <span>
            <b>{doctor?.name || 'Unidentified user'}</b>
            <span className="soft">Demo account</span>
          </span>
          <Icon name="down" size={18} />
        </button>
        {menu && (
          <div className="mt-pop">
            <button type="button" onClick={onOpenEvaluation}>
              Evaluation results
            </button>
            <button type="button" onClick={onSignOut}>
              Sign out
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
