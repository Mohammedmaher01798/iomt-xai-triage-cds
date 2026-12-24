import React, { useEffect, useState } from 'react';

/** Small shared parts: icons, the two signals, vital values, source tags, times. Colours come from index.css. */

const line = (d) => (
  <path d={d} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
);

const ICONS = {
  // severity: solid = guideline check, outline = AI model. Shape and word always go with the colour.
  gcrit: (
    <>
      <path d="M12 3.2 22 20.6H2Z" fill="currentColor" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
      <path d="M12 9v5.4" stroke="var(--mark-ink)" strokeWidth="2.4" strokeLinecap="round" />
      <circle cx="12" cy="17.7" r="1.4" fill="var(--mark-ink)" />
    </>
  ),
  gwarn: <rect x="4" y="4" width="16" height="16" rx="2" fill="currentColor" />,
  gnorm: <circle cx="12" cy="12" r="7" fill="currentColor" />,
  acrit: <path d="M12 4.2 21 20H3Z" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinejoin="round" />,
  awarn: <rect x="5" y="5" width="14" height="14" rx="1.5" fill="none" stroke="currentColor" strokeWidth="2.6" />,
  anorm: <circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" strokeWidth="2.6" />,
  hi: <path d="M12 5 21 19H3Z" fill="currentColor" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />,
  lo: <path d="M12 19 3 5H21Z" fill="currentColor" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />,
  w: <rect x="4.5" y="4.5" width="15" height="15" rx="2" fill="currentColor" />,
  ne: line('M5 9h14M5 15h14M17 5 7 19'),
  search: line('m21 21-4.34-4.34M19 11a8 8 0 1 1-16 0 8 8 0 0 1 16 0'),
  back: line('m12 19-7-7 7-7M19 12H5'),
  next: line('m9 18 6-6-6-6'),
  live: line('M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2'),
  nosig: line('m19 5 3-3M2 22l3-3M6.3 20.3a2.4 2.4 0 0 0 3.4 0L12 18l-6-6-2.3 2.3a2.4 2.4 0 0 0 0 3.4ZM7.5 13.5 10 11M10.5 16.5 13 14M12 6l6 6 2.3-2.3a2.4 2.4 0 0 0 0-3.4l-2.6-2.6a2.4 2.4 0 0 0-3.4 0Z'),
  check: line('M20 6 9 17l-5-5'),
  lock: line('M5 11h14a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2ZM7 11V7a5 5 0 0 1 10 0v4'),
  pencil: line('M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497zM15 5l4 4'),
  send: line('M10.03 15.76a3 3 0 0 0-1.8-1.8l-5.71-2.08a1 1 0 0 1 .1-1.8l17-7a1 1 0 0 1 1.3 1.3l-7 17a1 1 0 0 1-1.86-.04zM20.7 3.3 9.34 14.66'),
  moon: line('M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8Z'),
  sun: line('M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4'),
  down: line('m6 9 6 6 6-6'),
};

export function Icon({ name, size = 20, className = '' }) {
  return (
    <svg className={`mt-ic ${className}`} width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      {ICONS[name]}
    </svg>
  );
}

/** Text with a real subscript in SpO2. */
export function T({ children }) {
  const parts = String(children ?? '').split('SpO2');
  return parts.map((p, i) => (
    <React.Fragment key={i}>
      {i > 0 && (
        <>
          SpO<sub>2</sub>
        </>
      )}
      {p}
    </React.Fragment>
  ));
}

const LEVEL = { Critical: 'crit', Warning: 'warn', Normal: 'norm' };

/** One of the two signals. source: 'guideline' (solid) or 'ai' (outline). */
export function SignalChip({ source, level, current = true }) {
  if (!current) return <span className="mt-chip old">Not current</span>;
  const k = LEVEL[level];
  return (
    <span className={`mt-chip ${source} ${k}`}>
      <Icon name={`${source === 'ai' ? 'a' : 'g'}${k}`} size={18} />
      {level}
    </span>
  );
}

export function Differs({ children = 'Differs from guideline' }) {
  return (
    <span className="mt-differs">
      <Icon name="ne" size={16} />
      {children}
    </span>
  );
}

export const VITALS = [
  { key: 'BP', label: 'Blood pressure', unit: 'mmHg', value: (p) => `${p.vitals.sbp}/${p.vitals.dbp}` },
  { key: 'HR', label: 'Heart rate', unit: 'bpm', value: (p) => `${p.vitals.hr}` },
  { key: 'SpO2', label: 'Oxygen, SpO2', unit: '%', value: (p) => `${p.vitals.spo2}` },
  { key: 'Temp', label: 'Temperature', unit: '°C', value: (p) => Number(p.vitals.temp).toFixed(1) },
];

export const isLive = (p) => p.v2.sensor.status === 'live';

/** 'crit' | 'warn' | 'norm' | 'old', the mark beside the number, and the words for it. */
export function vitalState(p, key) {
  if (!isLive(p)) return { tone: 'old', mark: null, words: 'Last known value' };
  const { tier, direction } = p.v2.guideline.vitals[key];
  if (tier === 'normal') return { tone: 'norm', mark: null, words: 'Normal' };
  const side = direction === 'high' ? 'high' : 'low';
  return tier === 'critical'
    ? { tone: 'crit', mark: direction === 'high' ? 'hi' : 'lo', words: `Critical ${side}` }
    : { tone: 'warn', mark: 'w', words: `Warning, ${side}` };
}

export function VitalValue({ patient, vital, className = '' }) {
  const s = vitalState(patient, vital.key);
  return (
    <span className={`mt-val ${s.tone} ${className}`}>
      {s.mark && <Icon name={s.mark} className="mark" />}
      {vital.value(patient)}
      <span className="mt-sr">, {s.words}</span>
    </span>
  );
}

export const shortTag = (t) => t.replace(/^\[|\]$/g, '').replace(/\s*\(.*\)$/, '');

export function Tag({ children }) {
  return <span className="mt-tag">{shortTag(children)}</span>;
}

/** Re-renders every second so that "12 s ago" and the clock stay true. */
export function useNow() {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return now;
}

const span = (s) =>
  s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min` : s < 86400 ? `${Math.floor(s / 3600)} h` : `${Math.floor(s / 86400)} d`;
export const age = (iso, now) => span(Math.max(0, Math.floor((now - new Date(iso).getTime()) / 1000)));
export const clock = (t) => new Date(t).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });

export const who = (p) => `${p.age} ${p.gender[0]}`;

const BAND = {
  act_now: { icon: 'gcrit', title: 'Act now', text: 'Past a critical limit' },
  check_soon: { icon: 'gwarn', title: 'Check soon', text: 'Out of range, or no sensor signal' },
  steady: { icon: 'gnorm', title: 'Steady', text: 'Inside the normal range' },
};
export const groupIcon = (g) => BAND[g].icon;
export const GROUPS = Object.entries(BAND).map(([id, b]) => ({ id, ...b }));

export function SensorLine({ patient, now }) {
  const live = isLive(patient);
  return (
    <span className="mt-sensor">
      <Icon name={live ? 'live' : 'nosig'} className={live ? 'soft' : ''} />
      <b>{live ? 'Sensor live' : 'No signal'}</b>
      <span className="soft">
        {live ? `${age(patient.v2.sensor.lastReadingAt, now)} ago` : `for ${age(patient.v2.sensor.lastReadingAt, now)}`}
      </span>
    </span>
  );
}

/** Who wrote the 3 lines. Fixed wording is never presented as LLM text. */
export function briefSource(brief) {
  if (brief.source.startsWith('llm:')) return `Written by the LLM at ${clock(brief.writtenAt)} from these readings.`;
  return brief.pending
    ? 'Fixed wording, not from the LLM. The LLM is still writing.'
    : 'Fixed wording, not from the LLM.';
}

export function BriefLines({ brief, big = false }) {
  return (
    <dl className={`mt-brief ${big ? 'big' : ''}`} aria-live="polite">
      {brief.lines.map((l) => (
        <div key={l.label}>
          <dt>{l.label}</dt>
          <dd>
            <T>{l.text}</T>
            {l.tags.length > 0 && (
              <span className="mt-tags">
                {l.tags.map((t) => (
                  <Tag key={t}>{t}</Tag>
                ))}
              </span>
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}
