import React, { useState } from 'react';
import AskPanel from './AskPanel';
import { PatientBar } from './PatientPage';
import { BriefLines, Icon, T, Tag, VITALS, VitalValue, briefSource, clock, vitalState } from './Signals';

const signedNum = (x) => `${x < 0 ? '−' : '+'}${Math.abs(x).toFixed(2)}`;
const n = (x) => String(Math.round(x * 10) / 10);
const range = (r) => (r.q25 === null ? 'none seen' : n(r.q25) === n(r.q75) ? n(r.q25) : `${n(r.q25)} to ${n(r.q75)}`);
const bound = (s) => s.replace(/ (mmHg|bpm|°C|%)$/, '').replace('–', ' to ');
const list = (a) => (a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`);

function ShapTable({ shap, label }) {
  const max = Math.max(0.01, ...shap.rows.map((r) => Math.abs(r.shap)));
  return (
    <>
      <div className="mt-shapwrap">
        <table className="mt-shap">
          <thead>
            <tr>
              <th>Vital now</th>
              <th className="push">
                <span className="away">Away from {label}</span>
                <span className="toward">Toward {label}</span>
              </th>
              <th className="r">SHAP</th>
              <th>Level now</th>
              <th className="r">AI range for this level</th>
              <th className="r">Guideline range for this level</th>
              <th className="r">Ω</th>
            </tr>
          </thead>
          <tbody>
            {shap.rows.map((r) => {
              const tone = r.tier === 'critical' ? 'crit' : r.tier === 'warning' ? 'warn' : 'norm';
              const mark = r.tier === 'critical' ? (r.direction === 'high' ? 'hi' : 'lo') : r.tier === 'warning' ? 'w' : null;
              const w = (Math.abs(r.shap) / max) * 48;
              return (
                <tr key={r.key}>
                  <th scope="row">
                    <span className="nm">{r.name}</span>
                    <span className={`v ${tone}`}>
                      <span className="mk">{mark && <Icon name={mark} size={14} />}</span>
                      {r.key === 'temp' ? Number(r.value).toFixed(1) : r.value}
                    </span>
                  </th>
                  <td className="push">
                    <span className="bar">
                      <i className={r.shap < 0 ? 'away' : 'toward'} style={{ width: `${w}%`, left: r.shap < 0 ? `${50 - w}%` : '50%' }} />
                    </span>
                  </td>
                  <td className="r">
                    <b>{signedNum(r.shap)}</b>
                  </td>
                  <td>{r.level}</td>
                  <td className="r">
                    {r.ranges.map((x) => (
                      <div key={x.vital}>
                        {r.ranges.length > 1 && `${x.vital} `}
                        {range(x)}
                      </div>
                    ))}
                  </td>
                  <td className="r">
                    {r.ranges.map((x) => (
                      <div key={x.vital}>
                        {r.ranges.length > 1 && `${x.vital} `}
                        {bound(x.guideline)}
                      </div>
                    ))}
                  </td>
                  <td className="r">
                    <b>{r.omega === null ? 'n/a' : r.omega.toFixed(2)}</b>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-omega">
        <span>
          Average range match with the guideline, Ω
          <small>
            Average of {list(shap.meanOmegaOf)}, the readings with the highest SHAP values. 1 is a full match, 0 is none.
          </small>
        </span>
        <b>{shap.meanOmega === null ? 'n/a' : shap.meanOmega.toFixed(2)}</b>
      </div>
    </>
  );
}

const LOG = {
  report_approved: 'Approved the report',
  report_overridden: 'Overrode the report',
  note_added: 'Added a note',
  targets_checked: 'Changed the checked targets',
  signoff_saved: 'Saved the sign-off',
  vitals_updated: 'Changed the readings',
  vitals_reset: 'Reset the readings',
};
const logText = (e) => {
  if (e.action !== 'target_answered') return `${LOG[e.action] || e.action}${e.details?.note ? `: ${e.details.note}` : ''}`;
  return `${e.details.target.title}: ${e.details.answer === 'agree' ? 'Agree' : 'Not suitable'}${e.details.reopenedReport ? '. The report is open again.' : ''}`;
};

function Decision({ patient, actorName, onSign, busy, error }) {
  const [reason, setReason] = useState(null); // null = closed
  const [log, setLog] = useState(false);
  const s = patient.v2.signoff;
  const left = s.total - s.answered;
  const status = s.decision === 'approved' ? 'Approved' : s.decision === 'overridden' ? 'Overridden' : 'Not signed';
  return (
    <section className="mt-panel mt-decision" aria-label="Your decision">
      <div className="title">
        <h2>Your decision</h2>
        <b>{status}</b>
      </div>
      {patient.v2.differs && !s.decision && (
        <p className="mt-note">
          <Icon name="ne" size={22} />
          The AI model and the guideline check differ. Check the patient before you sign.
        </p>
      )}
      {!s.decision && <p>Urgent care does not wait for this signature.</p>}
      <div>
        <div className="title">
          <span>Targets answered</span>
          <b>
            {s.answered} of {s.total}
          </b>
        </div>
        <div className="mt-progress" aria-hidden="true">
          <i style={{ width: `${(100 * s.answered) / s.total}%` }} />
        </div>
      </div>
      {s.decision ? (
        <div className="mt-signed">
          <Icon name="check" size={22} />
          <span>
            <b>
              {status} by {s.signedBy}, {clock(s.signedAt)}
            </b>
            {s.reason && <span>Reason: {s.reason}</span>}
            <span className="soft">Changing an answer opens the report again.</span>
          </span>
        </div>
      ) : (
        <>
          <button type="button" className="mt-btn primary wide" disabled={left > 0 || busy} onClick={() => onSign('approved')}>
            <Icon name={left > 0 ? 'lock' : 'check'} size={18} />
            Approve report
          </button>
          {left > 0 && (
            <p className="soft">
              Opens after you answer {s.answered ? 'the other ' : 'the '}
              {left === 1 ? 'target' : `${left} targets`}
            </p>
          )}
          {reason === null ? (
            <button type="button" className="mt-btn wide" onClick={() => setReason('')}>
              <Icon name="pencil" size={18} />
              Override with a reason
            </button>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                onSign('overridden', reason);
              }}
            >
              <label>
                Why do you not accept this report?
                <textarea autoFocus rows={3} maxLength={2000} value={reason} onChange={(e) => setReason(e.target.value)} />
              </label>
              <div className="pair">
                <button type="button" className="mt-btn" onClick={() => setReason(null)}>
                  Cancel
                </button>
                <button type="submit" className="mt-btn primary" disabled={!reason.trim() || busy}>
                  Save override
                </button>
              </div>
            </form>
          )}
        </>
      )}
      {s.earlierSignature && !s.decision && <p className="soft">An earlier signature does not cover this report. It is still in the log.</p>}
      {error && (
        <p className="mt-error" role="alert">
          {error}
        </p>
      )}
      <div className="title">
        <span className="soft">Signs as {actorName}</span>
        <button type="button" className="mt-link" aria-expanded={log} onClick={() => setLog((x) => !x)}>
          {log ? 'Hide log' : 'See log'}
        </button>
      </div>
      {log && (
        <ol className="mt-log">
          {(patient.auditTrail || []).map((e) => (
            <li key={e.event_id}>
              <span>{logText(e)}</span>
              <small>
                {e.actor}, {new Date(e.at).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}
              </small>
            </li>
          ))}
          {!(patient.auditTrail || []).length && <li>Nothing yet</li>}
        </ol>
      )}
    </section>
  );
}

/** Sources of the summary tags and of the limits behind the guideline check, from the verified evidence store. */
function sourcesOf(patient) {
  const used = new Map();
  const wanted = new Set(patient.v2.brief.lines.flatMap((l) => l.tags));
  const add = (tag, citation, url) => {
    const t = tag.replace(/^\[|\]$/g, '');
    if (!used.has(t)) used.set(t, { tag: t, citation, url });
  };
  patient.llmReport.references.forEach((r) => add(r.tag, r.citation, r.url));
  patient.llmReport.shapTriggers.flatMap((t) => t.evidence || []).forEach((e) => {
    if (e.url && wanted.has(e.tag.replace(/^\[|\]$/g, ''))) add(e.tag, e.citation, e.url);
  });
  return [...used.values()];
}
const publisher = (c) => {
  const m = c.match(/^([^.,]+)([.,])/);
  return m ? m[1] + (m[2] === ',' ? ' et al.' : '') : c;
};

export default function FullReport({ patient, actorName, onBack, onOpenPatientPage, onAsk, onAnswer, onSign }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const v = patient.v2;
  const run = async (job) => {
    setBusy(true);
    setError('');
    try {
      await job();
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  };

  return (
    <>
      <PatientBar patient={patient} back="Patients" onBack={onBack}>
        <div className="mt-mini">
          {VITALS.map((x) => (
            <span key={x.key} className={vitalState(patient, x.key).tone}>
              <span>
                <T>{x.key}</T>
              </span>
              <VitalValue patient={patient} vital={x} />
            </span>
          ))}
        </div>
      </PatientBar>
      <main className="mt-main two report">
        <div className="mt-col">
          <div className="mt-reporttitle">
            <h2>AI report</h2>
            <span className="soft">{briefSource(v.brief)} Not a diagnosis.</span>
            <button type="button" className="mt-btn" onClick={onOpenPatientPage}>
              Patient page
            </button>
          </div>
          <section className="mt-panel mt-sec">
            <h3>
              <i>1</i> Summary
            </h3>
            <BriefLines brief={v.brief} />
          </section>
          <section className="mt-panel mt-sec">
            <h3>
              <i>2</i> Why the AI model says {v.model.label}
              <span className="soft">{Math.round(v.model.confidence * 100)}% confident</span>
            </h3>
            <ShapTable shap={v.shap} label={v.model.label} />
            <p className="mt-note">
              <Icon name="gwarn" size={18} />
              <span>
                Limits of this answer: <T>{v.model.limits.long}</T>
              </span>
            </p>
          </section>
          <section className="mt-panel mt-sec">
            <h3>
              <i>3</i> Targets to review
              <span className="soft">From fixed guideline rules, not from the LLM</span>
            </h3>
            {v.targets.map((t) => (
              <div className="mt-target" key={t.id} role="group" aria-label={t.title}>
                <span>
                  <b>{t.title}</b>
                  <span>
                    <T>{t.text}</T>
                  </span>
                  {t.riskBefore !== null && t.riskBefore !== t.riskAfter && (
                    <span className="soft">
                      What-if AI risk {t.riskBefore}% to {t.riskAfter}%
                    </span>
                  )}
                </span>
                {[
                  ['agree', 'Agree'],
                  ['not_suitable', 'Not suitable'],
                ].map(([id, label]) => (
                  <button
                    type="button"
                    key={id}
                    aria-pressed={v.signoff.answers[t.id] === id}
                    disabled={busy}
                    onClick={() => run(() => onAnswer(patient, t.id, id))}
                  >
                    {v.signoff.answers[t.id] === id && <Icon name="check" size={18} />}
                    {label}
                  </button>
                ))}
              </div>
            ))}
          </section>
        </div>
        <div className="mt-col">
          <Decision patient={patient} actorName={actorName} busy={busy} error={error} onSign={(d, reason = '') => run(() => onSign(patient, d, reason))} />
          <AskPanel patient={patient} onAsk={onAsk} lastOnly />
          <section className="mt-panel mt-sources">
            <h2>Sources</h2>
            {sourcesOf(patient).map((s) => (
              <p key={s.tag}>
                <Tag>{s.tag}</Tag>
                <a href={s.url} target="_blank" rel="noreferrer" title={s.citation}>
                  {publisher(s.citation)}
                </a>
              </p>
            ))}
            {!sourcesOf(patient).length && <p>Limits set by the study team (Table 2)</p>}
          </section>
        </div>
      </main>
    </>
  );
}
