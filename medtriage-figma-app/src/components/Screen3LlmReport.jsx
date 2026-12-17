import React, { useState, useEffect, useRef } from 'react';
import { HciTriageStatusBadge, VitalSignPill } from './HciPrimitives';
import ModelShapPanel from './ModelShapPanel';

// Same limits as the backend VitalsPayload (medtriage-backend/main.py). The backend stays the
// authority: these only give instant feedback, and a 422 from the API is still shown inline.
const VITAL_LIMITS = {
  sbp: { label: 'SBP', min: 40, max: 300 },
  dbp: { label: 'DBP', min: 20, max: 200 },
  hr: { label: 'HR', min: 20, max: 250 },
  spo2: { label: 'SpO2', min: 50, max: 100 },
  temp: { label: 'Temp', min: 30, max: 45 },
};

// Display-only cleanup of LLM text: render LaTeX comparison macros as symbols and hide the
// marker left by the backend citation filter (evidence.py still removes unverified citations).
const cleanLlmText = (s) =>
  typeof s !== 'string'
    ? s
    : s
        .replace(/\$?\\geq?(?![a-zA-Z])\$?/g, '≥')
        .replace(/\$?\\leq?(?![a-zA-Z])\$?/g, '≤')
        // short inline LaTeX the LLM sometimes writes, e.g. "$f(x)$" -> "f(x)" (display only)
        .replace(/\$([^$\n]{1,24})\$/g, '$1')
        .replace(/\s*\[citation removed: not in verified store\]/g, '')
        // the LLM only ever sees a pseudonym (anon-<hash>); don't echo it back to the clinician
        .replace(/\b(P|p)atient anon-[0-9a-f]{10}\b/g, (_, p) => (p === 'P' ? 'The patient' : 'the patient'))
        .replace(/\banon-[0-9a-f]{10}\b/g, 'this patient');

const toDraft = (v = {}) =>
  Object.fromEntries(Object.keys(VITAL_LIMITS).map((k) => [k, v[k] === undefined ? '' : String(v[k])]));

function validateVitals(draft) {
  const values = {};
  const errors = {};
  for (const [k, { min, max }] of Object.entries(VITAL_LIMITS)) {
    const raw = String(draft[k] ?? '').trim();
    const num = Number(raw);
    if (raw === '' || Number.isNaN(num)) errors[k] = 'Required';
    else if (num < min || num > max) errors[k] = `${min}–${max}`;
    else values[k] = num;
  }
  if (!errors.sbp && !errors.dbp && values.dbp >= values.sbp) {
    errors.dbp = 'Must be < SBP';
  }
  return { values, errors };
}

/**
 * Pure view: everything shown here comes from the backend patient object
 * (GET /api/patients, PUT /vitals, POST /chat). No triage math in React.
 */
// Readable labels for the append-only audit trail (medtriage-backend/main.py _audit)
const AUDIT_LABELS = {
  report_approved: 'Report approved',
  note_added: 'Note added',
  targets_checked: 'Targets checked/unchecked',
  signoff_saved: 'Sign-off saved',
  vitals_updated: 'Vitals updated',
  vitals_reset: 'Vitals reset to scenario default',
};

const fmtTime = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
};

const auditDetail = (e) => {
  const d = e.details || {};
  if (e.action === 'vitals_updated' || e.action === 'vitals_reset') {
    const v = (x = {}) => `${x.sbp}/${x.dbp} HR ${x.hr} SpO2 ${x.spo2} T ${x.temp}`;
    return `${v(d.from)} → ${v(d.to)} • model: ${d.modelLabel} (${d.modelRiskPct}%)`;
  }
  const parts = [`model at sign-off: ${d.modelLabel} (${d.modelRiskPct}%)`];
  if ((d.checkedTargets || []).length) parts.push(`targets: ${d.checkedTargets.map((t) => t.id).join(', ')}`);
  if (d.note) parts.push(`note: "${d.note}"`);
  return parts.join(' • ');
};

export default function Screen3LlmReport({
  patient,
  actorName = 'Unidentified user',
  originalVitals,
  onUpdateVitals,
  onResetVitals,
  onSaveSignoff,
  onAskQuestion,
  onBack,
}) {
  const report = patient.llmReport;

  const [targets, setTargets] = useState(report.stabilizationTargets);
  const [inputQuestion, setInputQuestion] = useState('');
  const [isAsking, setIsAsking] = useState(false);
  const [signOffState, setSignOffState] = useState(
    patient.signoff?.approved ? 'approved' : 'pending'
  );
  const [doctorNote, setDoctorNote] = useState(
    patient.signoff?.doctorNote || ''
  );

  // Live Interactive Vitals Simulator State (inputs only; results come from the backend).
  // Inputs are kept as text and sent only on "Recalculate", never on each keystroke.
  const [showSimulator, setShowSimulator] = useState(false);
  const [draftVitals, setDraftVitals] = useState(toDraft(patient.vitals));
  const [fieldErrors, setFieldErrors] = useState({});
  const [recalcState, setRecalcState] = useState('idle'); // 'idle' | 'saving' | 'done' | 'error'
  const [serverError, setServerError] = useState('');

  // Chat = backend's initial answer + messages stored in MongoDB
  const chatMessages = [...report.initialChat, ...(patient.savedChat || [])];

  // Keep the newest message in view inside the fixed-height chat card
  const chatListRef = useRef(null);
  useEffect(() => {
    const el = chatListRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [chatMessages.length, isAsking, patient.id]);

  // Reset local UI state only when another patient is opened
  useEffect(() => {
    setInputQuestion('');
    setSignOffState(patient.signoff?.approved ? 'approved' : 'pending');
    setDoctorNote(patient.signoff?.doctorNote || '');
    setDraftVitals(toDraft(patient.vitals));
    setFieldErrors({});
    setRecalcState('idle');
    setServerError('');
  }, [patient.id]);

  // New report from the backend -> new targets (checked state comes from the saved sign-off)
  useEffect(() => {
    setTargets(report.stabilizationTargets);
  }, [report.stabilizationTargets]);

  const handleVitalChange = (field, rawVal) => {
    setDraftVitals((prev) => ({ ...prev, [field]: rawVal }));
    setFieldErrors((prev) => ({ ...prev, [field]: undefined, dbp_sbp: undefined }));
    setServerError('');
    setRecalcState('idle');
  };

  const handleRecalculate = (e) => {
    if (e) e.preventDefault();
    const { values, errors } = validateVitals(draftVitals);
    setFieldErrors(errors);
    setServerError('');
    if (Object.keys(errors).length || !onUpdateVitals) {
      setRecalcState(Object.keys(errors).length ? 'error' : 'idle');
      return;
    }
    setRecalcState('saving');
    Promise.resolve(onUpdateVitals(patient.id, values))
      .then(() => setRecalcState('done'))
      .catch((err) => {
        setRecalcState('error');
        setServerError(
          err && err.status === 422
            ? `Rejected by the backend (422): ${err.message}`
            : err && err.status >= 400 && err.status < 500
            ? `Request failed (${err.status}): ${err.message}`
            : 'Backend unreachable. The values were not saved.'
        );
      });
  };

  const handleResetVitals = () => {
    if (originalVitals) setDraftVitals(toDraft(originalVitals));
    setFieldErrors({});
    setServerError('');
    setRecalcState('idle');
    if (onResetVitals) Promise.resolve(onResetVitals(patient.id)).catch(() => {});
  };

  const vitalInput = (field, label, width, step) => (
    <label className="flex flex-col text-[11px] text-[#CBD5E1]">
      <span>{label}</span>
      <input
        type="number"
        inputMode="decimal"
        step={step || 1}
        min={VITAL_LIMITS[field].min}
        max={VITAL_LIMITS[field].max}
        value={draftVitals[field]}
        onChange={(e) => handleVitalChange(field, e.target.value)}
        aria-invalid={Boolean(fieldErrors[field])}
        className={`mt-1 ${width} bg-[#1E293B] border rounded px-2 py-1 text-[13px] font-bold text-white focus:outline-none ${
          fieldErrors[field] ? 'border-[#F87171]' : 'border-[#475569] focus:border-[#38BDF8]'
        }`}
      />
      <span className="mt-0.5 min-h-[14px] text-[10px] text-[#FCA5A5]">{fieldErrors[field] || ''}</span>
    </label>
  );

  const toggleTarget = (id) => {
    setTargets((prev) => {
      const next = prev.map((t) =>
        t.id === id ? { ...t, checked: !t.checked } : t
      );
      if (onSaveSignoff) {
        onSaveSignoff(patient.id, {
          approved: signOffState === 'approved',
          doctorNote,
          checkedTargets: next.filter((t) => t.checked).map((t) => t.id),
          signedBy: actorName,
        });
      }
      return next;
    });
  };

  // Every question (chips, [?] buttons, free text) is answered by the backend
  const ask = (question) => {
    const q = (question || '').trim();
    if (!q || !onAskQuestion) return;
    setIsAsking(true);
    Promise.resolve(onAskQuestion(patient.id, q)).finally(() => setIsAsking(false));
  };

  const askPredefinedQuestion = (qText) => ask(qText);

  const handleSendCustomQuestion = (e) => {
    e.preventDefault();
    const q = inputQuestion.trim();
    if (!q) return;
    ask(q);
    setInputQuestion('');
  };

  const handleSaveDoctorOverride = () => {
    const note = doctorNote.trim();
    const checkedIds = targets.filter((t) => t.checked).map((t) => t.id);
    if (onSaveSignoff) {
      onSaveSignoff(
        patient.id,
        {
          approved: true,
          doctorNote: note,
          checkedTargets: checkedIds,
          signedBy: actorName,
        },
        Boolean(note) // backend logs the note + audit reply in the chat
      );
    }
    setSignOffState('approved');
  };

  const isCrit = patient.status === 'critical';

  return (
    <div
      className="bg-[#F8FAFC] border border-[#CBD5E1] flex flex-col overflow-clip rounded-[16px] w-full max-w-[1440px] mx-auto shadow-sm"
      data-node-id="18:49"
      data-name="Screen 3 — Patient Detail & LLM Clinical Report (HCI Compliant)"
    >
      {/* 1. Top Breadcrumb & Action Bar */}
      <header className="bg-white border-b border-[#E2E8F0] flex flex-wrap items-center justify-between px-[32px] py-[12px] min-h-[64px] gap-3">
        <div className="flex flex-wrap items-center gap-[14px]">
          <button
            type="button"
            onClick={onBack}
            className="bg-[#F1F5F9] hover:bg-[#E2E8F0] transition-colors border border-[#CBD5E1] px-[12px] py-[7px] rounded-[8px] font-semibold text-[12px] text-[#0F172A] cursor-pointer"
          >
            {'←  Back to Patients List'}
          </button>
          <span className="font-medium text-[13px] text-[#475569]">
            {`Patients  /  ${patient.bed}  /  ${patient.name} (#${patient.id} — ${patient.condition})`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-[10px]">
          <button
            type="button"
            onClick={() => setShowSimulator((s) => !s)}
            className={`px-[14px] py-[8px] rounded-[8px] font-semibold text-[12px] cursor-pointer transition-colors border ${
              showSimulator
                ? 'bg-[#0284C7] text-white border-[#0284C7]'
                : 'bg-[#F0F9FF] hover:bg-[#E0F2FE] text-[#0369A1] border-[#7DD3FC]'
            }`}
          >
            {showSimulator
              ? '✕ Hide Vitals Simulator'
              : '⚡ Simulate New Vitals (XGBoost backend)'}
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="bg-white hover:bg-[#F1F5F9] border border-[#CBD5E1] px-[14px] py-[8px] rounded-[8px] font-semibold text-[12px] text-[#0F172A] cursor-pointer"
          >
            ⬇ Export PDF Report
          </button>
          <button
            type="button"
            onClick={() =>
              alert(
                `SIMULATED ALERT (demo only): no message was sent to anyone.

In a deployment this would page the ICU rapid response team for ${patient.name} (${patient.bed}).`
              )
            }
            title="Simulation only: nothing is sent"
            className="bg-[#DC2626] hover:bg-[#B91C1C] px-[14px] py-[8px] rounded-[8px] font-semibold text-[12px] text-white cursor-pointer"
          >
            🚨 Trigger ICU Alert (Simulated)
          </button>
        </div>
      </header>

      {/* Optional Collapsible Live Vitals Simulator Strip (sent only on Recalculate) */}
      {showSimulator && (
        <form
          onSubmit={handleRecalculate}
          noValidate
          className="bg-[#0F172A] text-white px-[32px] py-[14px] border-b border-[#334155] flex flex-wrap items-center justify-between gap-4"
        >
          <div className="flex flex-col gap-0.5 max-w-[340px]">
            <span className="font-bold text-[13px] text-[#38BDF8]">
              ⚡ Live Vitals Simulator → FastAPI backend (XGBoost + TreeSHAP)
            </span>
            <span className="text-[11px] text-[#94A3B8]">
              Edit the vitals, then press Recalculate (or Enter). The backend validates and saves them
              in MongoDB, then recomputes MAP, status, risk, TreeSHAP and the report.
            </span>
          </div>

          <div className="flex flex-wrap items-start gap-3">
            {vitalInput('sbp', 'SBP (mmHg)', 'w-[78px]')}
            {vitalInput('dbp', 'DBP (mmHg)', 'w-[78px]')}

            <div className="flex flex-col text-[11px] text-[#94A3B8] bg-[#1E293B]/70 border border-[#334155] rounded px-2.5 py-1 mt-3">
              <span>Backend Derived</span>
              <span className="font-bold text-[12px] text-[#38BDF8]">
                MAP: {patient.map} | PP: {patient.pp}
              </span>
            </div>

            {vitalInput('hr', 'Heart Rate (bpm)', 'w-[84px]')}
            {vitalInput('spo2', 'SpO2 (%)', 'w-[72px]')}
            {vitalInput('temp', 'Temp (°C)', 'w-[76px]', 0.1)}

            <div className="flex flex-col gap-1.5 mt-4">
              <button
                type="submit"
                disabled={recalcState === 'saving'}
                className="bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-60 text-white text-[11px] font-semibold px-3 py-1.5 rounded cursor-pointer"
              >
                {recalcState === 'saving' ? 'Recalculating…' : '▶ Recalculate'}
              </button>
              <button
                type="button"
                onClick={handleResetVitals}
                className="bg-[#334155] hover:bg-[#475569] text-white text-[11px] font-semibold px-3 py-1.5 rounded cursor-pointer"
              >
                ↺ Reset Default
              </button>
            </div>
          </div>

          <div className="w-full min-h-[16px] text-[11px]" role="status" aria-live="polite">
            {serverError ? (
              <span className="text-[#FCA5A5] font-semibold">⚠ {serverError}</span>
            ) : recalcState === 'error' ? (
              <span className="text-[#FCA5A5] font-semibold">
                ⚠ Fix the highlighted values. Nothing was sent to the backend.
              </span>
            ) : recalcState === 'done' ? (
              <span className="text-[#6EE7B7] font-semibold">✓ Recalculated by the backend.</span>
            ) : null}
          </div>
        </form>
      )}

      {/* 2. Sticky Patient Summary & Live Vitals Banner */}
      <section
        style={{
          backgroundColor: isCrit ? '#FFF5F5' : '#FFFFFF',
          borderColor: isCrit ? '#FECACA' : '#E2E8F0',
        }}
        className="border-b flex flex-wrap items-center justify-between px-[32px] py-[18px] gap-4"
      >
        <div className="flex items-center gap-[16px]">
          <div
            style={{
              backgroundColor: isCrit
                ? '#B91C1C'
                : patient.status === 'moderate'
                ? '#B45309'
                : '#047857',
            }}
            className="w-[52px] h-[52px] rounded-full flex items-center justify-center shrink-0"
          >
            <span className="font-bold text-[18px] text-white">
              {patient.initials}
            </span>
          </div>

          <div className="flex flex-col gap-[6px]">
            <div className="flex flex-wrap items-center gap-[10px]">
              <h1 className="font-bold text-[20px] text-[#0F172A]">
                {patient.name}
              </h1>
              <HciTriageStatusBadge status={patient.status} />
              <div
                style={{
                  backgroundColor: isCrit
                    ? '#7F1D1D'
                    : patient.status === 'moderate'
                    ? '#92400E'
                    : '#065F46',
                }}
                className="px-[10px] py-[5px] rounded-[6px]"
              >
                <span className="font-bold text-[11px] text-white">
                  {patient.alertTag}
                </span>
              </div>
            </div>
            <p className="font-medium text-[12px] text-[#475569]">
              {patient.bannerSubMeta}
            </p>
          </div>
        </div>

        {/* 5 Live Vital Boxes */}
        <div className="flex flex-wrap items-center gap-[10px]">
          {patient.bannerVitals.map((v, idx) => (
            <VitalSignPill
              key={idx}
              vitalLabel={v.label}
              vitalValue={v.val}
            />
          ))}
        </div>
      </section>

      {/* 3. Two-Column Main Content Area */}
      <main className="grid grid-cols-1 lg:grid-cols-12 gap-[24px] px-[32px] py-[18px]">
        {/* LEFT COLUMN: Structured LLM Clinical Report (880px / 8 cols) */}
        <div className="lg:col-span-8 bg-white border-[1.5px] border-[#BAE6FD] rounded-[14px] px-[24px] py-[18px] flex flex-col gap-[14px]">
          {/* Report Header Banner */}
          <div className="bg-[#F0F9FF] border border-[#BAE6FD] rounded-[10px] px-[16px] py-[12px] flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-col gap-[3px]">
              <h2 className="font-bold text-[15px] text-[#0369A1]">
                ✨ AI Triage Decision-Support Report (XGBoost + TreeSHAP
                + Grounded LLM)
              </h2>
              <p className="font-normal text-[12px] text-[#475569]">
                Built from simulated IoMT telemetry, TreeSHAP attributions and a
                pre-verified guideline evidence store. Not a diagnosis.
              </p>
            </div>
            <div className="bg-[#0284C7] px-[12px] py-[6px] rounded-full shrink-0">
              <span className="font-bold text-[12px] text-white">
                {report.predictedRiskBadge}
              </span>
            </div>
          </div>

          {/* Section 1: Executive Clinical Summary + Verified Guideline Citation Badges */}
          <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-[10px] px-[16px] py-[12px] flex flex-col gap-[8px]">
            <h3 className="font-bold text-[12px] text-[#0F172A]">
              1. EXECUTIVE CLINICAL SUMMARY{' '}
              <span
                title={report.llmNote || ''}
                className="font-semibold text-[10px] text-[#0369A1] bg-[#E0F2FE] px-[6px] py-[2px] rounded-[4px]"
              >
                {report.summarySource?.startsWith('llm:')
                  ? `✨ Written by LLM (${report.summarySource.slice(4)})`
                  : !patient.llmEnabled
                  ? 'Template (LLM not connected)'
                  : report.summaryPolling === false
                  ? 'Template (LLM summary unavailable)'
                  : 'Template • LLM summary pending…'}
              </span>
            </h3>
            <p className="font-normal text-[13px] leading-[19px] text-[#1E293B]">
              {cleanLlmText(report.executiveSummary)}
            </p>
            <div className="flex flex-wrap items-center gap-[8px] pt-1">
              <span className="font-semibold text-[11px] text-[#475569]">
                Verified Evidence Citations:
              </span>
              {report.citationBadges.map((b, idx) => (
                <span
                  key={idx}
                  className="bg-[#E0F2FE] border border-[#7DD3FC] px-[10px] py-[4px] rounded-[6px] font-bold text-[11px] text-[#0369A1]"
                >
                  {b}
                </span>
              ))}
            </div>
            {report.references?.length > 0 && (
              <ul className="flex flex-col gap-[2px] pt-1">
                {report.references.map((r) => (
                  <li key={r.id} className="text-[10.5px] leading-[15px] text-[#475569]">
                    <span className="font-semibold text-[#0369A1]">{r.tag}</span>{' '}
                    {r.citation}{' '}
                    {r.url && (
                      <a href={r.url} target="_blank" rel="noreferrer" className="text-[#2563EB] underline">
                        {r.doi ? `doi:${r.doi}` : 'link'}
                      </a>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Section 2: Explainable AI / TreeSHAP Triggers + VC3 AI vs Guideline Range + [?] button */}
          <div className="flex flex-col gap-[8px]">
            <h3 className="font-bold text-[12px] text-[#B91C1C]">
              {`2. WHY DID THE MODEL PREDICT ${String(patient.ml?.label || 'THIS CLASS').toUpperCase()}? (TreeSHAP
              Attributions + AI vs. Guideline Range Alignment)`}
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-[12px]">
              {report.shapTriggers.map((trig) => (
                <div
                  key={trig.id}
                  className="bg-[#FEF2F2] border border-[#FECACA] rounded-[10px] px-[12px] py-[10px] flex flex-col gap-[6px]"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-bold text-[12px] text-[#991B1B]">
                      {trig.title}
                    </span>
                    <button
                      type="button"
                      title="Ask LLM Co-Pilot for Guideline Evidence"
                      onClick={() =>
                        askPredefinedQuestion(trig.evidenceQuestion)
                      }
                      className="bg-white hover:bg-[#FEE2E2] border border-[#FCA5A5] rounded-full px-[6px] py-[2px] font-bold text-[10px] text-[#B91C1C] cursor-pointer shrink-0"
                    >
                      ?
                    </button>
                  </div>

                  <span className="font-bold text-[13px] text-[#DC2626]">
                    {trig.metric}
                  </span>

                  {/* Visual TreeSHAP Contribution Progress Bar */}
                  <div className="bg-white border border-[#FCA5A5] rounded-[6px] px-[8px] py-[6px] flex flex-col gap-[4px]">
                    <span className="font-bold text-[11px] text-[#B91C1C]">
                      {trig.shapLabel}
                    </span>
                    <div className="w-full h-[6px] rounded-full bg-[#FEE2E2] overflow-hidden">
                      <div
                        style={{ width: `${trig.shapPct}%` }}
                        className={`h-full rounded-full ${
                          trig.impact > 0 ? 'bg-[#EA580C]' : 'bg-[#059669]'
                        }`}
                      />
                    </div>
                  </div>

                  {/* VC3: AI-Observed IQR (Blue) vs Guideline Range (Gold) Comparison Box */}
                  <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-[6px] px-[8px] py-[6px] flex flex-col gap-[3px]">
                    <span className="font-semibold text-[10px] text-[#0369A1]">
                      {`🟦 ${trig.aiRange}`}
                    </span>
                    <span className="font-semibold text-[10px] text-[#B45309]">
                      {`🟨 ${trig.guidelineRange}`}
                    </span>
                    <span className="font-bold text-[10px] text-[#334155]">
                      {trig.omega}
                    </span>
                    {(trig.aiRanges || []).map((r) => (
                      <span key={r.vital} className="font-normal text-[10px] text-[#475569]">
                        {r.q25 === null
                          ? `${r.vital}: no ${r.class} predictions in training set`
                          : `${r.vital} AI IQR [${r.q25}, ${r.q75}] ${r.unit} (n=${r.n}) • guideline ${r.guidelineIntervals
                              .map(([lo, hi]) => `[${lo}, ${hi}]`)
                              .join(' ∪ ') || '—'} • Ω = ${r.omega === null ? 'n/a' : r.omega.toFixed(2)}`}
                      </span>
                    ))}
                  </div>

                  <p className="font-normal text-[11px] leading-[15px] text-[#475569]">
                    {trig.explanation}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Section 2b: Real XGBoost + TreeSHAP explanation (backend /api/predict) */}
          <ModelShapPanel ml={patient.ml} />

          {/* Section 3 (VC4): rule-selected target templates, each re-scored by the model on hypothetical vitals */}
          <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-[10px] px-[16px] py-[12px] flex flex-col gap-[7px]">
            <h3 className="font-bold text-[12px] text-[#0F172A]">
              3. RULE-BASED CLINICAL ACTION TARGETS (Requires Physician Approval)
            </h3>
            <p className="font-normal text-[11px] leading-[15px] text-[#475569]">
              Targets come from fixed templates selected by guideline thresholds, not from the model or the
              LLM. Each badge is the model&apos;s risk for the step&apos;s <em>hypothetical</em> vitals, shown
              exactly as returned: an increase (amber ↑) stays visible. These are what-if evaluations, not
              predicted or guaranteed clinical improvements.
            </p>

            {targets.map((t) => (
              <div
                key={t.id}
                onClick={() => toggleTarget(t.id)}
                className="bg-white hover:bg-[#F8FAFC] border border-[#CBD5E1] rounded-[8px] px-[12px] py-[7px] flex flex-wrap sm:flex-nowrap items-center justify-between gap-[12px] cursor-pointer"
              >
                <div className="flex items-start gap-2.5 flex-1">
                  <input
                    type="checkbox"
                    checked={t.checked}
                    onChange={() => {}}
                    className="mt-1 w-4 h-4 accent-[#0284C7] rounded cursor-pointer shrink-0"
                  />
                  <span
                    className={`font-medium text-[11.5px] leading-[16px] ${
                      t.checked
                        ? 'line-through text-[#64748B]'
                        : 'text-[#0F172A]'
                    }`}
                  >
                    {t.text}
                  </span>
                </div>

                <span
                  title={
                    t.riskIsHypothetical
                      ? 'What-if: model risk for this step’s hypothetical vitals (rule-defined), not a predicted outcome'
                      : ''
                  }
                  className={`px-[10px] py-[4px] rounded-full font-bold text-[11px] shrink-0 border ${
                    t.badgeType === 'green'
                      ? 'bg-[#ECFDF5] text-[#047857] border-[#6EE7B7]'
                      : t.badgeType === 'amber'
                      ? 'bg-[#FFFBEB] text-[#B45309] border-[#FCD34D]'
                      : 'bg-[#F0F9FF] text-[#0369A1] border-[#BAE6FD]'
                  }`}
                >
                  {t.riskBadge}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT COLUMN: Interactive "Ask Clinical LLM" Chat & Doctor Verification (4 cols) */}
        {/* Sticky on large screens: stays in view while the report scrolls; capped at the viewport height */}
        <div className="lg:col-span-4 flex flex-col gap-[16px] lg:sticky lg:top-4 lg:self-start lg:max-h-[calc(100vh-2rem)]">
          {/* Card A: Ask Clinical LLM Assistant */}
          <div className="bg-white border border-[#E2E8F0] rounded-[14px] px-[20px] py-[18px] flex flex-col gap-[12px] flex-1 min-h-0">
            <h3 className="font-bold text-[15px] text-[#0F172A]">
              💬 Ask LLM Co-Pilot About This Patient
            </h3>
            <p className="font-normal text-[12px] leading-[17px] text-[#64748B]">
              Hybrid Query Router (MiniLM + Grounded LLM) constrained to
              telemetry, TreeSHAP &amp; AHA/ESC evidence.
            </p>

            {/* Quick Prompt Chips */}
            <div className="flex flex-wrap gap-[6px]">
              {report.quickPrompts.map((chip, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() =>
                    askPredefinedQuestion(chip.question)
                  }
                  className="bg-[#F0F9FF] hover:bg-[#E0F2FE] border border-[#BAE6FD] px-[10px] py-[5px] rounded-full font-semibold text-[11px] text-[#0284C7] cursor-pointer transition-colors"
                >
                  {chip.label}
                </button>
              ))}
            </div>

            {/* Conversation Stream */}
            <div
              ref={chatListRef}
              className="flex flex-col gap-[10px] flex-1 min-h-[120px] max-h-[340px] lg:max-h-none overflow-y-auto overscroll-contain pr-1"
            >
              {chatMessages.map((msg, idx) =>
                msg.sender === 'doctor' ? (
                  <div
                    key={idx}
                    className={`rounded-[10px] px-[14px] py-[10px] flex flex-col gap-1 ${
                      msg.generated ? 'bg-white border border-dashed border-[#CBD5E1]' : 'bg-[#F1F5F9]'
                    }`}
                  >
                    <span className="font-bold text-[11px] text-[#475569]">
                      {msg.author}
                    </span>
                    <p className="font-medium text-[12px] leading-[18px] text-[#0F172A]">
                      {msg.text}
                    </p>
                  </div>
                ) : (
                  <div
                    key={idx}
                    className="bg-[#F0F9FF] border border-[#BAE6FD] rounded-[10px] px-[14px] py-[12px] flex flex-col gap-[6px]"
                  >
                    <span className="font-bold text-[11px] text-[#0369A1]">
                      {msg.author}
                    </span>
                    <p className="font-normal text-[12px] leading-[18px] text-[#0F172A] whitespace-pre-line">
                      {cleanLlmText(msg.text)}
                    </p>
                  </div>
                )
              )}
              {isAsking && (
                <span className="text-[11px] italic text-[#64748B]">
                  ✨ Backend is answering…
                </span>
              )}
            </div>

            {/* Chat Input Box */}
            <form
              onSubmit={handleSendCustomQuestion}
              className="bg-[#F8FAFC] border border-[#CBD5E1] rounded-[8px] px-[12px] py-[10px] flex items-center justify-between gap-2 mt-auto"
            >
              <input
                type="text"
                value={inputQuestion}
                onChange={(e) => setInputQuestion(e.target.value)}
                placeholder="Ask about SHAP drivers, MAP ranges, or AHA/ESC guidelines..."
                className="bg-transparent text-[12px] text-[#0F172A] placeholder-[#64748B] w-full focus:outline-none"
              />
              <button
                type="submit"
                disabled={isAsking}
                className="font-bold text-[12px] text-[#0284C7] hover:text-[#0369A1] shrink-0 cursor-pointer disabled:opacity-50"
              >
                Send ↵
              </button>
            </form>
          </div>

          {/* Card B: Human-in-the-Loop Physician Verification Card */}
          <div className="bg-white border border-[#CBD5E1] rounded-[14px] px-[20px] py-[16px] flex flex-col gap-[10px] shrink-0">
            <h3 className="font-bold text-[13px] text-[#0F172A]">
              👨‍⚕️ Physician Human-in-the-Loop Verification (HCI Safety)
            </h3>
            <p className="font-normal text-[12px] leading-[17px] text-[#475569]">
              Staged stabilization targets are decision-support suggestions and
              require clinician sign-off.
            </p>

            {signOffState === 'approved' && (
              <div className="bg-[#ECFDF5] border border-[#6EE7B7] rounded-[8px] px-3 py-2 text-[12px] font-semibold text-[#047857]">
                {`✓ Approved & signed off by ${patient.signoff?.signedBy || actorName}`}
                {patient.signoff?.updated_at ? ` • ${fmtTime(patient.signoff.updated_at)}` : ''}
                {doctorNote ? ` — Note: "${doctorNote}"` : ''}
              </div>
            )}

            {signOffState === 'editing' && (
              <div className="flex flex-col gap-2">
                <textarea
                  rows={2}
                  value={doctorNote}
                  onChange={(e) => setDoctorNote(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleSaveDoctorOverride();
                    }
                  }}
                  placeholder="Enter clinical override or physician verification notes (Press Enter or click Save)..."
                  className="border border-[#CBD5E1] rounded-[8px] p-2 text-[12px] text-[#0F172A] focus:outline-none focus:border-[#0284C7]"
                />
                <button
                  type="button"
                  onClick={handleSaveDoctorOverride}
                  className="bg-[#0284C7] hover:bg-[#0369A1] text-white font-semibold text-[12px] py-1.5 px-3 rounded-[8px] self-end cursor-pointer transition-colors"
                >
                  Save Note &amp; Send to Chat ↵
                </button>
              </div>
            )}

            <div className="flex items-center gap-[10px]">
              <button
                type="button"
                onClick={handleSaveDoctorOverride}
                className="flex-1 bg-[#047857] hover:bg-[#065F46] transition-colors px-[14px] py-[12px] rounded-[8px] font-bold text-[12px] text-white cursor-pointer"
              >
                ✓ Approve &amp; Sign-Off Report
              </button>
              <button
                type="button"
                onClick={() =>
                  setSignOffState(
                    signOffState === 'editing' ? 'pending' : 'editing'
                  )
                }
                className="bg-[#F1F5F9] hover:bg-[#E2E8F0] transition-colors border border-[#CBD5E1] px-[14px] py-[12px] rounded-[8px] font-semibold text-[12px] text-[#0F172A] cursor-pointer"
              >
                ✎ Edit / Override
              </button>
            </div>

            {/* Append-only audit trail (backend audit_log): every sign-off, note and vitals change */}
            <details className="border-t border-[#E2E8F0] pt-2">
              <summary className="cursor-pointer text-[11.5px] font-semibold text-[#0F172A]">
                {`🗂 Audit trail (${(patient.auditTrail || []).length} latest entries, append-only)`}
              </summary>
              <p className="text-[10.5px] text-[#64748B] mt-1">
                Entries are only appended, never overwritten. Names are the signed-in demo account and are
                not verified (this prototype has no authentication).
              </p>
              <ul className="flex flex-col gap-1 mt-1 max-h-[160px] overflow-y-auto pr-1">
                {(patient.auditTrail || []).length === 0 && (
                  <li className="text-[11px] text-[#64748B]">No entries yet.</li>
                )}
                {(patient.auditTrail || []).map((e) => (
                  <li key={e.event_id} className="text-[10.5px] leading-[14px] text-[#334155]">
                    <span className="font-semibold">{AUDIT_LABELS[e.action] || e.action}</span>
                    {` • ${fmtTime(e.at)} • ${e.actor}${e.actorVerified ? '' : ' (unverified)'}`}
                    <br />
                    <span className="text-[#64748B]">{auditDetail(e)}</span>
                  </li>
                ))}
              </ul>
            </details>
          </div>
        </div>
      </main>
    </div>
  );
}
