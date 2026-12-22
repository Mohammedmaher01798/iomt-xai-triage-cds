import React, { useState, useEffect, useRef } from 'react';
import Screen1Login from './components/Screen1Login';
import Screen2Dashboard from './components/Screen2Dashboard';
import Screen3LlmReport from './components/Screen3LlmReport';
import Screen4Evaluation from './components/Screen4Evaluation';

/**
 * The frontend only FETCHES and RENDERS.
 * Every patient object (triage status, risk, TreeSHAP, report text, targets, chat answers)
 * is computed by the FastAPI backend (medtriage-backend/report_engine.py + ml_model.py).
 */
const API_BASE = 'http://127.0.0.1:8000/api';

/** Error with the HTTP status (0 = network failure) and a readable message from the backend. */
export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// FastAPI 422 details are a list of {loc, msg}; turn them into one readable line.
function readableDetail(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const field = (d.loc || []).filter((p) => p !== 'body').join('.');
        const msg = String(d.msg || '').replace(/^Value error, /, '');
        return field ? `${field}: ${msg}` : msg;
      })
      .join(' • ');
  }
  return JSON.stringify(detail);
}

async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    });
  } catch {
    throw new ApiError(0, 'Backend unreachable');
  }
  if (!res.ok) {
    let detail = '';
    try {
      detail = readableDetail((await res.json()).detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail || `API ${path} failed (${res.status})`);
  }
  return res.json();
}

// Only a network failure or a server error means the backend is offline;
// 4xx (e.g. 422 validation) is the user's input and is shown on the screen instead.
const isOfflineError = (err) => !(err instanceof ApiError) || err.status === 0 || err.status >= 500;

// Async LLM executive summaries: poll /patients/{id}/summary until the LLM text arrives (or give up).
const SUMMARY_POLL_MS = 4000;
const SUMMARY_POLL_MAX_TRIES = 15; // ~60 s per patient and vitals state
const UNVERIFIED_ACTOR = 'Unidentified user';
const vitalsKey = (v = {}) => ['sbp', 'dbp', 'hr', 'spo2', 'temp'].map((k) => Number(v[k])).join('|');
const summaryPending = (p) =>
  Boolean(p.llmEnabled) && !String(p.llmReport?.summarySource || '').startsWith('llm:');

export default function App() {
  const [currentScreen, setCurrentScreen] = useState('login'); // 'login' | 'dashboard' | 'report' | 'evaluation'
  const [patients, setPatients] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [backendState, setBackendState] = useState('loading'); // 'loading' | 'online' | 'offline'
  // Signed-in account from /auth/login (the backend checks the password). Used as the actor in sign-offs and
  // the audit trail, where it stays marked as unverified: the API has no session tokens.
  const [doctor, setDoctor] = useState(null);
  const actorName = doctor?.name || UNVERIFIED_ACTOR;
  const vitalsSeq = useRef({}); // latest PUT per patient, to ignore stale responses
  const pollTries = useRef({}); // `${id}|${vitals}` -> number of summary polls already made
  const [pollTick, setPollTick] = useState(0);

  const markOfflineIfNeeded = (err) => {
    if (isOfflineError(err)) setBackendState('offline');
  };

  const replacePatient = (updated) =>
    setPatients((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));

  const loadPatients = () => {
    setBackendState('loading');
    return api('/patients')
      .then((data) => {
        setPatients(data.patients || []);
        setBackendState('online');
      })
      .catch(() => setBackendState('offline'));
  };

  // Poll for LLM summaries that are still being generated in the background. Only the summary fields
  // are merged, and only if the vitals have not changed since the request was made.
  const pendingIds = patients
    .filter((p) => summaryPending(p) && (pollTries.current[`${p.id}|${vitalsKey(p.vitals)}`] || 0) < SUMMARY_POLL_MAX_TRIES)
    .map((p) => `${p.id}|${vitalsKey(p.vitals)}`)
    .join(',');

  useEffect(() => {
    if (backendState !== 'online' || !pendingIds) return undefined;
    const timer = setTimeout(() => {
      const polls = pendingIds.split(',').map((key) => {
        const id = key.split('|')[0];
        pollTries.current[key] = (pollTries.current[key] || 0) + 1;
        return api(`/patients/${id}/summary`)
          .then((s) => {
            setPatients((prev) =>
              prev.map((p) =>
                p.id === id && vitalsKey(p.vitals) === vitalsKey(s.vitals)
                  ? {
                      ...p,
                      llmReport: {
                        ...p.llmReport,
                        executiveSummary: s.executiveSummary,
                        summarySource: s.summarySource,
                        llmNote: s.llmNote || undefined,
                        summaryPolling: s.pending && pollTries.current[key] < SUMMARY_POLL_MAX_TRIES,
                      },
                    }
                  : p
              )
            );
          })
          .catch(() => {
            /* keep the template summary; the next poll (if any) retries */
          });
      });
      // next round (pendingIds shrinks as summaries arrive or a patient reaches the retry limit)
      Promise.allSettled(polls).then(() => setPollTick((t) => t + 1));
    }, SUMMARY_POLL_MS);
    return () => clearTimeout(timer);
  }, [pendingIds, backendState, pollTick]);

  const selectedPatient = patients.find((p) => p.id === selectedId) || null;

  const handleSelectPatient = (patient) => {
    setSelectedId(patient.id);
    setCurrentScreen('report');
  };

  // Explicit "Recalculate": backend validates, saves the vitals in MongoDB, re-runs XGBoost + SHAP + report.
  // Rejects with an ApiError so the screen can show 422 messages inline.
  const handleUpdateVitals = (id, vitals) => {
    const seq = (vitalsSeq.current[id] || 0) + 1;
    vitalsSeq.current[id] = seq;
    return api(`/patients/${id}/vitals`, {
      method: 'PUT',
      body: JSON.stringify({ ...vitals, updatedBy: actorName }),
    })
      .then((data) => {
        if (vitalsSeq.current[id] === seq) replacePatient(data.patient);
        return data.patient;
      })
      .catch((err) => {
        markOfflineIfNeeded(err);
        throw err;
      });
  };

  const handleResetVitals = (id) => {
    vitalsSeq.current[id] = (vitalsSeq.current[id] || 0) + 1;
    return api(`/patients/${id}/reset?resetBy=${encodeURIComponent(actorName)}`, { method: 'POST' })
      .then((data) => {
        replacePatient(data.patient);
        return data.patient;
      })
      .catch((err) => {
        markOfflineIfNeeded(err);
        throw err;
      });
  };

  const appendChat = (id, messages) =>
    setPatients((prev) =>
      prev.map((p) =>
        p.id === id ? { ...p, savedChat: [...(p.savedChat || []), ...messages] } : p
      )
    );

  // Sign-off + checked targets saved in MongoDB. The backend appends an audit entry for every save
  // (append-only); with logNote it also copies the note into the chat.
  const handleSaveSignoff = (id, signoff, logNote = false) => {
    const withActor = { ...signoff, signedBy: actorName };
    setPatients((prev) =>
      prev.map((p) => (p.id === id ? { ...p, signoff: { ...p.signoff, ...withActor } } : p))
    );
    return api(`/patients/${id}/signoff`, {
      method: 'PUT',
      body: JSON.stringify({ ...withActor, logNote }),
    })
      .then((data) => {
        if (data.messages?.length) appendChat(id, data.messages);
        if (data.auditEntry) {
          setPatients((prev) =>
            prev.map((p) =>
              p.id === id ? { ...p, auditTrail: [data.auditEntry, ...(p.auditTrail || [])] } : p
            )
          );
        }
      })
      .catch(markOfflineIfNeeded);
  };

  // Question -> backend router answers and stores both messages
  const handleAskQuestion = (id, question) =>
    api(`/patients/${id}/chat`, {
      method: 'POST',
      body: JSON.stringify({ question, author: actorName }),
    })
      .then((data) => appendChat(id, data.messages || []))
      .catch(markOfflineIfNeeded);

  return (
    <div className="min-h-screen bg-[#E2E8F0]/60 py-4 px-4 flex flex-col">
      {currentScreen === 'login' && (
        <Screen1Login
          apiBase={API_BASE}
          onSignIn={(doc) => {
            setDoctor(doc);
            setCurrentScreen('dashboard');
            loadPatients(); // patient data is requested only after a successful sign-in
          }}
        />
      )}

      {currentScreen === 'dashboard' && (
        <Screen2Dashboard
          patients={patients}
          doctor={doctor}
          backendState={backendState}
          onRetry={loadPatients}
          onSelectPatient={handleSelectPatient}
          onOpenEvaluation={() => setCurrentScreen('evaluation')}
          onSignOut={() => {
            setDoctor(null);
            setPatients([]);
            setCurrentScreen('login');
          }}
        />
      )}

      {currentScreen === 'evaluation' && (
        <Screen4Evaluation apiBase={API_BASE} onBack={() => setCurrentScreen('dashboard')} />
      )}

      {currentScreen === 'report' && selectedPatient && (
        <Screen3LlmReport
          patient={selectedPatient}
          actorName={actorName}
          originalVitals={selectedPatient.defaultVitals}
          onUpdateVitals={handleUpdateVitals}
          onResetVitals={handleResetVitals}
          onSaveSignoff={handleSaveSignoff}
          onAskQuestion={handleAskQuestion}
          onBack={() => setCurrentScreen('dashboard')}
        />
      )}
    </div>
  );
}
