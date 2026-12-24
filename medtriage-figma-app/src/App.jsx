import React, { useState, useEffect, useRef } from 'react';
import Screen1Login from './components/Screen1Login';
import Screen4Evaluation from './components/Screen4Evaluation';
import TopBar from './components/v2/TopBar';
import PatientList from './components/v2/PatientList';
import PatientPage from './components/v2/PatientPage';
import FullReport from './components/v2/FullReport';
import useTheme from './components/v2/useTheme';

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

// 3-line LLM summaries are written in the background: poll /patients/{id}/brief while one is pending.
const BRIEF_POLL_MS = 4000;
const BRIEF_POLL_MAX_TRIES = 40; // the backend pauses 60 s after a refused LLM call, so allow for that
const FEED_POLL_MS = 10000;
const UNVERIFIED_ACTOR = 'Unidentified user';

export default function App() {
  const [currentScreen, setCurrentScreen] = useState('login'); // 'login' | 'list' | 'patient' | 'report' | 'evaluation'
  const [patients, setPatients] = useState([]); // grouped and ordered by the backend (guideline check)
  const [selectedId, setSelectedId] = useState(null);
  const [backendState, setBackendState] = useState('loading'); // 'loading' | 'online' | 'offline'
  // Signed-in account from /auth/login (the backend checks the password). Used as the actor in sign-offs and
  // the audit trail, where it stays marked as unverified: the API has no session tokens.
  const [doctor, setDoctor] = useState(null);
  const [theme, toggleTheme] = useTheme();
  const actorName = doctor?.name || UNVERIFIED_ACTOR;
  const pollTries = useRef({}); // `${id}|${readingKey}` -> number of summary polls already made
  const [pollTick, setPollTick] = useState(0);

  const markOfflineIfNeeded = (err) => {
    if (isOfflineError(err)) setBackendState('offline');
  };

  const replacePatient = (updated) =>
    setPatients((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));

  const loadPatients = () =>
    api('/patients?brief=true')
      .then((data) => {
        setPatients(data.patients || []);
        setBackendState('online');
        return data.patients || [];
      })
      .catch((err) => {
        setBackendState('offline');
        throw err;
      });
  const retry = () => loadPatients().catch(() => {});

  const triesKey = (p) => `${p.id}~${p.v2.readingKey}`;
  const pendingKeys = patients
    .filter((p) => p.v2.brief.pending && (pollTries.current[triesKey(p)] || 0) < BRIEF_POLL_MAX_TRIES)
    .map(triesKey)
    .join(',');

  useEffect(() => {
    if (backendState !== 'online' || !pendingKeys) return undefined;
    const timer = setTimeout(() => {
      const polls = pendingKeys.split(',').map((key) => {
        const id = key.split('~')[0];
        pollTries.current[key] = (pollTries.current[key] || 0) + 1;
        return api(`/patients/${id}/brief`).then((b) =>
          // only if the readings have not changed since the request was made
          setPatients((prev) =>
            prev.map((p) => (p.id === id && p.v2.readingKey === b.readingKey ? { ...p, v2: { ...p.v2, brief: b.brief } } : p))
          )
        );
      });
      Promise.allSettled(polls).then(() => setPollTick((t) => t + 1));
    }, BRIEF_POLL_MS);
    return () => clearTimeout(timer);
  }, [pendingKeys, backendState, pollTick]);

  // Simulated sensor feed: time of the last reading of every bed. New readings or a signal that
  // is lost or back change the groups, so the list is loaded again.
  const patientsRef = useRef(patients);
  patientsRef.current = patients;
  const readFeed = async () => {
    const { beds } = await api('/feed');
    const known = patientsRef.current;
    const changed = known.some(
      (p) => beds[p.id] && (beds[p.id].readingKey !== p.v2.readingKey || beds[p.id].sensor.status !== p.v2.sensor.status)
    );
    if (changed || backendState !== 'online') await loadPatients();
    else setPatients((prev) => prev.map((p) => (beds[p.id] ? { ...p, v2: { ...p.v2, sensor: beds[p.id].sensor } } : p)));
    return beds;
  };
  useEffect(() => {
    if (!doctor) return undefined;
    const timer = setInterval(() => readFeed().catch(markOfflineIfNeeded), FEED_POLL_MS);
    return () => clearInterval(timer);
  }, [doctor, backendState]);

  const at = patients.findIndex((p) => p.id === selectedId);
  const selected = patients[at] || null;

  const show = (screen) => {
    setCurrentScreen(screen);
    window.scrollTo(0, 0);
  };
  // A patient opens on the full report (the patient page when there is no sensor signal, see `screen` below)
  const openPatient = (p) => {
    setSelectedId(p.id);
    show('report');
  };

  const handleCheckSensor = (id) =>
    readFeed()
      .then((beds) => beds[id]?.sensor.status === 'live')
      .catch((err) => {
        markOfflineIfNeeded(err);
        throw err;
      });

  // Question -> backend router answers and stores both messages
  const handleAsk = (id, question) =>
    api(`/patients/${id}/chat`, { method: 'POST', body: JSON.stringify({ question, author: actorName }) })
      .then((data) =>
        setPatients((prev) =>
          prev.map((p) => (p.id === id ? { ...p, savedChat: [...(p.savedChat || []), ...(data.messages || [])] } : p))
        )
      )
      .catch((err) => {
        markOfflineIfNeeded(err);
        throw err;
      });

  // Answers and signatures are saved by the backend, which also enforces the approve lock and writes the log.
  const saveReport = (path, body) =>
    api(path, { method: 'PUT', body: JSON.stringify({ ...body, by: actorName }) })
      .then((data) => replacePatient(data.patient))
      .catch((err) => {
        markOfflineIfNeeded(err);
        if (err.status === 409) retry(); // the readings changed or the signal was lost: show the current state
        throw err;
      });
  const handleAnswer = (p, targetId, answer) =>
    saveReport(`/patients/${p.id}/targets/${targetId}`, { answer, readingKey: p.v2.readingKey });
  const handleSign = (p, decision, reason) =>
    saveReport(`/patients/${p.id}/decision`, { decision, reason, readingKey: p.v2.readingKey });

  if (currentScreen === 'login' || currentScreen === 'evaluation')
    return (
      <div className="min-h-screen bg-[#E2E8F0]/60 py-4 px-4 flex flex-col">
        {currentScreen === 'login' ? (
          <Screen1Login
            apiBase={API_BASE}
            onSignIn={(doc) => {
              setDoctor(doc);
              setBackendState('loading');
              show('list');
              retry(); // patient data is requested only after a successful sign-in
            }}
          />
        ) : (
          <Screen4Evaluation apiBase={API_BASE} onBack={() => show('list')} />
        )}
      </div>
    );

  // a report is only open while the signal is live; without one the patient page explains what to check
  const screen = !selected ? 'list' : currentScreen === 'report' && selected.v2.sensor.status !== 'live' ? 'patient' : currentScreen;

  return (
    <div className="mt" data-theme={theme}>
      <TopBar
        patients={patients}
        doctor={doctor}
        theme={theme}
        onToggleTheme={toggleTheme}
        onOpenPatient={openPatient}
        onOpenEvaluation={() => show('evaluation')}
        onSignOut={() => {
          setDoctor(null);
          setPatients([]);
          setSelectedId(null);
          show('login');
        }}
      />
      {backendState === 'offline' && (
        <div className="mt-offline" role="alert">
          No connection to the server. {patients.length ? 'These readings may be old.' : ''}
          <button type="button" className="mt-btn" onClick={retry}>
            Try again
          </button>
        </div>
      )}
      {screen === 'list' &&
        (patients.length ? (
          <PatientList patients={patients} onOpen={openPatient} />
        ) : (
          <main className="mt-main">{backendState === 'loading' ? 'Loading patients…' : 'No patients to show'}</main>
        ))}
      {screen === 'patient' && (
        <PatientPage
          patient={selected}
          next={patients[at + 1]}
          onBack={() => show('list')}
          onOpen={openPatient}
          onOpenReport={() => show('report')}
          onAsk={handleAsk}
          onCheckSensor={handleCheckSensor}
        />
      )}
      {screen === 'report' && (
        <FullReport
          key={selected.id}
          patient={selected}
          actorName={actorName}
          onBack={() => show('list')}
          onOpenPatientPage={() => show('patient')}
          onAsk={handleAsk}
          onAnswer={handleAnswer}
          onSign={handleSign}
        />
      )}
    </div>
  );
}
