import React, { useState } from 'react';
import AskPanel from './AskPanel';
import { BriefLines, Icon, SensorLine, T, VITALS, VitalValue, age, briefSource, clock, groupIcon, isLive, useNow, vitalState, who } from './Signals';

export function PatientBar({ patient, back, onBack, children }) {
  return (
    <div className="mt-bar">
      <button type="button" className="mt-btn" onClick={onBack}>
        <Icon name="back" />
        {back}
      </button>
      <h1>{patient.name}</h1>
      <b>
        Bed {patient.v2.bed}, {patient.v2.ward}
      </b>
      <span className="soft">
        {who(patient)}, {patient.id} <span className="syn">{patient.scenarioId}</span>
      </span>
      {children}
    </div>
  );
}

function SensorCheck({ patient, now, onCheck }) {
  const [state, setState] = useState(null); // null | 'busy' | {at, ok}
  const check = async () => {
    setState('busy');
    try {
      const live = await onCheck(patient.id);
      setState({ at: Date.now(), live });
    } catch (e) {
      setState({ at: Date.now(), error: e.message });
    }
  };
  return (
    <section className="mt-panel mt-sensorcheck">
      <h2>
        <Icon name="nosig" size={24} />
        No signal for {age(patient.v2.sensor.lastReadingAt, now)}
      </h2>
      <p>The numbers above are the last known values, from {clock(patient.v2.sensor.lastReadingAt)}. They are not current.</p>
      <ol>
        <li>Look at the patient first.</li>
        <li>Check that the cuff, the finger probe and the temperature probe are in place.</li>
        <li>Check the cables and the power of the monitor.</li>
      </ol>
      <div className="line">
        <button type="button" className="mt-btn primary" disabled={state === 'busy'} onClick={check}>
          {state === 'busy' ? 'Checking…' : 'Check the signal again'}
        </button>
        <span role="status">
          {state && state !== 'busy' && (state.error ? `Could not check: ${state.error}` : `Checked at ${clock(state.at)}. Still no signal.`)}
        </span>
      </div>
    </section>
  );
}

export default function PatientPage({ patient, next, onBack, onOpen, onOpenReport, onAsk, onCheckSensor }) {
  const now = useNow();
  const v = patient.v2;
  const live = isLive(patient);
  const signed = v.signoff.decision;
  return (
    <>
      <PatientBar patient={patient} back="Patients" onBack={onBack}>
        <SensorLine patient={patient} now={now} />
        {next && (
          <button type="button" className="mt-next" onClick={() => onOpen(next)}>
            <Icon name={groupIcon(next.v2.group)} size={18} className={`g-${next.v2.group}`} />
            Next: {next.name}, Bed {next.v2.bed}
            <Icon name="next" className="blue" />
          </button>
        )}
      </PatientBar>
      <main className="mt-main two">
        <div className="mt-col">
          <div className="mt-vitals">
            {VITALS.map((x) => {
              const s = vitalState(patient, x.key);
              return (
                <div key={x.key} className={`mt-vital ${s.tone}`}>
                  <span className="top">
                    <span>
                      <T>{x.label}</T>
                    </span>
                    <span className="soft">{x.unit}</span>
                  </span>
                  <VitalValue patient={patient} vital={x} />
                  <span className="top">
                    <b>{s.words}</b>
                    {live && x.key === 'BP' && <span>MAP {patient.map}</span>}
                  </span>
                </div>
              );
            })}
          </div>

          <section className="mt-panel mt-two" aria-label="Guideline check and AI model">
            <div>
              <span className="soft">Guideline check</span>
              {live ? (
                <>
                  <span className={`level g-${{ Critical: 'act_now', Warning: 'check_soon', Normal: 'steady' }[v.guideline.label]}`}>
                    <Icon name={{ Critical: 'gcrit', Warning: 'gwarn', Normal: 'gnorm' }[v.guideline.label]} size={26} />
                    {v.guideline.label}
                  </span>
                  <span>
                    <T>{v.guideline.reason}</T>
                  </span>
                </>
              ) : (
                <span className="level soft">Not current</span>
              )}
            </div>
            {live && v.differs && (
              <div className="differ">
                <Icon name="ne" size={24} />
                <b>They differ</b>
              </div>
            )}
            <div className={live && v.differs ? '' : 'edge'}>
              <span className="soft">AI model</span>
              {live ? (
                <>
                  <span className={`level a-${v.model.label}`}>
                    <Icon name={{ Critical: 'acrit', Warning: 'awarn', Normal: 'anorm' }[v.model.label]} size={26} />
                    {v.model.label}
                  </span>
                  <span>
                    <T>{v.model.limits.short}</T>
                  </span>
                </>
              ) : (
                <span className="level soft">Not current</span>
              )}
            </div>
          </section>

          {live ? <AskPanel key={patient.id} patient={patient} onAsk={onAsk} /> : <SensorCheck key={patient.id} patient={patient} now={now} onCheck={onCheckSensor} />}
        </div>

        <section className="mt-panel mt-aireport" aria-label="AI report">
          <div className="title">
            <h2>AI report</h2>
            {live && (
              <b>
                <Icon name={signed ? 'check' : 'pencil'} size={18} className="soft" />
                {signed === 'approved' ? 'Approved' : signed === 'overridden' ? 'Overridden' : 'Not signed'}
              </b>
            )}
          </div>
          {live ? (
            <>
              <p className="soft">{briefSource(v.brief)}</p>
              <BriefLines brief={v.brief} big />
              <button type="button" className="mt-btn wide" onClick={onOpenReport}>
                Open full report
              </button>
            </>
          ) : (
            <p>There is no current report. It opens again when the sensor signal is back.</p>
          )}
        </section>
      </main>
    </>
  );
}
