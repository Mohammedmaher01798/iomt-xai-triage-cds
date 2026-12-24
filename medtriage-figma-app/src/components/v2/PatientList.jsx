import React from 'react';
import { Differs, GROUPS, Icon, SignalChip, T, VITALS, VitalValue, age, isLive, useNow, vitalState, who } from './Signals';

/** The list is grouped and ordered by the backend from the guideline check. The AI model is a separate signal. */

const action = (p) => (!isLive(p) ? 'Check sensor' : p.v2.group === 'act_now' ? 'Open patient' : 'Review');

function Band({ group, count }) {
  return (
    <div className={`mt-band ${group.id}`}>
      <Icon name={group.icon} size={18} />
      <h2>
        {group.title} <span>{count}</span>
      </h2>
      <span className="why">{group.text}</span>
    </div>
  );
}

function Reading({ p, now }) {
  const t = age(p.v2.sensor.lastReadingAt, now);
  return isLive(p) ? (
    <span className="soft">{t} ago</span>
  ) : (
    <span>
      <b>No signal</b>
      <br />
      <span className="soft">for {t}</span>
    </span>
  );
}

function Row({ p, now, onOpen }) {
  const live = isLive(p);
  const v = p.v2;
  const steady = v.group === 'steady';
  return (
    <div className={`mt-row ${v.group}`} onClick={() => onOpen(p)}>
      <span className="bed">{v.bed}</span>
      <span className="pt">
        <b>{p.name}</b>
        <span className="soft">
          {v.ward}, {who(p)} <span className="syn">{p.scenarioId}</span>
        </span>
      </span>
      <span>
        <SignalChip source="guideline" level={v.guideline.label} current={live} />
      </span>
      <span className="both">
        <SignalChip source="ai" level={v.model.label} current={live} />
        {live && v.differs && <Differs />}
      </span>
      {VITALS.map((x) => (
        <span className="num" key={x.key}>
          <VitalValue patient={p} vital={x} />
        </span>
      ))}
      <span className="reading">
        <Reading p={p} now={now} />
      </span>
      <span className="do">
        {steady ? (
          <button type="button" className="mt-iconbtn plain" aria-label={`Open ${p.name}`}>
            <Icon name="next" />
          </button>
        ) : (
          <button type="button" className={`mt-btn ${v.group === 'act_now' ? 'primary' : ''}`} aria-label={`${action(p)}: ${p.name}`}>
            {action(p)}
          </button>
        )}
      </span>
    </div>
  );
}

function Card({ p, now, onOpen }) {
  const live = isLive(p);
  const v = p.v2;
  if (v.group === 'act_now')
    return (
      <div className="mt-card urgent">
        <div className="who">
          <span className="bed">{v.bed}</span>
          <span className="pt">
            <b>{p.name}</b>
            <span className="soft">
              {v.ward}, {who(p)}
            </span>
          </span>
          <span className="right">
            <Reading p={p} now={now} />
            <br />
            <span className="syn">{p.scenarioId}</span>
          </span>
        </div>
        <div className="signals">
          <span className="soft">Guideline</span>
          <SignalChip source="guideline" level={v.guideline.label} current={live} />
          <span className="soft second">AI model</span>
          <SignalChip source="ai" level={v.model.label} current={live} />
          {live && v.differs && <Differs />}
        </div>
        <div className="tiles">
          {VITALS.map((x) => (
            <div key={x.key} className={`tile ${vitalState(p, x.key).tone}`}>
              <span>
                <T>{x.key}</T>
              </span>
              <VitalValue patient={p} vital={x} />
            </div>
          ))}
        </div>
        <button type="button" className="mt-btn primary tall" onClick={() => onOpen(p)}>
          {action(p)}
        </button>
      </div>
    );
  if (v.group === 'check_soon') {
    const out = VITALS.filter((x) => live && vitalState(p, x.key).tone !== 'norm');
    return (
      <div className="mt-card soon">
        <span className="bed">{v.bed}</span>
        <span className="pt">
          <b>{p.name}</b>
          <span className="soft">{v.ward}</span>
          <span className="syn">{p.scenarioId}</span>
        </span>
        <span className="out">
          {!live && (
            <>
              <Icon name="nosig" />
              <b>No signal for {age(v.sensor.lastReadingAt, now)}</b>
            </>
          )}
          {out.map((x) => (
            <span key={x.key}>
              <span className="soft">
                <T>{x.key}</T>
              </span>
              <VitalValue patient={p} vital={x} />
            </span>
          ))}
          {live && v.differs && (
            <span>
              <span className="soft">AI</span>
              <SignalChip source="ai" level={v.model.label} />
              <span className="mt-sr">Differs from guideline</span>
            </span>
          )}
        </span>
        <button type="button" className="mt-btn" onClick={() => onOpen(p)}>
          {action(p)}
        </button>
      </div>
    );
  }
  return (
    <button type="button" className="mt-card steady" onClick={() => onOpen(p)}>
      <span className="bed">{v.bed}</span>
      <b>{p.name}</b>
      <span className="soft">All four vitals normal</span>
      {v.differs ? <SignalChip source="ai" level={v.model.label} /> : <span className="syn">{p.scenarioId}</span>}
      <Icon name="next" className="blue" />
    </button>
  );
}

export default function PatientList({ patients, onOpen }) {
  const now = useNow();
  const groups = GROUPS.map((g) => ({ ...g, items: patients.filter((p) => p.v2.group === g.id) })).filter((g) => g.items.length);
  const live = patients.filter(isLive).length;
  return (
    <main className="mt-main list">
      <div className="mt-controls">
        <h1>
          Patients <span>{patients.length}</span>
        </h1>
        <span className="mt-sensor">
          <Icon name="live" className="soft" />
          {live} of {patients.length} sensors live
        </span>
        <span className="soft">Most urgent first</span>
      </div>
      <div className="mt-panel mt-table">
        <div className="mt-row head">
          <span>Bed</span>
          <span>Patient</span>
          <span>Guideline check</span>
          <span>AI model</span>
          {VITALS.map((x) => (
            <span className="num" key={x.key}>
              <T>{x.key}</T>
            </span>
          ))}
          <span className="reading">Reading</span>
          <span>What to do</span>
        </div>
        {groups.map((g) => (
          <section key={g.id} aria-label={g.title}>
            <Band group={g} count={g.items.length} />
            {g.items.map((p) => (
              <Row key={p.id} p={p} now={now} onOpen={onOpen} />
            ))}
          </section>
        ))}
      </div>
      <div className="mt-panel mt-cards">
        {groups.map((g) => (
          <section key={g.id} aria-label={g.title}>
            <Band group={g} count={g.items.length} />
            {g.items.map((p) => (
              <Card key={p.id} p={p} now={now} onOpen={onOpen} />
            ))}
          </section>
        ))}
      </div>
    </main>
  );
}
