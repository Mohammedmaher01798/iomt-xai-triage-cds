import React, { useState } from 'react';
import navLogo from '../assets/nav-logo.svg';
import THRESHOLDS from '../../../config/thresholds.json';
import { HciTriageStatusBadge, VitalSignPill } from './HciPrimitives';

export default function Screen2Dashboard({
  patients,
  doctor = null,
  backendState = 'online',
  onRetry,
  onSelectPatient,
  onOpenEvaluation,
  onSignOut,
}) {
  const [activeFilter, setActiveFilter] = useState('all');
  const modelConnected = backendState === 'online';

  const totalCount = patients.length;
  const criticalCount = patients.filter((p) => p.status === 'critical').length;
  const moderateCount = patients.filter((p) => p.status === 'moderate').length;
  const stableCount = patients.filter((p) => p.status === 'stable').length;
  // Real count of executive summaries written by the LLM (the rest show the template until polling fills them)
  const llmSummaryCount = patients.filter((p) =>
    String(p.llmReport?.summarySource || '').startsWith('llm:')
  ).length;

  const T = THRESHOLDS.vitals; // single source of truth: ../../../config/thresholds.json
  const fmtCount = (n) => `${n} ${n === 1 ? 'Patient' : 'Patients'}`;

  const kpiCards = [
    {
      id: 'critical',
      title: '▲ CRITICAL CASES (IMMEDIATE)',
      count: fmtCount(criticalCount),
      subtitle: `BP ≥ ${T.SBP.critical_high.value}/${T.DBP.critical_high.value} Crisis or MAP < ${T.MAP.critical_low.value} Shock`,
      bgHex: '#FEF2F2',
      borderHex: '#FCA5A5',
      accentHex: '#B91C1C',
    },
    {
      id: 'moderate',
      title: '■ MODERATE / WATCHLIST',
      count: fmtCount(moderateCount),
      subtitle: `Stage 2 Hypertension (SBP > ${T.SBP.normal.max} / MAP > ${T.MAP.normal.max})`,
      bgHex: '#FFFBEB',
      borderHex: '#FCD34D',
      accentHex: '#B45309',
    },
    {
      id: 'stable',
      title: '● STABLE / NON-CRITICAL',
      count: fmtCount(stableCount),
      subtitle: `Normal hemodynamics (MAP ${T.MAP.normal.min}–${T.MAP.normal.max} mmHg)`,
      bgHex: '#ECFDF5',
      borderHex: '#6EE7B7',
      accentHex: '#047857',
    },
    {
      id: 'llm',
      title: '✨ XAI + LLM CLINICAL REPORTS',
      count: `${llmSummaryCount} / ${totalCount} LLM summaries`,
      subtitle: 'Others show the template summary until the LLM text arrives',
      bgHex: '#F0F9FF',
      borderHex: '#BAE6FD',
      accentHex: '#0284C7',
    },
  ];

  const filteredPatients = [...patients]
    .sort((a, b) => b.riskPct - a.riskPct) // highest computed risk first
    .filter((p) => (activeFilter === 'all' ? true : p.status === activeFilter));

  const filterTabs = [
    {
      id: 'all',
      label: `All Patients (${totalCount})`,
      activeBg: '#0F172A',
      activeText: '#FFFFFF',
      bg: '#FFFFFF',
      text: '#0F172A',
      border: '#CBD5E1',
    },
    {
      id: 'critical',
      label: `▲ Critical Only (${criticalCount})`,
      activeBg: '#B91C1C',
      activeText: '#FFFFFF',
      bg: '#FEF2F2',
      text: '#B91C1C',
      border: '#FECACA',
    },
    {
      id: 'moderate',
      label: `■ Moderate (${moderateCount})`,
      activeBg: '#B45309',
      activeText: '#FFFFFF',
      bg: '#FFFBEB',
      text: '#B45309',
      border: '#FDE68A',
    },
    {
      id: 'stable',
      label: `● Stable (${stableCount})`,
      activeBg: '#047857',
      activeText: '#FFFFFF',
      bg: '#ECFDF5',
      text: '#047857',
      border: '#A7F3D0',
    },
  ];

  return (
    <div
      className="bg-[#F8FAFC] border border-[#CBD5E1] flex flex-col overflow-hidden rounded-[16px] w-full max-w-[1440px] mx-auto shadow-sm"
      data-node-id="10:49"
      data-name="Screen 2 — Patients Triage Dashboard (HCI Compliant)"
    >
      {/* 1. Top Clinical Navbar */}
      <header className="bg-white border-b border-[#E2E8F0] flex flex-wrap items-center justify-between px-[32px] py-[14px] min-h-[68px] gap-4">
        <div className="flex items-center gap-[24px]">
          <div className="flex items-center gap-[10px]">
            <img
              alt="MedTriage AI"
              className="w-[32px] h-[32px] shrink-0"
              src={navLogo}
            />
            <span className="font-bold text-[17px] text-[#0F172A]">
              MedTriage AI
            </span>
          </div>
        </div>

        {/* Right Shift Status & Doctor Info */}
        <div className="flex items-center gap-[16px]">
          <div
            title={
              modelConnected
                ? 'Triage status and risk come from the trained XGBoost model with TreeSHAP explanations (backend /api/predict).'
                : 'Backend not reachable: start it with  uvicorn main:app --reload'
            }
            className={`px-[12px] py-[6px] rounded-full border ${
              modelConnected
                ? 'bg-[#ECFDF5] border-[#A7F3D0]'
                : 'bg-[#FFFBEB] border-[#FDE68A]'
            }`}
          >
            <span
              className={`font-semibold text-[12px] ${
                modelConnected ? 'text-[#047857]' : 'text-[#B45309]'
              }`}
            >
              {modelConnected
                ? '● Backend + XGBoost/TreeSHAP: Online'
                : backendState === 'loading'
                ? '… Connecting to backend'
                : '○ Backend offline'}
            </span>
          </div>
          <div className="bg-[#E0F2FE] px-[12px] py-[6px] rounded-full">
            <span className="font-semibold text-[12px] text-[#0369A1]">
              ✨ Simulated IoMT • TreeSHAP + LLM (On-demand)
            </span>
          </div>
          <div className="flex flex-col gap-[1px]">
            <span className="font-bold text-[13px] text-[#0F172A]">
              {doctor?.name || 'Unidentified user'}
            </span>
            <span className="font-normal text-[11px] text-[#64748B]">
              {doctor?.department ? `${doctor.department} • Demo account` : 'Not signed in through the backend'}
            </span>
          </div>
          {onOpenEvaluation && (
            <button
              type="button"
              onClick={onOpenEvaluation}
              className="text-[12px] font-semibold text-[#3730A3] border border-[#A5B4FC] bg-[#EEF2FF] rounded-[8px] px-2.5 py-1.5 cursor-pointer hover:bg-[#E0E7FF]"
            >
              📊 Evaluation Results
            </button>
          )}
          <button
            type="button"
            onClick={onSignOut}
            className="text-[12px] font-semibold text-[#64748B] hover:text-[#0F172A] border border-[#E2E8F0] rounded-[8px] px-2.5 py-1.5 cursor-pointer"
          >
            Sign Out
          </button>
        </div>
      </header>

      {/* 2. Dashboard Main Content */}
      <main className="flex flex-col gap-[20px] px-[36px] py-[24px]">
        {backendState !== 'online' && (
          <div className="bg-[#FFFBEB] border border-[#FDE68A] rounded-[10px] px-[16px] py-[12px] flex flex-wrap items-center justify-between gap-3">
            <span className="text-[13px] text-[#78350F]">
              {backendState === 'loading'
                ? 'Loading patients from the backend…'
                : 'Cannot reach the backend at http://127.0.0.1:8000. All triage, SHAP and reports are computed there — start it with "uvicorn main:app --reload" in medtriage-backend.'}
            </span>
            {backendState === 'offline' && onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="bg-white border border-[#FCD34D] rounded-[8px] px-3 py-1.5 text-[12px] font-semibold text-[#B45309] cursor-pointer"
              >
                ↻ Retry
              </button>
            )}
          </div>
        )}
        {/* Header & Filter Pills Stacked */}
        <div className="flex flex-col items-start gap-3">
          <div className="flex flex-col gap-[4px]">
            <h1 className="font-bold text-[22px] text-[#0F172A]">
              My Assigned Patients — Hemodynamic &amp; Hypertensive Triage
              Overview
            </h1>
            <p className="font-normal text-[13px] text-[#475569]">
              Simulated IoMT vital streams prioritized by AI Critical Risk Score
              (Hypertensive Crisis ≥ {T.SBP.critical_high.value}/{T.DBP.critical_high.value} mmHg &amp; Hypoperfusion MAP &lt; {T.MAP.critical_low.value}
              mmHg).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-[8px]">
            {filterTabs.map((tab) => {
              const isActive = activeFilter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveFilter(tab.id)}
                  style={{
                    backgroundColor: isActive ? tab.activeBg : tab.bg,
                    color: isActive ? tab.activeText : tab.text,
                    borderColor: isActive ? tab.activeBg : tab.border,
                    borderWidth: isActive ? '2px' : '1px',
                  }}
                  className="px-[14px] py-[8px] rounded-[8px] font-semibold text-[12px] transition-all cursor-pointer"
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* 3. 4 HCI Triage KPI Summary Cards Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-[16px]">
          {kpiCards.map((kpi) => (
            <div
              key={kpi.id}
              style={{
                backgroundColor: kpi.bgHex,
                borderColor: kpi.borderHex,
              }}
              className="border-[1.5px] rounded-[12px] px-[20px] py-[16px] flex flex-col gap-[6px]"
            >
              <span
                style={{ color: kpi.accentHex }}
                className="font-bold text-[12px]"
              >
                {kpi.title}
              </span>
              <span className="font-bold text-[28px] text-[#0F172A] leading-tight">
                {kpi.count}
              </span>
              <span className="font-medium text-[12px] text-[#475569]">
                {kpi.subtitle}
              </span>
            </div>
          ))}
        </div>

        {/* 4. Patient Triage Cards List */}
        <div className="flex flex-col gap-[14px]">
          {filteredPatients.map((p) => {
            const isCrit = p.status === 'critical';
            return (
              <div
                key={p.id}
                style={{
                  backgroundColor: p.rowBg,
                  borderColor: p.rowBorder,
                  borderWidth: isCrit ? '2px' : '1px',
                }}
                className="rounded-[12px] px-[20px] py-[16px] flex flex-col gap-[12px] transition-shadow hover:shadow-md"
              >
                {/* Top line of patient card */}
                <div className="flex flex-wrap lg:flex-nowrap items-center justify-between gap-[16px]">
                  {/* Patient Bio Column (330px) */}
                  <div className="flex flex-col gap-[4px] w-full lg:w-[340px] shrink-0">
                    <div className="flex items-center gap-[10px]">
                      <span className="font-bold text-[16px] text-[#0F172A]">
                        {p.name}
                      </span>
                      {p.synthetic && (
                        <span
                          title={`Scripted synthetic scenario ${p.scenarioId || ''}: not a real patient, never used for training or metrics`}
                          className="bg-[#F5F3FF] border border-[#C4B5FD] text-[#6D28D9] text-[10px] font-bold uppercase tracking-wide px-[8px] py-[2px] rounded-full"
                        >
                          {`Synthetic${p.scenarioId ? ` · ${p.scenarioId}` : ''}`}
                        </span>
                      )}
                    </div>
                    <div>
                      <HciTriageStatusBadge status={p.status} />
                    </div>
                    <span className="font-medium text-[12px] text-[#475569]">
                      {p.meta}
                    </span>
                    <span className="font-semibold text-[12px] text-[#0F172A]">
                      Guideline condition (rule-based): {p.condition}
                    </span>
                  </div>

                  {/* Live Vitals Row */}
                  <div className="flex flex-wrap items-center gap-[10px]">
                    {p.dashboardVitals.map((v, idx) => (
                      <VitalSignPill
                        key={idx}
                        vitalLabel={v.label}
                        vitalValue={v.val}
                      />
                    ))}
                  </div>

                  {/* Right Action & Severity Score Column */}
                  <div className="flex items-center gap-[16px] shrink-0">
                    <div className="flex flex-col gap-[6px]">
                      <span
                        style={{ color: p.riskColor }}
                        className="font-bold text-[12px]"
                      >
                        {p.riskScoreLabel}
                      </span>
                      <div className="w-[130px] h-[8px] rounded-full bg-[#E2E8F0] overflow-hidden">
                        <div
                          style={{
                            width: `${p.riskPct}%`,
                            backgroundColor: p.riskColor,
                          }}
                          className="h-full rounded-full"
                        />
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => onSelectPatient(p)}
                      className={`px-[18px] py-[12px] rounded-[10px] font-semibold text-[13px] transition-colors cursor-pointer whitespace-pre ${
                        isCrit
                          ? 'bg-[#0284C7] hover:bg-[#0369A1] text-white'
                          : 'bg-white hover:bg-[#F0F9FF] text-[#0284C7] border-[1.5px] border-[#0284C7]'
                      }`}
                    >
                      {'View Full LLM Report  →'}
                    </button>
                  </div>
                </div>

                {/* Bottom 1-line AI LLM Triage Preview Strip */}
                <div
                  style={{
                    backgroundColor: isCrit ? '#FEF2F2' : '#F0F9FF',
                  }}
                  className="px-[12px] py-[8px] rounded-[8px] w-full"
                >
                  <p
                    style={{
                      color: isCrit ? '#991B1B' : '#0369A1',
                    }}
                    className="font-medium text-[12px]"
                  >
                    {p.llmPreview}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </main>
    </div>
  );
}
