import React from 'react';

export function HciTriageStatusBadge({ status = 'critical' }) {
  const norm = status.toLowerCase();
  if (norm === 'moderate') {
    return (
      <div
        className="bg-[#FFFBEB] border border-[#FDE68A] inline-flex items-center px-[12px] py-[6px] rounded-full shrink-0"
        data-name="Status=Moderate"
      >
        <span className="font-semibold text-[12px] text-[#B45309] whitespace-pre leading-none">
          {'■  MODERATE • Model Prediction'}
        </span>
      </div>
    );
  }
  if (norm === 'stable') {
    return (
      <div
        className="bg-[#ECFDF5] border border-[#A7F3D0] inline-flex items-center px-[12px] py-[6px] rounded-full shrink-0"
        data-name="Status=Stable"
      >
        <span className="font-semibold text-[12px] text-[#047857] whitespace-pre leading-none">
          {'●  STABLE • Model Prediction'}
        </span>
      </div>
    );
  }
  return (
    <div
      className="bg-[#FEF2F2] border border-[#FECACA] inline-flex items-center px-[12px] py-[6px] rounded-full shrink-0"
      data-name="Status=Critical"
    >
      <span className="font-semibold text-[12px] text-[#B91C1C] whitespace-pre leading-none">
        {'▲  CRITICAL • Model Prediction'}
      </span>
    </div>
  );
}

export function VitalSignPill({ vitalLabel = 'Heart Rate', vitalValue = '112 bpm ▲' }) {
  return (
    <div
      className="bg-[#F8FAFC] border border-[#E2E8F0] flex flex-col gap-[2px] items-start px-[12px] py-[8px] rounded-[8px] whitespace-nowrap shrink-0"
      data-name="Vital Sign Pill"
    >
      <span className="font-medium text-[11px] text-[#64748B] leading-tight">
        {vitalLabel}
      </span>
      <span className="font-bold text-[14px] text-[#0F172A] leading-tight">
        {vitalValue}
      </span>
    </div>
  );
}
