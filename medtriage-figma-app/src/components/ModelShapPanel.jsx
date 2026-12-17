import React from 'react';

/**
 * Real XGBoost + TreeSHAP explanation for one patient.
 * Data comes from the backend patient object (patient.ml), i.e. the frozen XGBoost predictor.
 * The bar list is the same information as the notebook's shap.plots.waterfall:
 * base value E[f(x)] + each feature's SHAP value = model output f(x), where f(x) is the raw margin of the
 * predicted class: XGBoost's score before the softmax (a softmax logit), not log-odds log(p / (1 - p)).
 * The backend checks this additivity against the model's own margin on every request (ml.additivityOk).
 */

const CLASS_COLORS = {
  Normal: '#059669',
  Warning: '#D97706',
  Critical: '#DC2626',
};

const fmt = (x) => `${x >= 0 ? '+' : ''}${x.toFixed(2)}`;
const pct = (p) => `${(p * 100).toFixed(1)}%`;

export default function ModelShapPanel({ ml }) {
  if (!ml) {
    return (
      <div className="bg-[#FFFBEB] border border-[#FDE68A] rounded-[10px] px-[16px] py-[12px] flex flex-col gap-[4px]">
        <h3 className="font-bold text-[12px] text-[#B45309]">
          XGBoost + TreeSHAP MODEL: OFFLINE
        </h3>
        <p className="text-[12px] text-[#78350F]">
          No model output for this patient. Start the backend
          (uvicorn main:app --reload) and reload the page.
        </p>
      </div>
    );
  }

  const shap = ml.shap || [];
  const maxAbs = Math.max(0.01, ...shap.map((s) => Math.abs(s.shap)));

  return (
    <div className="bg-white border-[1.5px] border-[#C7D2FE] rounded-[10px] px-[16px] py-[12px] flex flex-col gap-[10px]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-bold text-[12px] text-[#3730A3]">
          2b. REAL MODEL EXPLANATION: XGBoost CLASSIFIER + TreeSHAP
        </h3>
        <span
          className="px-[10px] py-[4px] rounded-full font-bold text-[11px] text-white"
          style={{ backgroundColor: CLASS_COLORS[ml.label] || '#0F172A' }}
        >
          {`Prediction: ${ml.label} (${pct(ml.confidence)})`}
        </span>
      </div>

      {/* Class probabilities */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-[8px]">
        {Object.entries(ml.probabilities).map(([name, p]) => (
          <div
            key={name}
            className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-[8px] px-[10px] py-[6px] flex flex-col gap-[4px]"
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[11px] text-[#475569]">{name}</span>
              <span className="font-bold text-[12px]" style={{ color: CLASS_COLORS[name] }}>
                {pct(p)}
              </span>
            </div>
            <div className="w-full h-[6px] rounded-full bg-[#E2E8F0] overflow-hidden">
              <div
                className="h-full rounded-full"
                style={{ width: `${p * 100}%`, backgroundColor: CLASS_COLORS[name] }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Waterfall-style SHAP bars */}
      <div className="flex flex-col gap-[4px]">
        <div className="flex items-center justify-between text-[11px] text-[#475569]">
          <span>
            {`Base value E[f(x)] = ${ml.baseValue.toFixed(2)} (raw margin / softmax logit of ${ml.explainedClass})`}
          </span>
          <span className="font-bold text-[#0F172A]">{`f(x) = ${ml.fx.toFixed(2)}`}</span>
        </div>
        {shap.map((s) => {
          const w = (Math.abs(s.shap) / maxAbs) * 50; // half width each side
          const pos = s.shap >= 0;
          return (
            <div key={s.feature} className="grid grid-cols-12 items-center gap-[6px]">
              <span className="col-span-4 text-[11px] text-[#0F172A] truncate">
                <span className="font-semibold">{s.feature}</span>
                {` = ${s.value}${s.unit ? ` ${s.unit}` : ''}`}
              </span>
              <div className="col-span-6 relative h-[14px] bg-[#F1F5F9] rounded-[4px]">
                <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[#94A3B8]" />
                <div
                  className="absolute top-[2px] bottom-[2px] rounded-[3px]"
                  style={{
                    width: `${w}%`,
                    left: pos ? '50%' : `${50 - w}%`,
                    backgroundColor: pos ? '#EF4444' : '#3B82F6',
                  }}
                />
              </div>
              <span
                className={`col-span-2 text-right font-bold text-[11px] ${
                  pos ? 'text-[#DC2626]' : 'text-[#2563EB]'
                }`}
              >
                {fmt(s.shap)}
              </span>
            </div>
          );
        })}
        <p className="text-[10.5px] text-[#64748B] pt-1">
          Red bars push the prediction toward {ml.label}, blue bars push away from
          it. Values are TreeSHAP contributions in raw-margin (softmax logit) units,
          not log-odds; they add up from the base value to f(x), as in a SHAP
          waterfall decomposition.
        </p>
      </div>
    </div>
  );
}
