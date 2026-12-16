import React, { useEffect, useState } from 'react';

/**
 * Evaluation / model comparison view.
 * Every number on this screen is read from GET /api/evaluation, which serves the frozen
 * Batch 2 outputs in medtriage-backend/results/ (tier1_metrics.json, faithfulness.json,
 * tier2_latency.json). Nothing is hardcoded or recomputed in the browser.
 */

const f3 = (x) => (x === null || x === undefined ? '—' : Number(x).toFixed(3));
const ms = (x) =>
  x === null || x === undefined ? '—' : x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${Number(x).toFixed(2)} ms`;
const ci = (m) => (m && m.ci95 ? `${f3(m.value ?? m.mean_faith ?? m.mean_diff)} [${f3(m.ci95[0])}, ${f3(m.ci95[1])}]` : '—');
const pval = (p) => (p === undefined || p === null ? '—' : p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(3)}`);

function Card({ title, subtitle, children }) {
  return (
    <section className="bg-white border border-[#E2E8F0] rounded-[12px] px-[20px] py-[16px] flex flex-col gap-[12px]">
      <div className="flex flex-col gap-[2px]">
        <h2 className="font-bold text-[15px] text-[#0F172A]">{title}</h2>
        {subtitle && <p className="text-[12px] text-[#64748B]">{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}

function Table({ head, rows, highlight }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[12px] border-collapse">
        <thead>
          <tr className="text-left text-[#475569] border-b border-[#E2E8F0]">
            {head.map((h) => (
              <th key={h} className="py-[6px] pr-[12px] font-semibold whitespace-nowrap">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr
              key={i}
              className={`border-b border-[#F1F5F9] ${highlight && highlight(r, i) ? 'bg-[#EEF2FF] font-semibold' : ''}`}
            >
              {r.map((c, j) => (
                <td key={j} className="py-[6px] pr-[12px] text-[#0F172A] whitespace-nowrap">
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Screen4Evaluation({ apiBase, onBack }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${apiBase}/evaluation`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, [apiBase]);

  const header = (
    <header className="flex flex-wrap items-center justify-between gap-3 bg-white border border-[#E2E8F0] rounded-[12px] px-[20px] py-[14px]">
      <div className="flex flex-col gap-[2px]">
        <h1 className="font-bold text-[18px] text-[#0F172A]">Evaluation Results — Tier 1, Faithfulness, Tier 2</h1>
        <span className="text-[12px] text-[#64748B]">
          {data ? data.source : 'Loading frozen results from the backend…'}
        </span>
      </div>
      <button
        type="button"
        onClick={onBack}
        className="text-[12px] font-semibold text-[#334155] border border-[#CBD5E1] rounded-[8px] px-3 py-1.5 cursor-pointer hover:bg-[#F8FAFC]"
      >
        ← Back to Dashboard
      </button>
    </header>
  );

  if (error || !data) {
    return (
      <div className="w-full max-w-[1280px] mx-auto flex flex-col gap-4">
        {header}
        {error && (
          <div className="bg-[#FEF2F2] border border-[#FCA5A5] rounded-[10px] px-4 py-3 text-[13px] text-[#991B1B]">
            Could not load /api/evaluation ({error}). Start the backend and reload.
          </div>
        )}
      </div>
    );
  }

  const { tier1: t1, faithfulness: fa, tier2: t2 } = data;
  const models = t1 ? Object.keys(t1.test) : [];
  const selected = t1?.selected_model?.name;
  const cc = t1?.consistency_check;
  const C = t2?.configs?.C_AI_XAI_LLM;

  return (
    <div className="w-full max-w-[1280px] mx-auto flex flex-col gap-4">
      {header}

      {/* Provenance */}
      <div className="flex flex-wrap gap-2">
        {Object.entries(data.files).map(([name, mtime]) => (
          <span
            key={name}
            className={`px-[10px] py-[4px] rounded-full text-[11px] font-semibold border ${
              mtime ? 'bg-[#F0FDF4] border-[#86EFAC] text-[#166534]' : 'bg-[#FEF2F2] border-[#FCA5A5] text-[#991B1B]'
            }`}
          >
            {mtime ? `✓ ${name} · ${new Date(mtime).toLocaleString()}` : `✗ ${name} missing`}
          </span>
        ))}
        {cc && (
          <span
            className={`px-[10px] py-[4px] rounded-full text-[11px] font-semibold border ${
              cc.all_consistent ? 'bg-[#EEF2FF] border-[#A5B4FC] text-[#3730A3]' : 'bg-[#FEF2F2] border-[#FCA5A5] text-[#991B1B]'
            }`}
          >
            {`Consistency check: ${cc.all_consistent ? 'all consistent' : 'MISMATCH'} · frozen predictor ${cc.frozen_predictor} · test acc ${f3(cc.frozen_test_accuracy_recomputed)}`}
          </span>
        )}
      </div>

      {t1 && (
        <Card
          title="Tier 1 — Model-level comparison (held-out test split)"
          subtitle={`${t1.dataset.name}: ${t1.dataset.clean_rows} clean rows, split ${t1.dataset.split_sizes.train}/${t1.dataset.split_sizes.validation}/${t1.dataset.split_sizes.test} (train/val/test), seed ${t1.dataset.seed}. ${t1.protocol.test_evaluation}. Safety-net override: ${t1.protocol.safety_net_override}.`}
        >
          <Table
            head={['Model', 'Accuracy [95% CI]', 'Macro F1 [95% CI]', 'Critical recall [95% CI]', 'Critical precision', 'Macro AUROC', 'FN Critical', 'Test Critical ECE', 'CV Critical recall (mean ± SD)', 'OOF Critical ECE']}
            highlight={(r) => r[0].startsWith(selected)}
            rows={models.map((m) => {
              const t = t1.test[m];
              const cv = t1.cross_validation[m];
              return [
                m === selected ? `${m} (frozen)` : m,
                ci(t.metrics.accuracy),
                ci(t.metrics['macro.f1']),
                ci(t.metrics['Critical.recall']),
                f3(t.metrics['Critical.precision']?.value),
                f3(t.metrics['macro.auroc']?.value),
                `${t.missed_critical.FN_critical}/${t.missed_critical.n_critical_in_test}`,
                f3(t.test_critical_ece),
                `${f3(cv.critical_recall_mean)} ± ${f3(cv.critical_recall_sd)}`,
                f3(cv.oof_critical_ece),
              ];
            })}
          />
          {t1.selection_decision && (
            <p className="text-[12px] text-[#334155] leading-[18px]">
              <span className="font-semibold">Selection: </span>
              {`${t1.selection_decision.final_predictor} frozen (primary-rule winner: ${t1.selection_decision.primary_rule_winner}). ${t1.selection_decision.rationale} — ${t1.selection_decision.decided_by}.`}
            </p>
          )}
          {selected && t1.test[selected].confusion_matrix && (
            <div className="flex flex-col gap-1">
              <span className="text-[12px] font-semibold text-[#475569]">{`Confusion matrix — ${selected} (rows = true, cols = predicted)`}</span>
              <Table
                head={['', ...t1.test[selected].confusion_matrix.labels]}
                rows={t1.test[selected].confusion_matrix.rows_true_cols_pred.map((row, i) => [
                  t1.test[selected].confusion_matrix.labels[i],
                  ...row,
                ])}
              />
            </div>
          )}
        </Card>
      )}

      {fa && (
        <Card
          title="Explanation faithfulness (Fudge perturbation, Eqs. 6–7)"
          subtitle={`f = ${fa.setup.f}, σ = ${fa.setup.sigma}, N = ${fa.setup.N_monte_carlo}, K = ${fa.setup.K}, split = ${fa.setup.evaluation_split}; ${fa.setup.ci}.`}
        >
          {fa.results.map((res) => (
            <div key={res.model} className="flex flex-col gap-2">
              <span className="text-[12px] font-semibold text-[#3730A3]">{`${res.model} — n = ${res.n_records} records`}</span>
              <Table
                head={['Explainer', 'Mean Faith [95% CI]', 'Median Faith', 'ms / record', 'Paired diff vs TreeSHAP [95% CI]', 'Wilcoxon']}
                highlight={(r) => r[0] === 'TreeSHAP'}
                rows={Object.entries(res.scores).map(([name, s]) => {
                  const d = res.paired_vs_TreeSHAP[`TreeSHAP_minus_${name}`];
                  return [
                    name,
                    ci(s),
                    f3(s.median_faith),
                    s.explainer_runtime_ms_per_record === undefined ? '—' : Number(s.explainer_runtime_ms_per_record).toFixed(2),
                    d ? ci(d) : '—',
                    d ? pval(d.wilcoxon_p) : '—',
                  ];
                })}
              />
            </div>
          ))}
        </Card>
      )}

      {t2 && (
        <Card
          title="Tier 2 — System-level latency (configurations A / B / C)"
          subtitle={`Predictor ${t2.predictor}; ${t2.protocol.records}; ${t2.protocol.iterations_per_record} iterations/record; ${t2.hardware_software.cpu_model}, ${t2.hardware_software.threads}.`}
        >
          <Table
            head={['Stage / Config', 'Components', 'n', 'Median', 'IQR', 'P95']}
            rows={[
              ...Object.entries(t2.stages).map(([k, s]) => [k, 'stage', s.n, ms(s.median_ms), ms(s.iqr_ms), ms(s.p95_ms)]),
              ...Object.entries(t2.configs).map(([k, s]) => [
                k,
                s.components + (s.model ? ` (${s.model})` : ''),
                s.n ?? '—',
                ms(s.median_ms),
                ms(s.iqr_ms),
                ms(s.p95_ms),
              ]),
            ]}
          />
          {t2.overhead_vs_ConfigA_median_ms && (
            <p className="text-[12px] text-[#334155]">
              {`Median overhead: B − A = ${ms(t2.overhead_vs_ConfigA_median_ms.B_minus_A)}, C − B = ${ms(t2.overhead_vs_ConfigA_median_ms.C_minus_B)}.`}
            </p>
          )}
          {C && t2.llm && (
            <p className="text-[12px] text-[#334155] leading-[18px]">
              {`Config C: ${t2.llm.model}, ${t2.llm.protocol.successful_calls} successful calls, ${t2.llm.n_errors} error(s); TTFT median ${ms(t2.llm.TTFT?.median_ms)}, network RTT median ${ms(t2.llm.network_rtt?.median_ms)}, prompt ≈ ${t2.llm.prompt_tokens_reported?.median} tokens. Deviation: ${t2.llm.protocol.deviation_from_protocol}.`}
            </p>
          )}
        </Card>
      )}
    </div>
  );
}
