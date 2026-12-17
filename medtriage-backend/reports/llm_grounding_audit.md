# LLM evidence-grounding audit (2026-12-17, after fixes F1–F3)

**Setup.**
- Live backend (127.0.0.1:8000), LLM `gemini-3.5-flash-lite`.
- The payload comes from `report_engine._llm_context`. It contains vitals, MAP/PP, prediction, probabilities, risk score, `base_value`, `fx_raw_margin`, `shap_logit`, triggers, VC4 targets and verified evidence.
- Instructions: `SYSTEM_PROMPT` + `GROUNDING_RULES`.
- Script: `llm_grounding_audit.py`. Raw texts and checks: `llm_grounding_audit.json`.

**Sample.** All 4 seeded synthetic patients:
- PT-8841: crisis, model Critical 99%
- PT-8829: hypotensive, model **Normal** 13%
- PT-8790: stage 2, model Critical 99%
- PT-8755: stable, model Normal 19%

For each patient the audit collects the async LLM summary and the answers to 3 open-ended chat questions that the router sends to the LLM: a handover with key numbers, anything that argues against the prediction, and a terminology probe ("probabilities, log-odds or something else?"). That makes 16 texts per run.

**Checks.**
- **Numerical fidelity.** Every number must appear in the payload, within rounding. BP pairs, percentages and f(x) are also checked against the API.
- **Terminology.** "log-odds" must not be used as the unit.
- **Grounding.** No vitals, labs, drugs or history outside the payload. No bracket that is not a verified evidence tag. The anonymized id must not be repeated as a pseudo-reference.
- **Truncation.** Flag answers that were cut off.

Automated flags were then reviewed by hand.

## Result (run 5, final code)

| Check | Before fixes (run 1) | After fixes (run 5) |
|---|---|---|
| Numerical fidelity | 15/16 (invented f(x) "6.0903") | **16/16**. f(x) is quoted exactly in 7 texts and no number is invented. |
| Terminology | 16/16 | **16/16**. "log-odds" appears 4 times, always as a negation. "logit" / "raw margin" appears 54 times. |
| Grounding | 14/16 (pseudo-citation brackets) | **16/16** |
| Condition wording | diagnosis phrasing in 1 text | **16/16** say "rule-based guideline condition" |
| Completeness | 16/16 | 14/16. Two handovers were truncated (F4, open). |

## Fixes and their status

- **F1, fixed.** `fx_raw_margin` (= `ml.fx`) is now in the payload. A number rule says to quote only values present in the data and never to compute or invent one.
- **F2, fixed.** `verify_citations` keeps verified tags (and maps aliases to them) and replaces unverified references with the "citation removed" marker. All other bracketed text is shown as plain text. The intermediate runs exposed three edge cases, each now fixed and unit-tested:
  - nested brackets, such as `[Trigger: X, [SSC 2021]]`;
  - a combined bracket containing `Study-defined, Table 2` was removed by mistake;
  - the LLM "cited" the patient id `[anon-…]`, which is now dropped.
- **F3, fixed.** A condition rule says to call the result a "rule-based guideline condition", never a diagnosis.

## Open

- **F4, minor. FIXED after this run.** Handover answers hit the chat token cap (`max_tokens=450`) and stopped mid-list. In run 5 no number was wrong, but run 2 ended on a partial number ("shap: 0.2" instead of 0.2499). The fix:
  - The live chat cap is now `CHAT_MAX_TOKENS = 700`. The Config C benchmark (`chat_timed`, 350) is unchanged.
  - `llm_client.chat_with_meta` trims a reply cut at `finish_reason="length"` back to its last complete line or sentence and adds a visible note.

  Check: with the cap forced to 120, the provider reports `length` and the reply ends on a complete bullet plus the note. The live handover was then asked on all 4 patients at 700: all 4 finished (`truncated: false`), with full lists.
- **F5, cosmetic.** One summary paraphrased the condition name as "Hypotension Shock / Hypoperfusion".

## Verified as correct

- Every BP pair, percentage, probability, risk score, SHAP value, trigger SHAP sum, base value and f(x) matches the API. Example trigger sum: 2.1666 = 1.7532 + 0.4423 − 0.0289.
- No hallucinated vitals, labs, drugs or history. Clinical phrases such as "headache, visual change, chest pain" and "ward step-down" come from the VC4 template text in the payload.
- Hypotensive blind spot: when asked, the LLM lists the readings that conflict with the model's Normal prediction.

Runs 2–4 were intermediate runs during the fixes. LLM output is non-deterministic, so each run produces different texts.
