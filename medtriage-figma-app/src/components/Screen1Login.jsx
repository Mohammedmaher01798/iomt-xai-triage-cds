import React, { useState } from 'react';
import logoMark from '../assets/logo-mark.svg';
import checkboxChecked from '../assets/checkbox-checked.svg';

export default function Screen1Login({ apiBase, onSignIn }) {
  const [email, setEmail] = useState('dr.ahmed.mansour@hospital.med.eg');
  const [password, setPassword] = useState('');
  const [keepActive, setKeepActive] = useState(true);
  const [loginError, setLoginError] = useState('');

  const [submitting, setSubmitting] = useState(false);

  // The dashboard opens only after the backend has confirmed the account and the password.
  const handleSubmit = async (e) => {
    e.preventDefault();
    if (submitting) return;
    setLoginError('');
    setSubmitting(true);
    try {
      const res = await fetch(`${apiBase}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ identifier: email, password }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.authenticated && data.doctor) {
        onSignIn(data.doctor);
        return;
      }
      setLoginError(
        typeof data.detail === 'string' ? data.detail : 'Sign-in failed because of a server error. Please try again.'
      );
    } catch {
      setLoginError('Cannot reach the server, so you are not signed in. Check that the backend is running, then try again.');
    }
    setSubmitting(false);
  };

  return (
    <div
      className="bg-[#F8FAFC] border border-[#CBD5E1] flex flex-col lg:flex-row overflow-hidden rounded-[16px] w-full max-w-[1440px] min-h-[860px] mx-auto shadow-sm"
      data-node-id="2:2"
      data-name="Screen 1 — Doctor Login (HCI Compliant)"
    >
      {/* Left Brand & Clinical Trust Panel */}
      <div
        className="bg-[#0F172A] flex flex-col justify-between p-[40px] lg:p-[64px] shrink-0 lg:w-[580px] text-white"
        data-node-id="2:3"
      >
        <div className="flex gap-[14px] items-center">
          <img
            alt="MedTriage AI Logo"
            className="w-[40px] h-[40px] shrink-0"
            src={logoMark}
          />
          <div className="flex flex-col gap-[2px]">
            <p className="font-bold text-[20px] text-white leading-tight">
              MedTriage AI
            </p>
            <p className="font-normal text-[#94A3B8] text-[13px] leading-tight">
              Clinical Decision &amp; LLM Report System
            </p>
          </div>
        </div>

        <div className="flex flex-col gap-[24px] my-10 lg:my-0">
          <h1 className="font-bold leading-[40px] text-[30px] text-white">
            Prioritize Critical Patients Faster with Explainable AI
          </h1>
          <p className="font-normal leading-[24px] text-[#CBD5E1] text-[15px]">
            Designed according to medical HCI standards: zero visual clutter,
            redundant colorblind-safe triage cues, and instant LLM clinical
            summaries.
          </p>

          <div className="bg-[#1E293B] border border-[#334155] flex flex-col gap-[12px] p-[20px] rounded-[12px] w-full">
            <p className="font-medium text-[#F8FAFC] text-[13px]">
              {'✓  Shape + Color + Text Triage Alerts (▲ Critical / ● Stable)'}
            </p>
            <p className="font-medium text-[#F8FAFC] text-[13px]">
              {'✓  Structured Decision-Support Reports with Clinician Verification'}
            </p>
          </div>
        </div>

        <p className="font-normal text-[#64748B] text-[12px]">
          Research prototype • Synthetic demo patients only • Not for clinical use
        </p>
      </div>

      {/* Right Login Form Area */}
      <div
        className="bg-[#F8FAFC] flex-1 flex flex-col items-center justify-center px-[24px] lg:px-[80px] py-[48px] lg:py-[64px] gap-4"
        data-node-id="2:22"
      >
        <form
          onSubmit={handleSubmit}
          className="bg-white border border-[#E2E8F0] flex flex-col gap-[24px] p-[32px] sm:p-[40px] rounded-[16px] w-full max-w-[460px] shadow-xs"
          data-node-id="2:23"
        >
          <div className="flex flex-col gap-[8px]">
            <p className="font-bold text-[#0284C7] text-[11px] tracking-wide">
              STEP 1 OF 3 • PHYSICIAN AUTHENTICATION
            </p>
            <h2 className="font-bold text-[#0F172A] text-[26px] leading-tight">
              Doctor Portal Sign In
            </h2>
            <p className="font-normal leading-[21px] text-[#475569] text-[14px]">
              Enter your Medical ID or hospital email to access your assigned
              patients and AI reports.
            </p>
          </div>

          <div className="flex flex-col gap-[6px] w-full">
            <label className="font-semibold text-[#0F172A] text-[13px]">
              Medical Staff ID / Email
            </label>
            <input
              type="text"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="bg-white border-2 border-[#0284C7] h-[48px] px-[14px] py-[13px] rounded-[10px] w-full text-[#0F172A] text-[14px] focus:outline-none"
            />
            <p className="font-normal text-[#64748B] text-[12px]">
              Format: Staff ID (e.g. MED-402) or official hospital email
            </p>
          </div>

          <div className="flex flex-col gap-[6px] w-full">
            <label className="font-semibold text-[#0F172A] text-[13px]">
              Password
            </label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="bg-white border border-[#CBD5E1] focus:border-[#0284C7] h-[48px] px-[14px] py-[13px] rounded-[10px] w-full text-[#0F172A] text-[14px] focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-between w-full">
            <button
              type="button"
              onClick={() => setKeepActive(!keepActive)}
              className="flex gap-[8px] items-center cursor-pointer"
            >
              {keepActive ? (
                <img
                  alt="Checked"
                  className="w-[18px] h-[18px] shrink-0"
                  src={checkboxChecked}
                />
              ) : (
                <span className="w-[18px] h-[18px] rounded-[4px] border border-[#CBD5E1] bg-white inline-block" />
              )}
              <span className="font-medium text-[#334155] text-[13px]">
                Keep session active for 8h shift
              </span>
            </button>
            <button
              type="button"
              onClick={() => alert('Research prototype: password reset is not implemented.')}
              className="font-semibold text-[#0284C7] text-[13px] hover:underline"
            >
              Reset password?
            </button>
          </div>

          {loginError && (
            <div role="alert" className="bg-[#FEF2F2] border border-[#FECACA] text-[#B91C1C] text-[12px] font-semibold px-3 py-2 rounded-[8px]">
              {loginError}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="disabled:opacity-60 bg-[#0284C7] hover:bg-[#0369A1] transition-colors flex h-[50px] items-center justify-center px-[24px] py-[14px] rounded-[10px] w-full cursor-pointer"
          >
            <span className="font-semibold text-[15px] text-white whitespace-pre">
              {submitting ? 'Signing in…' : 'Sign In to Patient Triage Dashboard  →'}
            </span>
          </button>
        </form>

        <p className="font-normal text-[#64748B] text-[12px]">
          Demo account. The password is checked, but this prototype has no session security. Use only synthetic data.
        </p>
      </div>
    </div>
  );
}
