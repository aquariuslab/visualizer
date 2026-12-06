import { useEffect, useRef, useState } from 'react';
import {
  AQUARIUS_BIOS_GLYPH_SPEC,
  type BiosBootTargetId,
} from '../runtime/engine/biosBootloader.ts';
import { SUBSTRATE_MIB } from '../runtime/engine/substrateCapacityContract.ts';
import {
  prototypeLiveMachine,
  type PrototypeLiveSnapshot,
} from '../cad/PrototypeLiveMachine.ts';

function formatMib(bytes: number): string {
  return `${Math.round(bytes / SUBSTRATE_MIB)} MiB`;
}

function formatCompactCount(value: number | bigint): string {
  const n = typeof value === 'bigint' ? Number(value) : value;
  if (!Number.isFinite(n)) return String(value);
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

/**
 * Aquarius Wave 1 (N06) — Immediate Aquarius Glyph BIOS Splash + Interactive OS Sideloader
 *
 * Renders directly over the ALREADY-RUNNING live Prototype 1.5.0 canvas:
 *   - `SPLASH`: clean black-ink Aquarius dual-wave glyph (`M2.5 13.5 6.8 8.5...`) with a 1.4 s
 *     interactive window (`[F2 / B] BIOS Setup · Sideload OS`, `Enter` to boot immediately).
 *   - `BIOS_MENU`: full BIOS setup & custom RV32IMA OS sideloader (kernel `Image`/`.bin` +
 *     optional `.dtb` + optional `initrd` + particle-backed RAM selector `16 MiB` .. `R_max`)
 *     validated fail-closed via `biosBootloader.ts` before loading into GPU particle buffers.
 *   - `LOAD_IMAGE` / `BOOT_ON_PARTICLES`: quiet non-blocking boot progress chip.
 */
export function BiosOverlay() {
  const [live, setLive] = useState<PrototypeLiveSnapshot>(() =>
    prototypeLiveMachine.getSnapshot()
  );
  const [dragActive, setDragActive] = useState(false);
  const [dtbFileName, setDtbFileName] = useState<string | null>(null);
  const [dtbBytes, setDtbBytes] = useState<Uint8Array | null>(null);
  const [initrdFileName, setInitrdFileName] = useState<string | null>(null);
  const [initrdBytes, setInitrdBytes] = useState<Uint8Array | null>(null);

  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const dtbInputRef = useRef<HTMLInputElement | null>(null);
  const initrdInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return prototypeLiveMachine.subscribe(setLive);
  }, []);

  // Global BIOS hotkeys: F2 / B enter BIOS Setup during splash (or anytime via F2), Enter skips splash
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const curState = prototypeLiveMachine.getSnapshot().bios.state;
      if (curState === 'SPLASH') {
        if (prototypeLiveMachine.handleBiosKey(e.key)) {
          e.preventDefault();
          e.stopPropagation();
        }
        return;
      }
      if (e.key === 'F2') {
        e.preventDefault();
        e.stopPropagation();
        prototypeLiveMachine.enterBiosMenu();
      } else if (e.key === 'Escape' && curState === 'BIOS_MENU') {
        e.preventDefault();
        void prototypeLiveMachine.bootSelectedTarget();
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, []);

  const bios = live.bios;
  const env = live.substrateEnvelope;

  const attachImageFile = async (file: File) => {
    const ab = await file.arrayBuffer();
    prototypeLiveMachine.attachCustomOsBundle({
      imageName: file.name,
      imageBytes: new Uint8Array(ab),
      dtbName: dtbFileName,
      dtbBytes,
      initrdName: initrdFileName,
      initrdBytes,
    });
  };

  const attachDtbFile = async (file: File) => {
    const ab = await file.arrayBuffer();
    const bytes = new Uint8Array(ab);
    setDtbFileName(file.name);
    setDtbBytes(bytes);
    if (bios.customBundle) {
      prototypeLiveMachine.attachCustomOsBundle({
        ...bios.customBundle,
        dtbName: file.name,
        dtbBytes: bytes,
      });
    }
  };

  const attachInitrdFile = async (file: File) => {
    const ab = await file.arrayBuffer();
    const bytes = new Uint8Array(ab);
    setInitrdFileName(file.name);
    setInitrdBytes(bytes);
    if (bios.customBundle) {
      prototypeLiveMachine.attachCustomOsBundle({
        ...bios.customBundle,
        initrdName: file.name,
        initrdBytes: bytes,
      });
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length === 0) return;
    for (const file of files) {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.dtb')) {
        void attachDtbFile(file);
      } else if (lower.includes('initrd') || lower.endsWith('.cpio') || lower.endsWith('.gz')) {
        void attachInitrdFile(file);
      } else {
        void attachImageFile(file);
      }
    }
  };

  if (bios.state === 'RUNNING') {
    return null;
  }

  if (bios.state === 'LOAD_IMAGE' || bios.state === 'BOOT_ON_PARTICLES') {
    return (
      <div className="aq-bios-bootchip" role="status" aria-live="polite" data-bios-state={bios.state}>
        <svg
          viewBox={AQUARIUS_BIOS_GLYPH_SPEC.viewBox}
          width="16"
          height="16"
          aria-hidden="true"
          className="aq-bios-glyph-sm"
        >
          <path
            d={AQUARIUS_BIOS_GLYPH_SPEC.path}
            fill="none"
            stroke="currentColor"
            strokeWidth={AQUARIUS_BIOS_GLYPH_SPEC.strokeWidth}
          />
        </svg>
        <span>
          {bios.state === 'LOAD_IMAGE'
            ? `loading ${bios.selectedTarget.shortLabel} into ${formatMib(bios.configuredRamBytes)} particle pool`
            : `booting ${bios.selectedTarget.shortLabel} on live Prototype 1.5.0`}
        </span>
      </div>
    );
  }

  if (bios.state === 'SPLASH') {
    return (
      <section
        className="aq-bios-splash"
        aria-label="Aquarius BIOS splash"
        data-bios-splash
        data-bios-state="SPLASH"
      >
        <div className="aq-bios-splash-minimal">
          <div className="aq-bios-glyph-wrap" aria-hidden="true">
            <svg
              viewBox={AQUARIUS_BIOS_GLYPH_SPEC.viewBox}
              width="64"
              height="64"
              className="aq-bios-glyph"
            >
              <path
                d={AQUARIUS_BIOS_GLYPH_SPEC.path}
                fill="none"
                stroke="currentColor"
                strokeWidth={AQUARIUS_BIOS_GLYPH_SPEC.strokeWidth}
                strokeLinecap="square"
                strokeLinejoin="miter"
              />
            </svg>
          </div>
          <div className="aq-bios-splash-line">aquarius · press F2 for BIOS · sideload OS</div>
          <div className="aq-bios-actions aq-bios-splash-actions">
            <button
              type="button"
              className="aq-bios-splash-link"
              onClick={() => prototypeLiveMachine.enterBiosMenu()}
              data-bios-open-menu
            >
              [F2 / B] BIOS Setup · Sideload OS
            </button>
            <button
              type="button"
              className="aq-bios-splash-link"
              onClick={() => prototypeLiveMachine.skipSplashAndBoot()}
              data-bios-skip-splash
            >
              [Enter] Boot {bios.selectedTarget.shortLabel}
            </button>
          </div>
        </div>
      </section>
    );
  }

  // BIOS_MENU — interactive boot target selector & custom RV32IMA OS sideloader
  const validation = bios.customValidation;
  const targets: { id: BiosBootTargetId; label: string; desc: string }[] = [
    ...bios.builtinTargets.map((t) => ({ id: t.id, label: t.label, desc: t.description })),
    {
      id: 'custom-sideload',
      label: 'Custom OS Image (RV32IMA / Linux Sideload)',
      desc: 'Sideload any flat RV32IMA .bin or Linux RISC-V Image + optional .dtb & initrd onto the live particle engine.',
    },
  ];

  return (
    <section
      className="aq-bios-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Aquarius BIOS Setup and OS Sideloader"
      data-bios-menu
      data-bios-state="BIOS_MENU"
    >
      <div className="aq-bios-modal">
        <header className="aq-bios-modal-head">
          <div className="aq-bios-modal-brand">
            <svg
              viewBox={AQUARIUS_BIOS_GLYPH_SPEC.viewBox}
              width="22"
              height="22"
              aria-hidden="true"
            >
              <path
                d={AQUARIUS_BIOS_GLYPH_SPEC.path}
                fill="none"
                stroke="currentColor"
                strokeWidth={AQUARIUS_BIOS_GLYPH_SPEC.strokeWidth}
              />
            </svg>
            <div>
              <h2>Aquarius BIOS Setup · Prototype 1.5.0</h2>
              <p>
                {env
                  ? `${env.deviceName} · E_max ${env.E_max} · N_max ${formatCompactCount(env.N_max)} · R_max ${formatMib(env.maxGuestRamBytes)} · 10^15 CRT × 12 A17 ch`
                  : 'Layer-0 particle substrate active'}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="aq-bios-close"
            onClick={() => void prototypeLiveMachine.bootSelectedTarget()}
            aria-label="Boot and close BIOS"
          >
            ×
          </button>
        </header>

        <div className="aq-bios-section">
          <div className="aq-bios-sec-label">1. Boot Target</div>
          <div className="aq-bios-targets" role="radiogroup" aria-label="Boot targets">
            {targets.map((t) => (
              <button
                key={t.id}
                type="button"
                role="radio"
                aria-checked={bios.selectedTargetId === t.id}
                className={`aq-bios-target ${bios.selectedTargetId === t.id ? 'is-selected' : ''}`}
                onClick={() => prototypeLiveMachine.selectTarget(t.id)}
                data-bios-target={t.id}
              >
                <span className="aq-bios-target-name">{t.label}</span>
                <span className="aq-bios-target-desc">{t.desc}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="aq-bios-section">
          <div className="aq-bios-sec-label">2. Sideload Custom OS onto Particle Engine</div>
          <div
            className={`aq-bios-dropzone ${dragActive ? 'is-drag' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            data-bios-dropzone
          >
            <p className="aq-bios-drop-copy">
              Drop RV32IMA Linux <code>Image</code> or flat <code>.bin</code> (plus optional{' '}
              <code>.dtb</code> / <code>initrd</code>), or pick files below.
            </p>
            <div className="aq-bios-file-row">
              <button
                type="button"
                className="aq-bios-btn"
                onClick={() => imageInputRef.current?.click()}
              >
                {bios.customBundle ? `Image: ${bios.customBundle.imageName}` : 'Select Kernel Image / .bin'}
              </button>
              <button
                type="button"
                className="aq-bios-btn"
                onClick={() => dtbInputRef.current?.click()}
              >
                {dtbFileName ? `DTB: ${dtbFileName}` : 'Optional .dtb'}
              </button>
              <button
                type="button"
                className="aq-bios-btn"
                onClick={() => initrdInputRef.current?.click()}
              >
                {initrdFileName ? `Initrd: ${initrdFileName}` : 'Optional initrd'}
              </button>
              {bios.customBundle && (
                <button
                  type="button"
                  className="aq-bios-btn"
                  onClick={() => {
                    setDtbFileName(null);
                    setDtbBytes(null);
                    setInitrdFileName(null);
                    setInitrdBytes(null);
                    prototypeLiveMachine.clearCustomOsBundle();
                  }}
                >
                  Clear
                </button>
              )}
            </div>
            <input
              ref={imageInputRef}
              type="file"
              hidden
              data-bios-image-input
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void attachImageFile(file);
                e.target.value = '';
              }}
            />
            <input
              ref={dtbInputRef}
              type="file"
              accept=".dtb"
              hidden
              data-bios-dtb-input
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void attachDtbFile(file);
                e.target.value = '';
              }}
            />
            <input
              ref={initrdInputRef}
              type="file"
              hidden
              data-bios-initrd-input
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void attachInitrdFile(file);
                e.target.value = '';
              }}
            />
            {validation && (
              <div
                className={`aq-bios-validation ${validation.ok ? 'is-ok' : 'is-err'}`}
                data-bios-validation-status={validation.ok ? 'ok' : 'error'}
              >
                {validation.ok ? (
                  <span>
                    Verified {validation.image.format} ({validation.image.byteLength.toLocaleString('en-US')} B)
                    {validation.dtb ? ` · DTB ${validation.dtb.byteLength} B` : ' · built-in Aquarius DTB'}
                    {validation.initrd ? ` · initrd ${validation.initrd.format}` : ''}
                  </span>
                ) : (
                  <span>Rejected: {validation.errors[0]?.message}</span>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="aq-bios-section">
          <div className="aq-bios-sec-label">
            3. Initial Particle-Backed RAM (Pass H 56-bit / 7-byte full-state, zero compression)
          </div>
          <div className="aq-bios-ram-row" role="group" aria-label="Particle-backed RAM size">
            {bios.ramOptionsBytes.map((ramBytes) => (
              <button
                key={ramBytes}
                type="button"
                className={`aq-bios-ram-btn ${bios.configuredRamBytes === ramBytes ? 'is-selected' : ''}`}
                onClick={() => prototypeLiveMachine.setConfiguredRamBytes(ramBytes)}
              >
                {formatMib(ramBytes)}
              </button>
            ))}
          </div>
          <div className="aq-bios-footprint">
            R_active {formatMib(bios.configuredRamBytes)} / R_max {formatMib(bios.maxGuestRamBytes)} ·{' '}
            {bios.ramFootprint.totalEngineParticles.toLocaleString('en-US')} particles ·{' '}
            {formatCompactCount(bios.ramFootprint.logicalA13RamJunctions)} A13 junctions
          </div>
        </div>

        {bios.lastError && (
          <div className="aq-bios-error" role="alert" data-bios-error>
            {bios.lastError.message}
          </div>
        )}

        <footer className="aq-bios-modal-foot">
          <span className="aq-bios-foot-note">
            Guests get full local execution &amp; sideloading · email sign-in unlocks httpc shell internet.
          </span>
          <div className="aq-bios-actions">
            <button
              type="button"
              className="aq-bios-btn aq-bios-btn--primary"
              onClick={() => void prototypeLiveMachine.bootSelectedTarget()}
              data-bios-boot-btn
            >
              Boot {bios.selectedTarget.shortLabel} on Prototype
            </button>
          </div>
        </footer>
      </div>
    </section>
  );
}
