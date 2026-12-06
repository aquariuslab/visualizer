/**
 * Aquarius Mathematical `httpc` Shell Airgap Client Transport (`httpcShellTransport.ts`)
 *
 * Self-contained browser / worker / Node ES2022 module (zero Node built-ins, zero external deps).
 * Shared by `computer.aquariuslab.org` (`@substrate`) and `visualizer.aquariuslab.org` (`@visualizer`).
 *
 * Security invariants:
 * - Guests (unauthenticated) get full local execution and ZERO shell Internet access
 *   (fail closed with HTTP 401 `HTTPC_AIRGAP_AUTH_REQUIRED`).
 * - Signed-in email users (`.aquariuslab.org` session cookie) unlock Internet access strictly
 *   through the `httpc` mathematical airgap:
 *     1. Canonical binary operation encoding (`encodeShellOperation` / `decodeShellOperation`),
 *     2. Exact integer Hilbert-ring mirror commitment (`computeMirrorGeometry` / `assertMirrorGeometry`),
 *     3. Blind single-use RSA credential (`blindRsaPrepare` -> `/api/httpc/issue` -> unblind),
 *     4. Independently verified conjugate quotient transition Merkle proof `G(pi(s), a) = (o, pi(t))`,
 *     5. Server-side SSRF/RFC1918/metadata IP validation + verifiable ECDSA P-256 content-hash proof
 *        checked client-side before any bytes reach the guest shell.
 */

export const HTTPC_SHELL_SCHEMA = 'httpc.shell.exec.v1' as const;
export const HTTPC_TICKET_DOMAIN = 'httpc.shell.ticket.v1' as const;
export const HTTPC_ISSUE_RECEIPT_DOMAIN = 'httpc.issue.transition.v1' as const;
export const HTTPC_PROOF_SCHEMA = 'httpc.shell.proof.v1' as const;
export const HTTPC_AIRGAP_AUTH_REQUIRED = 'HTTPC_AIRGAP_AUTH_REQUIRED' as const;

export const HTTPC_DEFAULT_GATEWAY_ORIGIN = 'https://computer.aquariuslab.org' as const;
export const HTTPC_DEFAULT_ACCOUNT_ORIGIN = 'https://account.aquariuslab.org' as const;

export const HTTPC_GUEST_STATUS_LABEL =
  'local airgap (sign in with email for httpc shell internet)' as const;
export const HTTPC_AUTHENTICATED_STATUS_LABEL = 'httpc airgapped internet active' as const;

export const HTTPC_MAX_URL_LENGTH = 2048;

export type HttpcShellMethod = 'GET' | 'HEAD';
export type HttpcAirgapMode = 'guest-offline' | 'httpc-authenticated';

export type HttpcAirgapErrorCode =
  | 'HTTPC_AIRGAP_AUTH_REQUIRED'
  | 'HTTPC_SSRF_BLOCKED'
  | 'HTTPC_QUOTIENT_DENIED'
  | 'HTTPC_TICKET_REPLAY'
  | 'HTTPC_SEAM_REJECTED'
  | 'HTTPC_PROOF_INVALID'
  | 'HTTPC_RATE_LIMITED'
  | 'HTTPC_UPSTREAM_FAILED'
  | 'HTTPC_INVALID_REQUEST';

export interface HttpcMirrorGeometry {
  depth: number;
  index: number;
  mirror_index: number;
  point: [number, number];
  mirror_point: [number, number];
  winding: [number, number];
  denominator: number;
  field: Array<[number, number]>;
  mean_numerator: [number, number];
  torsion_numerator: Array<[number, number]>;
  drive_numerator: Array<[number, number]>;
  seam_divergence: [number, number];
}

export interface HttpcMerkleProof<T = unknown> {
  index: number;
  value: T;
  siblings: string[];
}

export interface HttpcBlindPublicKey {
  n: string; // base64url modulus
  e: string; // base64url public exponent
}

export interface HttpcAuthorityConfig {
  schema: 'httpc.shell.config.v1';
  audience: string;
  epoch: string;
  scope: string;
  scopeIndex: number;
  policyRoot: string;
  policyCount: number;
  policyStates: number;
  policyClasses: number;
  blindPublicKey: HttpcBlindPublicKey;
  receiptPublicKeyJwk: JsonWebKey;
  maxResponseBytes: number;
  allowedMethods: HttpcShellMethod[];
}

export interface HttpcShellIntent {
  schema: typeof HTTPC_SHELL_SCHEMA;
  audience: string;
  epoch: string;
  scope: string;
  method: HttpcShellMethod;
  url: string;
  operation_sha256: string;
  mirror_sha256: string;
}

export interface HttpcTicketPayload {
  domain: typeof HTTPC_TICKET_DOMAIN;
  audience: string;
  epoch: string;
  scope: string;
  expires: number;
  nonce: string;
  intent_sha256: string;
}

export interface HttpcUnblindedTicket {
  payload: HttpcTicketPayload;
  signature: string; // base64url unblinded RSA signature
}

export interface HttpcQuotientTransitionReceiptBody {
  domain: typeof HTTPC_ISSUE_RECEIPT_DOMAIN;
  policy_root: string;
  blinded_sha256: string;
  blind_signature_sha256: string;
  from: number;
  to: number;
  action: number;
  proof: HttpcMerkleProof<Array<[number, number]>>;
}

export interface HttpcQuotientTransitionReceipt {
  body: HttpcQuotientTransitionReceiptBody;
  signature: string; // base64url ECDSA P-256 signature
}

export interface HttpcIssueResponse {
  blindSignature: string;
  expires: number;
  receipt: HttpcQuotientTransitionReceipt;
}

export interface HttpcContentProofBody {
  schema: typeof HTTPC_PROOF_SCHEMA;
  audience: string;
  epoch: string;
  scope: string;
  issued_at: number;
  intent_sha256: string;
  operation_sha256: string;
  mirror_sha256: string;
  ticket_nonce: string;
  quotient_policy_root: string;
  method: HttpcShellMethod;
  url: string;
  final_url: string;
  resolved_ip: string;
  status: number;
  content_type: string;
  byte_length: number;
  body_sha256: string;
  content_commitment_sha256: string;
}

export interface HttpcContentProof {
  body: HttpcContentProofBody;
  signature: string; // base64url ECDSA P-256 signature
}

export interface HttpcSessionState {
  authenticated: boolean;
  email: string | null;
  accountId: string | null;
  expiresAt: number | null;
  airgapMode: HttpcAirgapMode;
  statusLabel: string;
  signInUrl: string;
  accountOrigin: string;
  gatewayOrigin: string;
  checkedAt: number | null;
}

export interface HttpcTransportOptions {
  gatewayOrigin?: string;
  accountOrigin?: string;
  fetchFn?: typeof fetch;
  currentHref?: string;
}

export interface HttpcShellExecRequest {
  url: string;
  method?: HttpcShellMethod;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export interface HttpcShellExecResult {
  ok: boolean;
  status: number;
  statusText: string;
  method: HttpcShellMethod;
  url: string;
  finalUrl: string;
  contentType: string;
  headers: Record<string, string>;
  body: string;
  bodyBytes: Uint8Array;
  byteLength: number;
  truncated: boolean;
  verified: true;
  proof: HttpcContentProof;
  quotientTransition: {
    from: number;
    to: number;
    action: number;
    policyRoot: string;
  };
}

export interface ParsedHttpcShellCommand {
  tool: 'netget' | 'httpc' | 'curl';
  action: 'exec' | 'status' | 'help';
  method: HttpcShellMethod;
  url: string | null;
  includeHeaders: boolean;
  showProof: boolean;
  rawLine: string;
}

export interface HttpcShellCommandOutcome {
  handled: boolean;
  exitCode: number;
  stdout: string;
  stderr: string;
  authRequired?: boolean;
  signInUrl?: string;
  result?: HttpcShellExecResult;
}

export interface HttpcShellTransport {
  getState: () => HttpcSessionState;
  subscribe: (listener: (state: HttpcSessionState) => void) => () => void;
  refreshSession: () => Promise<HttpcSessionState>;
  signOut: () => Promise<HttpcSessionState>;
  exec: (req: HttpcShellExecRequest) => Promise<HttpcShellExecResult>;
  tryHandleShellCommand: (commandLine: string) => Promise<HttpcShellCommandOutcome>;
}

export class HttpcAirgapError extends Error {
  readonly code: HttpcAirgapErrorCode;
  readonly status: number;
  readonly signInUrl?: string;
  readonly detail?: string;

  constructor(
    code: HttpcAirgapErrorCode,
    message: string,
    status = 403,
    opts?: { signInUrl?: string; detail?: string }
  ) {
    super(message);
    this.name = 'HttpcAirgapError';
    this.code = code;
    this.status = status;
    this.signInUrl = opts?.signInUrl;
    this.detail = opts?.detail;
  }
}

// ---------------------------------------------------------------------------
// Byte / Encoding / Canonical JSON / Web Crypto Helpers
// ---------------------------------------------------------------------------

const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true, ignoreBOM: false });
const UTF8_LOOSE_DECODER = new TextDecoder('utf-8', { fatal: false, ignoreBOM: false });
const HEX_TABLE = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, '0'));

export function bytesToHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += HEX_TABLE[bytes[i]];
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array {
  if (typeof hex !== 'string' || hex.length % 2 !== 0 || !/^[0-9a-f]*$/i.test(hex)) {
    throw new Error('Invalid hex string');
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToBase64Url(bytes: Uint8Array): string {
  let bin = '';
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, Math.min(bytes.length, i + CHUNK));
    for (let j = 0; j < slice.length; j++) {
      bin += String.fromCharCode(slice[j]);
    }
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export function base64UrlToBytes(input: string): Uint8Array {
  if (typeof input !== 'string' || input.length === 0 || !/^[A-Za-z0-9_-]+$/.test(input)) {
    throw new Error('Invalid base64url encoding');
  }
  const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  if (bytesToBase64Url(out) !== input) {
    throw new Error('Non-canonical base64url encoding');
  }
  return out;
}

export function canonicalJson(value: unknown): string {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') {
    return JSON.stringify(value);
  }
  if (typeof value === 'number' && Number.isSafeInteger(value)) {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return '[' + value.map((item) => canonicalJson(item)).join(',') + ']';
  }
  if (value && typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    const record = value as Record<string, unknown>;
    return (
      '{' +
      Object.keys(record)
        .sort()
        .map((key) => JSON.stringify(key) + ':' + canonicalJson(record[key]))
        .join(',') +
      '}'
    );
  }
  throw new Error('Non-canonical or unsupported value');
}

export async function sha256Bytes(bytes: Uint8Array): Promise<Uint8Array> {
  const owned = new Uint8Array(bytes.byteLength);
  owned.set(bytes);
  const digest = await crypto.subtle.digest('SHA-256', owned);
  return new Uint8Array(digest);
}

export async function sha256HexBytes(bytes: Uint8Array): Promise<string> {
  return bytesToHex(await sha256Bytes(bytes));
}

export async function sha256HexString(text: string): Promise<string> {
  return sha256HexBytes(UTF8_ENCODER.encode(text));
}

export function randomHex(byteLength: number): string {
  const buf = new Uint8Array(byteLength);
  crypto.getRandomValues(buf);
  return bytesToHex(buf);
}

// ---------------------------------------------------------------------------
// Canonical Binary Shell Operation Codec (Independent Decoder Seam)
// ---------------------------------------------------------------------------

export function normalizeShellUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.length > HTTPC_MAX_URL_LENGTH) {
    throw new HttpcAirgapError('HTTPC_INVALID_REQUEST', 'URL is empty or exceeds 2048 bytes', 400);
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new HttpcAirgapError('HTTPC_INVALID_REQUEST', `Malformed URL: ${trimmed}`, 400);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new HttpcAirgapError(
      'HTTPC_INVALID_REQUEST',
      `Unsupported URL scheme "${parsed.protocol}"; only http: and https: are allowed`,
      400
    );
  }
  if (parsed.username || parsed.password) {
    throw new HttpcAirgapError(
      'HTTPC_INVALID_REQUEST',
      'Embedded URL credentials (userinfo) are forbidden',
      400
    );
  }
  parsed.hash = '';
  const normalized = parsed.toString();
  if (normalized.length > HTTPC_MAX_URL_LENGTH) {
    throw new HttpcAirgapError('HTTPC_INVALID_REQUEST', 'Normalized URL exceeds 2048 bytes', 400);
  }
  for (let i = 0; i < normalized.length; i++) {
    const code = normalized.charCodeAt(i);
    if (code < 0x21 || code > 0x7e) {
      throw new HttpcAirgapError(
        'HTTPC_INVALID_REQUEST',
        'URL contains non-ASCII or control characters',
        400
      );
    }
  }
  return normalized;
}

/**
 * Binary operation wire format:
 *   byte[0] = version (1)
 *   byte[1] = method code (1 = GET, 2 = HEAD)
 *   byte[2..3] = uint16be url byte length
 *   byte[4..4+len) = ASCII normalized URL bytes
 */
export function encodeShellOperation(method: HttpcShellMethod, rawUrl: string): Uint8Array {
  if (method !== 'GET' && method !== 'HEAD') {
    throw new HttpcAirgapError(
      'HTTPC_INVALID_REQUEST',
      `Unsupported method "${String(method)}"; only GET and HEAD are allowed`,
      400
    );
  }
  const url = normalizeShellUrl(rawUrl);
  const urlBytes = UTF8_ENCODER.encode(url);
  if (urlBytes.length < 10 || urlBytes.length > HTTPC_MAX_URL_LENGTH) {
    throw new HttpcAirgapError('HTTPC_INVALID_REQUEST', 'URL byte length out of range', 400);
  }
  const out = new Uint8Array(4 + urlBytes.length);
  out[0] = 1;
  out[1] = method === 'GET' ? 1 : 2;
  out[2] = (urlBytes.length >>> 8) & 0xff;
  out[3] = urlBytes.length & 0xff;
  out.set(urlBytes, 4);
  return out;
}

export function decodeShellOperation(bytes: Uint8Array): { method: HttpcShellMethod; url: string } {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 14 || bytes.byteLength > 4 + HTTPC_MAX_URL_LENGTH) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Invalid binary shell operation length', 400);
  }
  if (bytes[0] !== 1) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Unsupported shell operation version', 400);
  }
  const methodCode = bytes[1];
  const method: HttpcShellMethod =
    methodCode === 1
      ? 'GET'
      : methodCode === 2
        ? 'HEAD'
        : (() => {
            throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Unsupported binary method code', 400);
          })();
  const declaredLen = (bytes[2] << 8) | bytes[3];
  if (declaredLen !== bytes.byteLength - 4) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Binary operation length mismatch', 400);
  }
  const urlSlice = bytes.subarray(4);
  for (let i = 0; i < urlSlice.length; i++) {
    const c = urlSlice[i];
    if (c < 0x21 || c > 0x7e) {
      throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Invalid ASCII byte in operation URL', 400);
    }
  }
  const decodedUrl = UTF8_DECODER.decode(urlSlice);
  const canonicalUrl = normalizeShellUrl(decodedUrl);
  if (canonicalUrl !== decodedUrl) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Non-canonical URL in binary operation', 400);
  }
  return { method, url: canonicalUrl };
}

// ---------------------------------------------------------------------------
// Exact Integer Hilbert-Ring Mirror Commitment (`geometryForBytes` / `assertGeometry`)
// ---------------------------------------------------------------------------

function hilbertCoord(depth: number, index: number): [number, number] {
  if (depth === 0) return [0, 0];
  const s = 1 << (depth - 1);
  const unit = 1 << (2 * (depth - 1));
  const quarter = Math.floor(index / unit);
  const [x, y] = hilbertCoord(depth - 1, index % unit);
  if (quarter === 0) return [y, x];
  if (quarter === 1) return [x, y + s];
  if (quarter === 2) return [x + s, y + s];
  return [2 * s - 1 - y, s - 1 - x];
}

const RING_CACHE = new Map<number, Array<[number, number]>>();

export function getHilbertMirrorRing(depth = 2): Array<[number, number]> {
  if (!Number.isInteger(depth) || depth < 1 || depth > 5) {
    throw new Error('Invalid Hilbert mirror ring depth');
  }
  const cached = RING_CACHE.get(depth);
  if (cached) return cached;
  const n = 1 << depth;
  const N = 2 * (1 << (2 * depth));
  const coords: Array<[number, number]> = Array.from({ length: N }, (_, j) => {
    if (j < N / 2) {
      return hilbertCoord(depth, j);
    }
    const [x, y] = hilbertCoord(depth, N - 1 - j);
    return [2 * n - 1 - x, y];
  });
  RING_CACHE.set(depth, coords);
  return coords;
}

function verifyRingWinding(depth = 2): [number, number] {
  const coords = getHilbertMirrorRing(depth);
  const N = coords.length;
  const width = 2 * (1 << depth);
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < N; i++) {
    const a = coords[i];
    const b = coords[(i + 1) % N];
    const raw = b[0] - a[0];
    const x = raw === 1 - width ? 1 : raw === width - 1 ? -1 : raw;
    if (Math.abs(x) + Math.abs(b[1] - a[1]) !== 1) {
      throw new Error('Mirror ring adjacency violation');
    }
    dx += x;
    dy += b[1] - a[1];
  }
  if (dx !== width || dy !== 0) {
    throw new Error('Mirror ring winding violation');
  }
  return [1, -1];
}

export function assertMirrorGeometry(s: HttpcMirrorGeometry): void {
  if (!s || !Array.isArray(s.field) || !Array.isArray(s.torsion_numerator) || !Array.isArray(s.drive_numerator)) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror geometry state missing', 400);
  }
  const N = s.field.length;
  const D = 2 * N;
  if (
    s.denominator !== D ||
    s.torsion_numerator.length !== N ||
    s.drive_numerator.length !== N ||
    s.mirror_index !== N - 1 - s.index ||
    s.winding[0] !== 1 ||
    s.winding[1] !== -1 ||
    s.seam_divergence[0] !== -s.seam_divergence[1]
  ) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror ring or seam identity failed', 400);
  }
  const coords = getHilbertMirrorRing(s.depth);
  const pt = coords[s.index];
  const mpt = coords[s.mirror_index];
  if (!pt || !mpt || s.point[0] !== pt[0] || s.point[1] !== pt[1] || s.mirror_point[0] !== mpt[0] || s.mirror_point[1] !== mpt[1]) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Hilbert mirror coordinate identity failed', 400);
  }
  const mt: [number, number] = [0, 0];
  const mk: [number, number] = [0, 0];
  const sum: [number, number] = [0, 0];
  for (let i = 0; i < N; i++) {
    const F = s.field[i];
    const m = s.torsion_numerator[i];
    const k = s.drive_numerator[i];
    for (let d = 0; d < 2; d++) {
      if (!Number.isSafeInteger(F[d]) || !Number.isSafeInteger(m[d]) || !Number.isSafeInteger(k[d])) {
        throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Non-integer mirror field component', 400);
      }
      const sign = d === 0 ? -1 : 1;
      if (sign * s.torsion_numerator[N - 1 - i][d] !== -m[d]) {
        throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror anti-symmetry Mm != -m', 400);
      }
      if (sign * s.drive_numerator[N - 1 - i][d] !== k[d]) {
        throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror symmetry Mk != k', 400);
      }
      if (D * F[d] !== m[d] + k[d] + s.mean_numerator[d]) {
        throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror decomposition D*F != m + k + h', 400);
      }
      sum[d] += F[d];
      mt[d] += m[d];
      mk[d] += k[d];
    }
  }
  if (
    sum[0] * 2 !== s.mean_numerator[0] ||
    sum[1] * 2 !== s.mean_numerator[1] ||
    mt[0] !== 0 ||
    mt[1] !== 0 ||
    mk[0] !== 0 ||
    mk[1] !== 0
  ) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Mirror mean-zero identity failed', 400);
  }
}

export async function computeMirrorGeometry(
  operationBytes: Uint8Array,
  depth = 2
): Promise<HttpcMirrorGeometry> {
  if (!(operationBytes instanceof Uint8Array) || operationBytes.byteLength === 0) {
    throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Operation bytes required for mirror geometry', 400);
  }
  const digestBytes = await sha256Bytes(operationBytes);
  const operationDigest = bytesToHex(digestBytes);
  const N = 2 * (1 << (2 * depth));
  const field: Array<[number, number]> = Array.from({ length: N }, (_, i) => {
    const a = operationBytes[i % operationBytes.length];
    const b = digestBytes[(i * 5) % 32];
    return [a - 128 + (b & 15), (a ^ b) - 128];
  });
  const sum: [number, number] = [0, 0];
  for (const [x, y] of field) {
    sum[0] += x;
    sum[1] += y;
  }
  const G: Array<[number, number]> = field.map(([x, y]) => [N * x - sum[0], N * y - sum[1]]);
  const M: Array<[number, number]> = G.map((_, i) => [-G[N - 1 - i][0], G[N - 1 - i][1]]);
  const torsion: Array<[number, number]> = G.map(([x, y], i) => [x - M[i][0], y - M[i][1]]);
  const drive: Array<[number, number]> = G.map(([x, y], i) => [x + M[i][0], y + M[i][1]]);
  const idx = Number(BigInt('0x' + operationDigest) % BigInt(N));
  const q = Number(BigInt('0x' + operationDigest.slice(0, 8)) % 32767n) + 1;
  const coords = getHilbertMirrorRing(depth);
  const geometry: HttpcMirrorGeometry = {
    depth,
    index: idx,
    mirror_index: N - 1 - idx,
    point: coords[idx],
    mirror_point: coords[N - 1 - idx],
    winding: verifyRingWinding(depth),
    denominator: 2 * N,
    field,
    mean_numerator: [sum[0] * 2, sum[1] * 2],
    torsion_numerator: torsion,
    drive_numerator: drive,
    seam_divergence: [q, -q],
  };
  assertMirrorGeometry(geometry);
  return geometry;
}

export async function computeMirrorCommitmentSha256(operationBytes: Uint8Array): Promise<string> {
  const geometry = await computeMirrorGeometry(operationBytes, 2);
  return sha256HexString(canonicalJson(geometry));
}

// ---------------------------------------------------------------------------
// Merkle Proof Verifier (Quotient Transition Table Commitment)
// ---------------------------------------------------------------------------

async function merkleLeafHash(index: number, value: unknown): Promise<Uint8Array> {
  const payload = UTF8_ENCODER.encode(canonicalJson({ index, value }));
  const buf = new Uint8Array(1 + payload.byteLength);
  buf[0] = 0;
  buf.set(payload, 1);
  return sha256Bytes(buf);
}

async function merkleNodeHash(left: Uint8Array, right: Uint8Array): Promise<Uint8Array> {
  const buf = new Uint8Array(1 + left.byteLength + right.byteLength);
  buf[0] = 1;
  buf.set(left, 1);
  buf.set(right, 1 + left.byteLength);
  return sha256Bytes(buf);
}

export async function verifyMerkleProof(
  root: string,
  count: number,
  proof: HttpcMerkleProof
): Promise<boolean> {
  if (
    !/^[a-f0-9]{64}$/.test(root) ||
    !Number.isInteger(count) ||
    count < 1 ||
    count > 65536 ||
    !proof ||
    !Number.isInteger(proof.index) ||
    proof.index < 0 ||
    proof.index >= count ||
    !Array.isArray(proof.siblings)
  ) {
    return false;
  }
  const expectedDepth = count === 1 ? 0 : Math.ceil(Math.log2(count));
  if (proof.siblings.length !== expectedDepth) {
    return false;
  }
  let h = await merkleLeafHash(proof.index, proof.value);
  let idx = proof.index;
  for (const sib of proof.siblings) {
    if (typeof sib !== 'string' || !/^[a-f0-9]{64}$/.test(sib)) {
      return false;
    }
    const sibBytes = hexToBytes(sib);
    h = (idx & 1) === 1 ? await merkleNodeHash(sibBytes, h) : await merkleNodeHash(h, sibBytes);
    idx >>= 1;
  }
  return bytesToHex(h) === root;
}

// ---------------------------------------------------------------------------
// Blind Single-Use RSA Credential (2048-bit Full-Domain-Hash Blind RSA)
// ---------------------------------------------------------------------------

export function base64UrlToBigInt(b64u: string): bigint {
  return BigInt('0x' + bytesToHex(base64UrlToBytes(b64u)));
}

export function bigIntToBase64Url(value: bigint, byteLen = 256): string {
  if (value < 0n) throw new Error('Negative BigInt');
  let hex = value.toString(16);
  if (hex.length % 2 !== 0) hex = '0' + hex;
  const targetHexLen = byteLen * 2;
  if (hex.length < targetHexLen) {
    hex = hex.padStart(targetHexLen, '0');
  }
  return bytesToBase64Url(hexToBytes(hex));
}

export function bigModPow(base: bigint, exp: bigint, mod: bigint): bigint {
  if (mod <= 0n) throw new Error('Invalid modulus');
  let result = 1n;
  let b = ((base % mod) + mod) % mod;
  let x = exp;
  while (x > 0n) {
    if ((x & 1n) === 1n) {
      result = (result * b) % mod;
    }
    b = (b * b) % mod;
    x >>= 1n;
  }
  return result;
}

function bigGcd(a: bigint, b: bigint): bigint {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

export function bigModInv(a: bigint, mod: bigint): bigint {
  let oldR = ((a % mod) + mod) % mod;
  let r = mod;
  let oldS = 1n;
  let s = 0n;
  while (r !== 0n) {
    const q = oldR / r;
    [oldR, r] = [r, oldR - q * r];
    [oldS, s] = [s, oldS - q * s];
  }
  if (oldR !== 1n) {
    throw new Error('Modular inverse does not exist');
  }
  return ((oldS % mod) + mod) % mod;
}

/**
 * 2048-bit Full-Domain-Hash: 8 blocks of SHA-256(domain || '\n' || uint32be(i) || message),
 * top two bits cleared so 0 < FDH(m) < n strictly for any 2048-bit RSA modulus n.
 */
export async function rsaFullDomainHash(domain: string, messageBytes: Uint8Array): Promise<bigint> {
  const prefix = UTF8_ENCODER.encode(`${domain}\n`);
  const out = new Uint8Array(256);
  const input = new Uint8Array(prefix.byteLength + 4 + messageBytes.byteLength);
  input.set(prefix, 0);
  input.set(messageBytes, prefix.byteLength + 4);
  for (let i = 0; i < 8; i++) {
    input[prefix.byteLength] = (i >>> 24) & 0xff;
    input[prefix.byteLength + 1] = (i >>> 16) & 0xff;
    input[prefix.byteLength + 2] = (i >>> 8) & 0xff;
    input[prefix.byteLength + 3] = i & 0xff;
    const block = await sha256Bytes(input);
    out.set(block, i * 32);
  }
  out[0] &= 0x3f;
  out[255] |= 0x01;
  return BigInt('0x' + bytesToHex(out));
}

export interface HttpcBlindedTicketSession {
  blinded: string;
  blindedSha256: string;
  finalize: (blindSignatureB64Url: string) => Promise<HttpcUnblindedTicket>;
}

export async function blindRsaPrepare(
  publicKey: HttpcBlindPublicKey,
  ticketPayload: HttpcTicketPayload
): Promise<HttpcBlindedTicketSession> {
  const n = base64UrlToBigInt(publicKey.n);
  const e = base64UrlToBigInt(publicKey.e);
  const payloadBytes = UTF8_ENCODER.encode(canonicalJson(ticketPayload));
  const m = await rsaFullDomainHash(HTTPC_TICKET_DOMAIN, payloadBytes);

  let r = 0n;
  for (let attempt = 0; attempt < 16; attempt++) {
    const rand = new Uint8Array(128);
    crypto.getRandomValues(rand);
    rand[0] |= 0x01;
    rand[127] |= 0x01;
    const candidate = BigInt('0x' + bytesToHex(rand)) % n;
    if (candidate > 1n && bigGcd(candidate, n) === 1n) {
      r = candidate;
      break;
    }
  }
  if (r <= 1n) {
    throw new Error('Failed to sample invertible blinding factor');
  }

  const rPowE = bigModPow(r, e, n);
  const blindedInt = (m * rPowE) % n;
  const blinded = bigIntToBase64Url(blindedInt, 256);
  const blindedSha256 = await sha256HexBytes(base64UrlToBytes(blinded));
  const rInv = bigModInv(r, n);

  let finalized = false;
  return {
    blinded,
    blindedSha256,
    async finalize(blindSignatureB64Url: string): Promise<HttpcUnblindedTicket> {
      if (finalized) {
        throw new HttpcAirgapError('HTTPC_SEAM_REJECTED', 'Blinded ticket already finalized', 400);
      }
      finalized = true;
      const blindSig = base64UrlToBigInt(blindSignatureB64Url);
      if (blindSig <= 0n || blindSig >= n) {
        throw new HttpcAirgapError('HTTPC_PROOF_INVALID', 'Blind signature out of range', 403);
      }
      const sig = (blindSig * rInv) % n;
      if (bigModPow(sig, e, n) !== m) {
        throw new HttpcAirgapError(
          'HTTPC_PROOF_INVALID',
          'Unblinded credential failed RSA verification against issuer key',
          403
        );
      }
      return {
        payload: ticketPayload,
        signature: bigIntToBase64Url(sig, 256),
      };
    },
  };
}

export async function verifyBlindRsaSignature(
  publicKey: HttpcBlindPublicKey,
  ticketPayload: HttpcTicketPayload,
  signatureB64Url: string
): Promise<boolean> {
  try {
    const n = base64UrlToBigInt(publicKey.n);
    const e = base64UrlToBigInt(publicKey.e);
    const sig = base64UrlToBigInt(signatureB64Url);
    if (sig <= 0n || sig >= n) return false;
    const payloadBytes = UTF8_ENCODER.encode(canonicalJson(ticketPayload));
    const m = await rsaFullDomainHash(HTTPC_TICKET_DOMAIN, payloadBytes);
    return bigModPow(sig, e, n) === m;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// ECDSA P-256 Receipt & Proof Verification
// ---------------------------------------------------------------------------

async function verifyEcdsaReceipt(
  publicKeyJwk: JsonWebKey,
  domain: string,
  body: unknown,
  signatureB64Url: string
): Promise<boolean> {
  try {
    const key = await crypto.subtle.importKey(
      'jwk',
      publicKeyJwk,
      { name: 'ECDSA', namedCurve: 'P-256' },
      false,
      ['verify']
    );
    const sigBytes = base64UrlToBytes(signatureB64Url);
    const ownedSig = new Uint8Array(sigBytes.byteLength);
    ownedSig.set(sigBytes);
    const msgBytes = UTF8_ENCODER.encode(`${domain}\n${canonicalJson(body)}`);
    const ownedMsg = new Uint8Array(msgBytes.byteLength);
    ownedMsg.set(msgBytes);
    return await crypto.subtle.verify(
      { name: 'ECDSA', hash: 'SHA-256' },
      key,
      ownedSig,
      ownedMsg
    );
  } catch {
    return false;
  }
}

export async function verifyQuotientTransitionReceipt(
  config: HttpcAuthorityConfig,
  blindedSha256: string,
  blindSignatureB64Url: string,
  receipt: HttpcQuotientTransitionReceipt
): Promise<boolean> {
  if (!receipt || !receipt.body || typeof receipt.signature !== 'string') return false;
  const b = receipt.body;
  const blindSigSha = await sha256HexBytes(base64UrlToBytes(blindSignatureB64Url));
  if (
    b.domain !== HTTPC_ISSUE_RECEIPT_DOMAIN ||
    b.policy_root !== config.policyRoot ||
    b.blinded_sha256 !== blindedSha256 ||
    b.blind_signature_sha256 !== blindSigSha ||
    b.action !== 4 + config.scopeIndex ||
    !b.proof ||
    b.proof.index !== b.from
  ) {
    return false;
  }
  const row = b.proof.value;
  if (!Array.isArray(row) || !Array.isArray(row[b.action])) return false;
  const [decision, nextClass] = row[b.action];
  if (decision !== 2 || nextClass !== b.to) return false;

  const merkleOk = await verifyMerkleProof(config.policyRoot, config.policyCount, b.proof);
  if (!merkleOk) return false;

  return verifyEcdsaReceipt(
    config.receiptPublicKeyJwk,
    HTTPC_ISSUE_RECEIPT_DOMAIN,
    b,
    receipt.signature
  );
}

export async function verifyShellContentProof(params: {
  config: HttpcAuthorityConfig;
  expectedIntentSha256: string;
  expectedOperationSha256: string;
  expectedMirrorSha256: string;
  expectedTicketNonce: string;
  bodyBytes: Uint8Array;
  proof: HttpcContentProof;
}): Promise<boolean> {
  const { config, proof, bodyBytes } = params;
  if (!proof || !proof.body || typeof proof.signature !== 'string') return false;
  const b = proof.body;
  if (
    b.schema !== HTTPC_PROOF_SCHEMA ||
    b.audience !== config.audience ||
    b.epoch !== config.epoch ||
    b.scope !== config.scope ||
    b.quotient_policy_root !== config.policyRoot ||
    b.intent_sha256 !== params.expectedIntentSha256 ||
    b.operation_sha256 !== params.expectedOperationSha256 ||
    b.mirror_sha256 !== params.expectedMirrorSha256 ||
    b.ticket_nonce !== params.expectedTicketNonce ||
    b.byte_length !== bodyBytes.byteLength
  ) {
    return false;
  }
  const actualBodySha = await sha256HexBytes(bodyBytes);
  if (b.body_sha256 !== actualBodySha) {
    return false;
  }
  const expectedCommitment = await sha256HexString(
    canonicalJson({
      body_sha256: b.body_sha256,
      byte_length: b.byte_length,
      content_type: b.content_type,
      final_url: b.final_url,
      method: b.method,
      status: b.status,
      url: b.url,
    })
  );
  if (b.content_commitment_sha256 !== expectedCommitment) {
    return false;
  }
  return verifyEcdsaReceipt(config.receiptPublicKeyJwk, HTTPC_PROOF_SCHEMA, b, proof.signature);
}

// ---------------------------------------------------------------------------
// Origin / Credentials Resolution (Same-Origin Computer + Cross-Origin Visualizer)
// ---------------------------------------------------------------------------

function readBrowserLocation(): { origin: string; href: string; hostname: string } | null {
  const loc = (globalThis as { location?: { origin?: string; href?: string; hostname?: string } })
    .location;
  if (!loc || typeof loc.origin !== 'string' || typeof loc.href !== 'string') {
    return null;
  }
  return {
    origin: loc.origin,
    href: loc.href,
    hostname: typeof loc.hostname === 'string' ? loc.hostname.toLowerCase() : '',
  };
}

export function resolveHttpcGatewayOrigin(explicit?: string): string {
  if (explicit) return explicit.replace(/\/$/, '');
  const loc = readBrowserLocation();
  if (loc) {
    if (
      loc.hostname === 'computer.aquariuslab.org' ||
      loc.hostname === '127.0.0.1' ||
      loc.hostname === 'localhost'
    ) {
      return loc.origin.replace(/\/$/, '');
    }
  }
  return HTTPC_DEFAULT_GATEWAY_ORIGIN;
}

export function buildSignInRedirectUrl(
  currentHref?: string,
  accountOrigin: string = HTTPC_DEFAULT_ACCOUNT_ORIGIN
): string {
  const base = accountOrigin.replace(/\/$/, '');
  const loc = readBrowserLocation();
  const next = currentHref || loc?.href || '';
  if (next && /^https:\/\/([a-z0-9-]+\.)*aquariuslab\.org(\/|$)/i.test(next)) {
    return `${base}/signin?next=${encodeURIComponent(next)}`;
  }
  return `${base}/signin`;
}

type HttpcCredentialsMode = 'same-origin' | 'include';

function resolveCredentialsMode(gatewayOrigin: string): HttpcCredentialsMode {
  const loc = readBrowserLocation();
  if (loc && loc.origin.replace(/\/$/, '') === gatewayOrigin.replace(/\/$/, '')) {
    return 'same-origin';
  }
  return 'include';
}

function withCredentials(
  init: Record<string, unknown>,
  credentials: HttpcCredentialsMode
): RequestInit {
  return { ...init, credentials } as RequestInit;
}

function makeGuestSessionState(
  gatewayOrigin: string,
  accountOrigin: string,
  currentHref?: string,
  checkedAt: number | null = null
): HttpcSessionState {
  return {
    authenticated: false,
    email: null,
    accountId: null,
    expiresAt: null,
    airgapMode: 'guest-offline',
    statusLabel: HTTPC_GUEST_STATUS_LABEL,
    signInUrl: buildSignInRedirectUrl(currentHref, accountOrigin),
    accountOrigin,
    gatewayOrigin,
    checkedAt,
  };
}

export async function probeHttpcSession(opts: HttpcTransportOptions = {}): Promise<HttpcSessionState> {
  const gatewayOrigin = resolveHttpcGatewayOrigin(opts.gatewayOrigin);
  const accountOrigin = (opts.accountOrigin || HTTPC_DEFAULT_ACCOUNT_ORIGIN).replace(/\/$/, '');
  const fetchFn = opts.fetchFn ?? fetch.bind(globalThis);
  const now = Date.now();

  try {
    const resp = await fetchFn(
      `${gatewayOrigin}/api/me`,
      withCredentials(
        {
          method: 'GET',
          cache: 'no-store',
          headers: { accept: 'application/json' },
        },
        resolveCredentialsMode(gatewayOrigin)
      )
    );
    if (!resp.ok) {
      return makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, now);
    }
    const data = (await resp.json().catch(() => ({}))) as {
      authenticated?: boolean;
      email?: string;
      accountId?: string;
      expiresAt?: number;
      accountOrigin?: string;
    };
    const resolvedAccountOrigin = (data.accountOrigin || accountOrigin).replace(/\/$/, '');
    if (data.authenticated === true && typeof data.email === 'string' && data.email) {
      return {
        authenticated: true,
        email: data.email,
        accountId: typeof data.accountId === 'string' ? data.accountId : null,
        expiresAt: typeof data.expiresAt === 'number' ? data.expiresAt : null,
        airgapMode: 'httpc-authenticated',
        statusLabel: HTTPC_AUTHENTICATED_STATUS_LABEL,
        signInUrl: buildSignInRedirectUrl(opts.currentHref, resolvedAccountOrigin),
        accountOrigin: resolvedAccountOrigin,
        gatewayOrigin,
        checkedAt: now,
      };
    }
    return makeGuestSessionState(gatewayOrigin, resolvedAccountOrigin, opts.currentHref, now);
  } catch {
    return makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, now);
  }
}

// ---------------------------------------------------------------------------
// Shell Command Parser (`netget`, `httpc`, `curl`)
// ---------------------------------------------------------------------------

function splitShellArgs(line: string): string[] {
  const args: string[] = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (cur.length > 0) {
        args.push(cur);
        cur = '';
      }
      continue;
    }
    cur += ch;
  }
  if (cur.length > 0) args.push(cur);
  return args;
}

export function parseHttpcShellCommand(rawLine: string): ParsedHttpcShellCommand | null {
  const trimmed = rawLine.trim();
  if (!trimmed) return null;
  const tokens = splitShellArgs(trimmed);
  if (tokens.length === 0) return null;

  const cmd = tokens[0].toLowerCase();
  if (cmd !== 'netget' && cmd !== 'httpc' && cmd !== 'curl') {
    return null;
  }

  let method: HttpcShellMethod = 'GET';
  let includeHeaders = false;
  let showProof = cmd === 'httpc';
  let url: string | null = null;

  const rest = tokens.slice(1);
  if (cmd === 'httpc' && rest[0]?.toLowerCase() === 'status') {
    return {
      tool: 'httpc',
      action: 'status',
      method: 'GET',
      url: null,
      includeHeaders: false,
      showProof: true,
      rawLine: trimmed,
    };
  }
  if (rest.length === 0 || rest.includes('-h') || rest.includes('--help')) {
    return {
      tool: cmd,
      action: 'help',
      method: 'GET',
      url: null,
      includeHeaders: false,
      showProof,
      rawLine: trimmed,
    };
  }

  for (let i = 0; i < rest.length; i++) {
    const tok = rest[i];
    const lower = tok.toLowerCase();
    if (cmd === 'httpc' && i === 0 && (lower === 'get' || lower === 'head')) {
      method = lower === 'head' ? 'HEAD' : 'GET';
      continue;
    }
    if (tok === '-I' || tok === '--head') {
      method = 'HEAD';
      includeHeaders = true;
      continue;
    }
    if (tok === '-i' || tok === '--include') {
      includeHeaders = true;
      continue;
    }
    if (tok === '--proof' || tok === '-v' || tok === '--verbose') {
      showProof = true;
      continue;
    }
    if (tok === '-X' || tok === '--request') {
      const next = (rest[i + 1] || '').toUpperCase();
      if (next === 'HEAD') method = 'HEAD';
      else if (next === 'GET') method = 'GET';
      i++;
      continue;
    }
    if (/^-[fsSLk]+$/.test(tok)) {
      if (tok.includes('I')) {
        method = 'HEAD';
        includeHeaders = true;
      }
      continue;
    }
    if (!tok.startsWith('-') && !url) {
      url = /^https?:\/\//i.test(tok) ? tok : `https://${tok}`;
    }
  }

  return {
    tool: cmd,
    action: url ? 'exec' : 'help',
    method,
    url,
    includeHeaders,
    showProof,
    rawLine: trimmed,
  };
}

// ---------------------------------------------------------------------------
// High-Level Stateful Transport Factory
// ---------------------------------------------------------------------------

export function createHttpcShellTransport(opts: HttpcTransportOptions = {}): HttpcShellTransport {
  const gatewayOrigin = resolveHttpcGatewayOrigin(opts.gatewayOrigin);
  let accountOrigin = (opts.accountOrigin || HTTPC_DEFAULT_ACCOUNT_ORIGIN).replace(/\/$/, '');
  const fetchFn = opts.fetchFn ?? fetch.bind(globalThis);
  const credentials = resolveCredentialsMode(gatewayOrigin);

  let state: HttpcSessionState = makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref);
  let cachedConfig: HttpcAuthorityConfig | null = null;
  const listeners = new Set<(next: HttpcSessionState) => void>();

  const emit = (next: HttpcSessionState) => {
    state = next;
    accountOrigin = next.accountOrigin;
    for (const listener of listeners) {
      try {
        listener(state);
      } catch {
        // isolate subscriber errors
      }
    }
  };

  const refreshSession = async (): Promise<HttpcSessionState> => {
    const next = await probeHttpcSession({
      gatewayOrigin,
      accountOrigin,
      fetchFn,
      currentHref: opts.currentHref,
    });
    if (!next.authenticated) {
      cachedConfig = null;
    }
    emit(next);
    return next;
  };

  const signOut = async (): Promise<HttpcSessionState> => {
    try {
      await fetchFn(
        `${gatewayOrigin}/signout`,
        withCredentials(
          {
            method: 'POST',
            cache: 'no-store',
          },
          credentials
        )
      );
    } catch {
      // still clear local session state
    }
    cachedConfig = null;
    const guest = makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, Date.now());
    emit(guest);
    return guest;
  };

  const loadConfig = async (signal?: AbortSignal): Promise<HttpcAuthorityConfig> => {
    if (cachedConfig) return cachedConfig;
    const resp = await fetchFn(
      `${gatewayOrigin}/api/httpc/config`,
      withCredentials(
        {
          method: 'GET',
          cache: 'no-store',
          headers: { accept: 'application/json' },
          signal,
        },
        credentials
      )
    );
    if (resp.status === 401) {
      const body = (await resp.json().catch(() => ({}))) as { error?: string; signInUrl?: string };
      emit(makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, Date.now()));
      throw new HttpcAirgapError(
        HTTPC_AIRGAP_AUTH_REQUIRED,
        body.error || 'Email sign-in is required for httpc shell internet access.',
        401,
        { signInUrl: body.signInUrl || state.signInUrl }
      );
    }
    if (!resp.ok) {
      throw new HttpcAirgapError(
        'HTTPC_UPSTREAM_FAILED',
        `Failed to load httpc authority config (HTTP ${resp.status})`,
        resp.status
      );
    }
    const cfg = (await resp.json()) as HttpcAuthorityConfig;
    if (
      cfg.schema !== 'httpc.shell.config.v1' ||
      !cfg.blindPublicKey?.n ||
      !cfg.blindPublicKey?.e ||
      !/^[a-f0-9]{64}$/.test(cfg.policyRoot)
    ) {
      throw new HttpcAirgapError('HTTPC_PROOF_INVALID', 'Invalid httpc authority config', 502);
    }
    cachedConfig = cfg;
    return cfg;
  };

  const exec = async (req: HttpcShellExecRequest): Promise<HttpcShellExecResult> => {
    const method: HttpcShellMethod = req.method ?? 'GET';
    const normalizedUrl = normalizeShellUrl(req.url);

    // 0. Strict client-side guest airgap gate: fail closed deterministically with
    //    401 HTTPC_AIRGAP_AUTH_REQUIRED before attempting /api/httpc/config
    //    (even on static preview hosts where no Worker routes are mounted).
    if (!state.authenticated) {
      if (state.checkedAt === null) {
        await refreshSession();
      }
      if (!state.authenticated) {
        throw new HttpcAirgapError(
          HTTPC_AIRGAP_AUTH_REQUIRED,
          'Email sign-in is required for httpc-airgapped shell internet access.',
          401,
          { signInUrl: state.signInUrl }
        );
      }
    }

    // 1. Load pinned authority config (also fails closed 401 HTTPC_AIRGAP_AUTH_REQUIRED server-side)
    const config = await loadConfig(req.signal);

    // 2. Encode binary operation + exact integer Hilbert-ring mirror commitment
    const opBytes = encodeShellOperation(method, normalizedUrl);
    const [operationSha256, mirrorSha256] = await Promise.all([
      sha256HexBytes(opBytes),
      computeMirrorCommitmentSha256(opBytes),
    ]);

    const intent: HttpcShellIntent = {
      schema: HTTPC_SHELL_SCHEMA,
      audience: config.audience,
      epoch: config.epoch,
      scope: config.scope,
      method,
      url: normalizedUrl,
      operation_sha256: operationSha256,
      mirror_sha256: mirrorSha256,
    };
    const intentSha256 = await sha256HexString(canonicalJson(intent));

    // 3. Prepare blinded single-use credential (issuer never sees URL, method, or nonce)
    const nowSec = Math.floor(Date.now() / 1000);
    const ticketPayload: HttpcTicketPayload = {
      domain: HTTPC_TICKET_DOMAIN,
      audience: config.audience,
      epoch: config.epoch,
      scope: config.scope,
      expires: nowSec + 120,
      nonce: randomHex(32),
      intent_sha256: intentSha256,
    };
    const blindSession = await blindRsaPrepare(config.blindPublicKey, ticketPayload);

    // 4. Request blind signature + conjugate quotient transition receipt from issuer
    const issueResp = await fetchFn(
      `${gatewayOrigin}/api/httpc/issue`,
      withCredentials(
        {
          method: 'POST',
          cache: 'no-store',
          headers: { 'content-type': 'application/json', accept: 'application/json' },
          body: JSON.stringify({
            epoch: config.epoch,
            scope: config.scope,
            blinded: blindSession.blinded,
          }),
          signal: req.signal,
        },
        credentials
      )
    );
    if (issueResp.status === 401) {
      cachedConfig = null;
      emit(makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, Date.now()));
      const errBody = (await issueResp.json().catch(() => ({}))) as { error?: string; signInUrl?: string };
      throw new HttpcAirgapError(
        HTTPC_AIRGAP_AUTH_REQUIRED,
        errBody.error || 'Email sign-in is required for httpc shell internet access.',
        401,
        { signInUrl: errBody.signInUrl || state.signInUrl }
      );
    }
    if (!issueResp.ok) {
      const errBody = (await issueResp.json().catch(() => ({}))) as {
        code?: HttpcAirgapErrorCode;
        error?: string;
      };
      throw new HttpcAirgapError(
        errBody.code || (issueResp.status === 429 ? 'HTTPC_RATE_LIMITED' : 'HTTPC_QUOTIENT_DENIED'),
        errBody.error || `httpc issuer rejected credential request (HTTP ${issueResp.status})`,
        issueResp.status
      );
    }
    const issueData = (await issueResp.json()) as HttpcIssueResponse;

    // 5. Independently verify conjugate quotient transition Merkle proof G(pi(s), a) = (2, pi(t))
    const transitionOk = await verifyQuotientTransitionReceipt(
      config,
      blindSession.blindedSha256,
      issueData.blindSignature,
      issueData.receipt
    );
    if (!transitionOk) {
      throw new HttpcAirgapError(
        'HTTPC_PROOF_INVALID',
        'Conjugate quotient transition Merkle receipt failed independent verification',
        502
      );
    }

    // 6. Unblind single-use credential locally
    const ticket = await blindSession.finalize(issueData.blindSignature);

    // 7. Execute through mathematically airgapped gateway with binary operation + blind ticket
    const execResp = await fetchFn(
      `${gatewayOrigin}/api/httpc/exec`,
      withCredentials(
        {
          method: 'POST',
          cache: 'no-store',
          headers: { 'content-type': 'application/json', accept: 'application/json' },
          body: JSON.stringify({
            intent,
            operation: bytesToBase64Url(opBytes),
            ticket,
          }),
          signal: req.signal,
        },
        credentials
      )
    );
    if (execResp.status === 401) {
      cachedConfig = null;
      emit(makeGuestSessionState(gatewayOrigin, accountOrigin, opts.currentHref, Date.now()));
      const errBody = (await execResp.json().catch(() => ({}))) as { error?: string; signInUrl?: string };
      throw new HttpcAirgapError(
        HTTPC_AIRGAP_AUTH_REQUIRED,
        errBody.error || 'Email sign-in is required for httpc shell internet access.',
        401,
        { signInUrl: errBody.signInUrl || state.signInUrl }
      );
    }
    if (!execResp.ok) {
      const errBody = (await execResp.json().catch(() => ({}))) as {
        code?: HttpcAirgapErrorCode;
        error?: string;
        detail?: string;
      };
      throw new HttpcAirgapError(
        errBody.code || 'HTTPC_UPSTREAM_FAILED',
        errBody.error || `httpc gateway rejected request (HTTP ${execResp.status})`,
        execResp.status,
        { detail: errBody.detail }
      );
    }

    const payload = (await execResp.json()) as {
      ok: boolean;
      status: number;
      statusText: string;
      method: HttpcShellMethod;
      url: string;
      finalUrl: string;
      contentType: string;
      headers: Record<string, string>;
      bodyBase64Url: string;
      byteLength: number;
      truncated: boolean;
      proof: HttpcContentProof;
    };

    const bodyBytes = payload.bodyBase64Url ? base64UrlToBytes(payload.bodyBase64Url) : new Uint8Array(0);

    // 8. Independently verify returned content-hash proof before delivering bytes to guest shell
    const proofOk = await verifyShellContentProof({
      config,
      expectedIntentSha256: intentSha256,
      expectedOperationSha256: operationSha256,
      expectedMirrorSha256: mirrorSha256,
      expectedTicketNonce: ticket.payload.nonce,
      bodyBytes,
      proof: payload.proof,
    });
    if (!proofOk) {
      throw new HttpcAirgapError(
        'HTTPC_PROOF_INVALID',
        'Gateway response failed independent content-hash & signature verification',
        502
      );
    }

    const bodyText = UTF8_LOOSE_DECODER.decode(bodyBytes);
    return {
      ok: payload.ok,
      status: payload.status,
      statusText: payload.statusText,
      method: payload.method,
      url: payload.url,
      finalUrl: payload.finalUrl,
      contentType: payload.contentType,
      headers: payload.headers || {},
      body: bodyText,
      bodyBytes,
      byteLength: bodyBytes.byteLength,
      truncated: Boolean(payload.truncated),
      verified: true,
      proof: payload.proof,
      quotientTransition: {
        from: issueData.receipt.body.from,
        to: issueData.receipt.body.to,
        action: issueData.receipt.body.action,
        policyRoot: issueData.receipt.body.policy_root,
      },
    };
  };

  const tryHandleShellCommand = async (commandLine: string): Promise<HttpcShellCommandOutcome> => {
    const parsed = parseHttpcShellCommand(commandLine);
    if (!parsed) {
      return { handled: false, exitCode: 0, stdout: '', stderr: '' };
    }

    if (parsed.action === 'help') {
      return {
        handled: true,
        exitCode: 0,
        stdout: [
          'httpc shell internet bridge (mathematical airgap)',
          '  netget <url>          GET <url> with blind credential + mirror commitment + content proof',
          '  netget -I <url>       HEAD <url> headers + proof',
          '  netget --proof <url>  GET <url> and print quotient/content proof hashes',
          '  httpc status          show current guest airgap or signed-in httpc session state',
          '  curl [-I] <url>       alias routed through httpc airgap',
        ].join('\r\n'),
        stderr: '',
      };
    }

    if (parsed.action === 'status') {
      const current = await refreshSession();
      const lines = current.authenticated
        ? [
            `mode:   ${HTTPC_AUTHENTICATED_STATUS_LABEL}`,
            `email:  ${current.email}`,
            `bridge: ${current.gatewayOrigin}/api/httpc/exec`,
            `policy: GET/HEAD only · blind single-use credential · RFC1918/metadata SSRF block`,
          ]
        : [
            `mode:   ${HTTPC_GUEST_STATUS_LABEL}`,
            `code:   ${HTTPC_AIRGAP_AUTH_REQUIRED} (HTTP 401)`,
            `local:  full particle compute, Linux boot, and BIOS OS sideloading active`,
            `signin: ${current.signInUrl}`,
          ];
      return {
        handled: true,
        exitCode: 0,
        stdout: lines.join('\r\n'),
        stderr: '',
        authRequired: !current.authenticated,
        signInUrl: current.signInUrl,
      };
    }

    if (!parsed.url) {
      return {
        handled: true,
        exitCode: 2,
        stdout: '',
        stderr: `${parsed.tool}: missing URL`,
      };
    }

    try {
      const result = await exec({ method: parsed.method, url: parsed.url });
      const parts: string[] = [];
      if (parsed.includeHeaders) {
        parts.push(`HTTP ${result.status} ${result.statusText}`);
        for (const [k, v] of Object.entries(result.headers)) {
          parts.push(`${k}: ${v}`);
        }
        parts.push('');
      }
      if (parsed.method !== 'HEAD' && result.body) {
        parts.push(result.body.replace(/\r?\n/g, '\r\n'));
      }
      if (parsed.showProof) {
        parts.push(
          `\r\n[httpc proof verified] status=${result.status} bytes=${result.byteLength}` +
            ` quotient=${result.quotientTransition.from}->${result.quotientTransition.to}` +
            ` mirror=${result.proof.body.mirror_sha256.slice(0, 16)}` +
            ` body_sha256=${result.proof.body.body_sha256.slice(0, 16)}`
        );
      }
      return {
        handled: true,
        exitCode: result.ok ? 0 : 22,
        stdout: parts.join('\r\n'),
        stderr: '',
        result,
      };
    } catch (err) {
      if (err instanceof HttpcAirgapError && err.code === HTTPC_AIRGAP_AUTH_REQUIRED) {
        return {
          handled: true,
          exitCode: 7,
          stdout: '',
          stderr: [
            `[httpc airgap] 401 ${HTTPC_AIRGAP_AUTH_REQUIRED}: guest sessions are strictly offline.`,
            `Local particle compute and BIOS OS sideloading require no account.`,
            `Sign in with email to unlock httpc-airgapped shell internet: ${err.signInUrl || state.signInUrl}`,
          ].join('\r\n'),
          authRequired: true,
          signInUrl: err.signInUrl || state.signInUrl,
        };
      }
      const msg = err instanceof Error ? err.message : String(err);
      const code = err instanceof HttpcAirgapError ? err.code : 'HTTPC_UPSTREAM_FAILED';
      return {
        handled: true,
        exitCode: 1,
        stdout: '',
        stderr: `[httpc airgap] ${code}: ${msg}`,
      };
    }
  };

  return {
    getState: () => state,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    refreshSession,
    signOut,
    exec,
    tryHandleShellCommand,
  };
}
