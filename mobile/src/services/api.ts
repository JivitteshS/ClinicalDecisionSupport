/**
 * API service — talks to the FastAPI backend (backend/api.py).
 * Base URL is stored in AsyncStorage so the Settings screen can update it
 * without a rebuild (useful when switching between WiFi networks on mobile).
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import { Platform } from 'react-native';

// web → localhost (same machine), Android emulator → 10.0.2.2, real device → set in Settings
const DEFAULT_BASE_URL =
  Platform.OS === 'web' ? 'http://localhost:8000' : 'http://10.0.2.2:8000';
const BASE_URL_KEY     = '@cds:api_base_url';

export async function getBaseUrl(): Promise<string> {
  return (await AsyncStorage.getItem(BASE_URL_KEY)) ?? DEFAULT_BASE_URL;
}

export async function setBaseUrl(url: string): Promise<void> {
  await AsyncStorage.setItem(BASE_URL_KEY, url.replace(/\/$/, ''));
}

// ── Response types (match backend/api.py AskResponse) ────────────────────────

export interface Passage {
  page:           number;
  classification: string | null;
  text:           string;
  rerank_score:   number;
}

export interface AskResponse {
  question:       string;
  classification: string;   // e.g. "SEVERE PNEUMONIA OR VERY SEVERE DISEASE"
  key_signs:      string;   // verbatim from IMCI passages
  action:         string;   // treatment / referral instruction
  citation:       string;   // e.g. "[p6: SEVERE PNEUMONIA OR VERY SEVERE DISEASE]"
  raw_answer:     string;   // full unstructured model output (for debugging)
  passages:       Passage[];
  latency_s:      number;
}

export interface HealthStatus {
  status:     string;
  chunks:     number;
  deployment: string;
}

// ── HTTP helpers ──────────────────────────────────────────────────────────────

async function post<T>(path: string, body: object): Promise<T> {
  const base = await getBaseUrl();
  const res  = await fetch(`${base}${path}`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text.slice(0, 200)}`);
  }
  return res.json() as Promise<T>;
}

async function get<T>(path: string): Promise<T> {
  const base = await getBaseUrl();
  const res  = await fetch(`${base}${path}`);
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.json() as Promise<T>;
}

// ── Public API ────────────────────────────────────────────────────────────────

export const askQuestion    = (question: string): Promise<AskResponse> =>
  post<AskResponse>('/ask', { question });

export const checkHealth    = (): Promise<HealthStatus> =>
  get<HealthStatus>('/health');

export const getSuggestions = (): Promise<{ questions: string[] }> =>
  get('/suggestions');
