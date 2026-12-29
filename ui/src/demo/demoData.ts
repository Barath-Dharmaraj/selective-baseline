import type { AppState, BatchDetailResponse, BenchmarksPayload, VerificationResponse } from '../types';
import rawRun from './recorded_run.json';

export interface RecordedFrame {
  step: number;
  label: string;
  state: AppState;
  verifyStandard: VerificationResponse | null;
  verifyAudit: VerificationResponse | null;
}

export interface RecordedRun {
  recordedAtIso: string;
  initialFrameIndex: number;
  frames: RecordedFrame[];
  batchDetails: Record<string, BatchDetailResponse>;
  benchmarks: BenchmarksPayload;
  benchmarksCsv: string;
}

export const IS_DEMO_MODE = import.meta.env.MODE === 'demo';
export const RECORDED_RUN = rawRun as unknown as RecordedRun;
