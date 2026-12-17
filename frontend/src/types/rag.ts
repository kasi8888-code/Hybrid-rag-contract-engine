export type SearchMode = 'hybrid' | 'dense' | 'bm25';

export type DocumentStatus = 'pending' | 'processing' | 'indexed' | 'failed';

export interface DocumentRecord {
  id: string;
  doc_id: string;
  filename: string;
  content_type: string | null;
  file_size_bytes: number;
  status: DocumentStatus | string;
  page_count: number | null;
  chunk_count: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
}

export interface HealthStatus {
  status: string;
  collection: string;
  points_count: number;
}

export interface RetrievedChunk {
  citation_index: number;
  chunk_id: string;
  doc_id: string;
  filename: string | null;
  section_title: string;
  page_num: number;
  text: string;
  score: number;
  score_type: 'rerank' | 'dense' | 'bm25';
  dense_score: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface ChatTelemetry {
  search_mode: SearchMode;
  routing_strategy: string | null;
  retrieval_latency_ms: number;
  rerank_latency_ms: number | null;
  llm_latency_ms: number | null;
  total_latency_ms: number;
  model_name: string | null;
  cited_indices: number[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  searchMode: SearchMode;
  docId: string | null;
  chunks: RetrievedChunk[];
  citedIndices: number[];
  telemetry?: ChatTelemetry;
  routingStrategy?: string | null;
  retrievalLatencyMs?: number;
  rerankLatencyMs?: number | null;
  isStreaming?: boolean;
  error?: string | null;
  createdAt: string;
}
