import type { ChatTelemetry, DocumentRecord, HealthStatus, RetrievedChunk, SearchMode } from '../types/rag';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '/api';

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data?.detail === 'string') return data.detail;
  } catch {
    // ignore non-JSON error body
  }
  return `Request failed (${response.status} ${response.statusText})`;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function listDocuments(limit = 50): Promise<DocumentRecord[]> {
  const res = await fetch(`${API_BASE}/documents?limit=${limit}`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function getDocumentStatus(docId: string): Promise<DocumentRecord> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function uploadDocument(file: File): Promise<DocumentRecord> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function deleteDocument(docId: string): Promise<{
  doc_id: string;
  deleted: boolean;
  qdrant_deleted: boolean;
  file_deleted: boolean;
}> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export interface StreamChatParams {
  query: string;
  docId: string | null;
  searchMode: SearchMode;
  topK?: number;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
  signal?: AbortSignal;
}

export interface StreamChatCallbacks {
  onRetrieval: (payload: {
    search_mode: SearchMode;
    routing_strategy: string | null;
    retrieval_latency_ms: number;
    rerank_latency_ms: number | null;
    chunks: RetrievedChunk[];
  }) => void;
  onToken: (delta: string) => void;
  onDone: (telemetry: ChatTelemetry) => void;
}

export async function streamChat(
  params: StreamChatParams,
  callbacks: StreamChatCallbacks,
): Promise<void> {
  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query: params.query,
      doc_id: params.docId,
      search_mode: params.searchMode,
      top_k: params.topK ?? 5,
      history: params.history,
    }),
    signal: params.signal,
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  if (!res.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const processBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawJson = dataLines.join('\n');
    const parsed = JSON.parse(rawJson);

    if (eventName === 'retrieval') {
      callbacks.onRetrieval(parsed);
    } else if (eventName === 'token') {
      if (typeof parsed.delta === 'string') {
        callbacks.onToken(parsed.delta);
      }
    } else if (eventName === 'done') {
      callbacks.onDone(parsed);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundaryIdx = buffer.indexOf('\n\n');
    while (boundaryIdx !== -1) {
      const block = buffer.slice(0, boundaryIdx);
      buffer = buffer.slice(boundaryIdx + 2);
      processBlock(block);
      boundaryIdx = buffer.indexOf('\n\n');
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
