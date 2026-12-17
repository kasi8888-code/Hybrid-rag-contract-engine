import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  deleteDocument,
  fetchHealth,
  getDocumentStatus,
  listDocuments,
  streamChat,
  uploadDocument,
} from './api/client';
import { ChatWorkspace } from './components/ChatWorkspace';
import { CitationDrawer } from './components/CitationDrawer';
import { DocumentSidebar } from './components/DocumentSidebar';
import type {
  ChatMessage,
  DocumentRecord,
  HealthStatus,
  SearchMode,
} from './types/rag';

function makeId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [isLoadingDocs, setIsLoadingDocs] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<{
    filename: string;
    stage: 'uploading' | 'indexing';
  } | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [isBackendReachable, setIsBackendReachable] = useState(true);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [isStreaming, setIsStreaming] = useState(false);

  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [activeMessageId, setActiveMessageId] = useState<string | null>(null);
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(
    null,
  );

  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return localStorage.getItem('vc_theme') !== 'light';
  });

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('light', !isDark);
    document.documentElement.classList.toggle('dark', isDark);
    localStorage.setItem('vc_theme', isDark ? 'dark' : 'light');
  }, [isDark]);

  const refreshDocumentsAndHealth = useCallback(async () => {
    setIsLoadingDocs(true);
    try {
      const [healthRes, docsRes] = await Promise.allSettled([
        fetchHealth(),
        listDocuments(100),
      ]);
      if (healthRes.status === 'fulfilled') {
        setHealth(healthRes.value);
        setIsBackendReachable(true);
      } else {
        setIsBackendReachable(false);
      }
      if (docsRes.status === 'fulfilled') {
        setDocuments(docsRes.value);
      }
    } finally {
      setIsLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    void refreshDocumentsAndHealth();
  }, [refreshDocumentsAndHealth]);

  // Poll any pending/processing documents until indexed or failed
  useEffect(() => {
    const activeDocs = documents.filter(
      (d) => d.status === 'pending' || d.status === 'processing',
    );
    if (activeDocs.length === 0) return;

    const timer = window.setInterval(async () => {
      try {
        const updates = await Promise.all(
          activeDocs.map((d) => getDocumentStatus(d.doc_id)),
        );
        setDocuments((prev) => {
          const map = new Map(updates.map((u) => [u.doc_id, u]));
          return prev.map((item) => map.get(item.doc_id) ?? item);
        });
        const healthRes = await fetchHealth().catch(() => null);
        if (healthRes) setHealth(healthRes);
      } catch {
        // Ignore transient poll errors
      }
    }, 2000);

    return () => window.clearInterval(timer);
  }, [documents]);

  const handleUploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    setUploadError(null);

    for (const file of files) {
      try {
        setUploadProgress({ filename: file.name, stage: 'uploading' });
        const created = await uploadDocument(file);
        setUploadProgress({ filename: file.name, stage: 'indexing' });
        setDocuments((prev) => [
          created,
          ...prev.filter((d) => d.doc_id !== created.doc_id),
        ]);
        // Brief pause so user sees indexing transition before status polling takes over
        const latest = await getDocumentStatus(created.doc_id).catch(
          () => created,
        );
        setDocuments((prev) =>
          prev.map((d) => (d.doc_id === latest.doc_id ? latest : d)),
        );
        const h = await fetchHealth().catch(() => null);
        if (h) setHealth(h);
      } catch (err) {
        setUploadError(
          err instanceof Error ? err.message : 'Document upload failed.',
        );
      } finally {
        setUploadProgress(null);
      }
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    setDeletingDocId(docId);
    setUploadError(null);
    try {
      await deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.doc_id !== docId));
      setSelectedDocId((prev) => (prev === docId ? null : prev));
      const h = await fetchHealth().catch(() => null);
      if (h) setHealth(h);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : 'Failed to delete document.',
      );
    } finally {
      setDeletingDocId(null);
    }
  };

  const selectedDoc = useMemo(
    () => documents.find((d) => d.doc_id === selectedDocId) ?? null,
    [documents, selectedDocId],
  );

  const activeMessage = useMemo(() => {
    if (activeMessageId) {
      const found = messages.find((m) => m.id === activeMessageId);
      if (found) return found;
    }
    return [...messages]
      .reverse()
      .find((m) => m.role === 'assistant' && m.chunks.length > 0);
  }, [messages, activeMessageId]);

  const handleOpenCitation = (messageId: string, citationIndex: number) => {
    setActiveMessageId(messageId);
    setActiveCitationIndex(citationIndex);
    setIsDrawerOpen(true);
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m)),
    );
  };

  const handleNewChat = () => {
    if (isStreaming) return;
    setMessages([]);
    setActiveMessageId(null);
    setActiveCitationIndex(null);
    setIsDrawerOpen(false);
  };

  const handleSubmit = async (queryOverride?: string) => {
    const queryText = (queryOverride ?? input).trim();
    if (!queryText || isStreaming) return;

    if (!queryOverride) {
      setInput('');
    }

    const userMsg: ChatMessage = {
      id: makeId('user'),
      role: 'user',
      content: queryText,
      searchMode,
      docId: selectedDocId,
      chunks: [],
      citedIndices: [],
      createdAt: new Date().toISOString(),
    };

    const assistantId = makeId('asst');
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      searchMode,
      docId: selectedDocId,
      chunks: [],
      citedIndices: [],
      isStreaming: true,
      createdAt: new Date().toISOString(),
    };

    const history = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setActiveMessageId(assistantId);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        {
          query: queryText,
          docId: selectedDocId,
          searchMode,
          topK: 5,
          history,
          signal: controller.signal,
        },
        {
          onRetrieval: (payload) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      chunks: payload.chunks,
                      routingStrategy: payload.routing_strategy,
                      retrievalLatencyMs: payload.retrieval_latency_ms,
                      rerankLatencyMs: payload.rerank_latency_ms,
                    }
                  : m,
              ),
            );
            if (payload.chunks.length > 0) {
              setActiveCitationIndex(payload.chunks[0].citation_index);
            }
          },
          onToken: (delta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + delta }
                  : m,
              ),
            );
          },
          onDone: (telemetry) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      isStreaming: false,
                      telemetry,
                      citedIndices: telemetry.cited_indices,
                    }
                  : m,
              ),
            );
          },
        },
      );
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        const message =
          err instanceof Error
            ? err.message
            : 'Unable to reach Hybrid RAG backend.';
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, isStreaming: false, error: message }
              : m,
          ),
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, isStreaming: false } : m,
        ),
      );
    }
  };

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{
        backgroundColor: 'var(--bg-canvas)',
        color: 'var(--ink-primary)',
      }}
    >
      <DocumentSidebar
        documents={documents}
        selectedDocId={selectedDocId}
        onSelectDoc={setSelectedDocId}
        onUploadFiles={handleUploadFiles}
        onDeleteDocument={handleDeleteDocument}
        onRefreshDocuments={() => void refreshDocumentsAndHealth()}
        isLoadingDocs={isLoadingDocs}
        deletingDocId={deletingDocId}
        uploadProgress={uploadProgress}
        uploadError={uploadError}
        onDismissUploadError={() => setUploadError(null)}
        health={health}
        isBackendReachable={isBackendReachable}
        isOpenMobile={isMobileSidebarOpen}
        onCloseMobile={() => setIsMobileSidebarOpen(false)}
      />

      <ChatWorkspace
        messages={messages}
        input={input}
        onInputChange={setInput}
        onSubmit={(q) => void handleSubmit(q)}
        onStopStreaming={handleStopStreaming}
        onNewChat={handleNewChat}
        isStreaming={isStreaming}
        searchMode={searchMode}
        onSearchModeChange={setSearchMode}
        selectedDoc={selectedDoc}
        onClearSelectedDoc={() => setSelectedDocId(null)}
        onOpenMobileSidebar={() => setIsMobileSidebarOpen(true)}
        activeMessageId={activeMessage?.id ?? null}
        activeCitationIndex={activeCitationIndex}
        onOpenCitation={handleOpenCitation}
        isDrawerOpen={isDrawerOpen}
        onToggleDrawer={() => {
          setIsDrawerOpen((prev) => !prev);
          if (!activeCitationIndex && activeMessage?.chunks[0]) {
            setActiveCitationIndex(activeMessage.chunks[0].citation_index);
          }
        }}
        totalActiveChunks={activeMessage?.chunks.length ?? 0}
        isDark={isDark}
        onToggleTheme={() => setIsDark((prev) => !prev)}
      />

      <CitationDrawer
        isOpen={isDrawerOpen}
        onClose={() => setIsDrawerOpen(false)}
        chunks={activeMessage?.chunks ?? []}
        activeCitationIndex={activeCitationIndex}
        onSelectCitationIndex={setActiveCitationIndex}
        searchMode={activeMessage?.searchMode ?? searchMode}
        queryLabel={
          activeMessage
            ? messages.find(
                (m, idx) =>
                  m.role === 'user' &&
                  messages[idx + 1]?.id === activeMessage.id,
              )?.content
            : undefined
        }
      />
    </div>
  );
}
