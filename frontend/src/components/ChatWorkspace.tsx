import React, { useEffect, useRef } from 'react';
import {
  BookOpenText,
  List,
  Moon,
  PaperPlaneTilt,
  Plus,
  Stop,
  Sun,
  X,
} from '@phosphor-icons/react';
import type { ChatMessage, DocumentRecord, SearchMode } from '../types/rag';
import { HybridSearchToggle } from './HybridSearchToggle';
import { MessageContent } from './MessageContent';

interface ChatWorkspaceProps {
  messages: ChatMessage[];
  input: string;
  onInputChange: (val: string) => void;
  onSubmit: (queryOverride?: string) => void;
  onStopStreaming: () => void;
  onNewChat: () => void;
  isStreaming: boolean;
  searchMode: SearchMode;
  onSearchModeChange: (mode: SearchMode) => void;
  selectedDoc: DocumentRecord | null;
  onClearSelectedDoc: () => void;
  onOpenMobileSidebar: () => void;
  activeMessageId: string | null;
  activeCitationIndex: number | null;
  onOpenCitation: (messageId: string, citationIndex: number) => void;
  isDrawerOpen: boolean;
  onToggleDrawer: () => void;
  totalActiveChunks: number;
  isDark: boolean;
  onToggleTheme: () => void;
}

const STARTER_PROMPTS = [
  'What is the limitation of liability cap and are there any carve-outs?',
  'Summarize termination for convenience notice periods and cure rights.',
  'Identify indemnification obligations and third-party claim procedures.',
];

export function ChatWorkspace({
  messages,
  input,
  onInputChange,
  onSubmit,
  onStopStreaming,
  onNewChat,
  isStreaming,
  searchMode,
  onSearchModeChange,
  selectedDoc,
  onClearSelectedDoc,
  onOpenMobileSidebar,
  activeMessageId,
  activeCitationIndex,
  onOpenCitation,
  isDrawerOpen,
  onToggleDrawer,
  totalActiveChunks,
  isDark,
  onToggleTheme,
}: ChatWorkspaceProps) {
  const scrollEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [input]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && input.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <main className="flex min-w-0 flex-1 flex-col">
      {/* Top Navigation & Search Mode Toolbar */}
      <header
        className="flex flex-wrap items-center justify-between gap-3 border-b px-4 py-2.5 sm:px-6"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            aria-label="Open documents sidebar"
            className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-lg border transition-colors lg:hidden"
            style={{
              borderColor: 'var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            <List size={19} />
          </button>

          {/* Active Scope Chip */}
          <div className="flex min-w-0 items-center gap-2">
            {selectedDoc ? (
              <div
                className="inline-flex min-h-[34px] max-w-[260px] items-center gap-2 rounded-lg border px-2.5 py-1 text-[12.5px]"
                style={{
                  backgroundColor: 'var(--brand-primary-soft)',
                  borderColor: 'var(--brand-primary)',
                  color: 'var(--brand-primary)',
                }}
              >
                <span className="truncate font-medium" title={selectedDoc.filename}>
                  Scope: {selectedDoc.filename}
                </span>
                <button
                  type="button"
                  onClick={onClearSelectedDoc}
                  aria-label="Clear document filter"
                  className="shrink-0 cursor-pointer rounded p-0.5 hover:opacity-75"
                >
                  <X size={13} weight="bold" />
                </button>
              </div>
            ) : (
              <span
                className="inline-flex min-h-[34px] items-center whitespace-nowrap rounded-lg border px-2.5 py-1 text-[12.5px] font-medium"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                Scope: All documents
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <HybridSearchToggle
            mode={searchMode}
            onChange={onSearchModeChange}
            disabled={isStreaming}
          />

          <div
            className="hidden h-6 w-px sm:block"
            style={{ backgroundColor: 'var(--border-subtle)' }}
            aria-hidden="true"
          />

          {messages.length > 0 && (
            <button
              type="button"
              onClick={onNewChat}
              disabled={isStreaming}
              className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-xl border px-3 py-1.5 text-[12.5px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            >
              <Plus size={15} weight="bold" aria-hidden="true" />
              <span>New chat</span>
            </button>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            className="inline-flex h-[38px] w-[38px] shrink-0 cursor-pointer items-center justify-center rounded-xl border transition-colors"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {isDark ? <Sun size={17} /> : <Moon size={17} />}
          </button>

          <button
            type="button"
            onClick={onToggleDrawer}
            aria-expanded={isDrawerOpen}
            className="inline-flex min-h-[38px] cursor-pointer items-center gap-2 whitespace-nowrap rounded-xl border px-3 py-1.5 text-[12.5px] font-semibold transition-colors"
            style={{
              backgroundColor: isDrawerOpen
                ? 'var(--brand-primary)'
                : 'var(--bg-surface)',
              borderColor: isDrawerOpen
                ? 'var(--brand-primary)'
                : 'var(--border-subtle)',
              color: isDrawerOpen
                ? 'var(--on-brand-primary)'
                : 'var(--ink-primary)',
            }}
          >
            <BookOpenText size={16} aria-hidden="true" />
            <span>Sources</span>
            {totalActiveChunks > 0 && (
              <span
                className="font-mono-data rounded-full px-1.5 py-0.5 text-[11px] leading-none"
                style={{
                  backgroundColor: isDrawerOpen
                    ? 'rgba(255,255,255,0.22)'
                    : 'var(--brand-accent-soft)',
                  color: isDrawerOpen
                    ? 'var(--on-brand-primary)'
                    : 'var(--brand-accent)',
                }}
              >
                {totalActiveChunks}
              </span>
            )}
          </button>
        </div>
      </header>

      {/* Scrollable Message Stream */}
      <div className="workbench-scroll flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto w-full max-w-[760px]">
          {messages.length === 0 ? (
            <section className="py-10 sm:py-16">
              <div
                className="rounded-2xl border p-6 sm:p-8"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <h2 className="font-serif-display max-w-[26ch] text-[28px] font-semibold leading-[1.2] tracking-tight sm:text-[32px]">
                  Inspect contracts and documents with verifiable citations
                </h2>
                <p
                  className="mt-3 max-w-[60ch] text-[15px] leading-relaxed"
                  style={{ color: 'var(--ink-secondary)' }}
                >
                  Ask questions across your uploaded PDFs and text documents. Toggle Hybrid Search to combine semantic meaning with exact BM25 keyword matching and cross-encoder reranking, then click any inline citation badge to inspect the exact retrieved passage.
                </p>

                <div className="mt-6 space-y-2.5">
                  <p
                    className="text-[12.5px] font-semibold"
                    style={{ color: 'var(--ink-secondary)' }}
                  >
                    Try a sample question
                  </p>
                  <div className="grid gap-2 sm:grid-cols-1">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => onSubmit(prompt)}
                        className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl border px-4 py-3 text-left text-[13.5px] font-medium transition-colors hover:opacity-90"
                        style={{
                          backgroundColor: 'var(--bg-canvas)',
                          borderColor: 'var(--border-subtle)',
                          color: 'var(--ink-primary)',
                        }}
                      >
                        <span>{prompt}</span>
                        <span
                          className="shrink-0 text-[12px] font-semibold"
                          style={{ color: 'var(--brand-primary)' }}
                        >
                          Ask
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          ) : (
            <div className="space-y-6 pb-4">
              {messages.map((msg) => {
                const isUser = msg.role === 'user';
                const isActiveMsg = msg.id === activeMessageId;

                if (isUser) {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div
                        className="max-w-[85%] rounded-2xl rounded-tr-sm border px-4 py-3 text-[14.5px] leading-relaxed sm:max-w-[75%]"
                        style={{
                          backgroundColor: 'var(--bg-subtle)',
                          borderColor: 'var(--brand-primary)',
                          color: 'var(--ink-primary)',
                        }}
                      >
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <article
                    key={msg.id}
                    aria-label="Assistant response"
                    className="rounded-2xl border p-5"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: isActiveMsg && isDrawerOpen
                        ? 'var(--brand-primary)'
                        : 'var(--border-subtle)',
                    }}
                  >
                    {/* Response Header Meta */}
                    <div
                      className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b pb-2.5 text-[12px]"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="font-mono-data rounded-md px-2 py-0.5 text-[11px] font-semibold uppercase"
                          style={{
                            backgroundColor:
                              msg.searchMode === 'hybrid'
                                ? 'var(--brand-primary-soft)'
                                : 'var(--bg-subtle)',
                            color:
                              msg.searchMode === 'hybrid'
                                ? 'var(--brand-primary)'
                                : 'var(--ink-secondary)',
                          }}
                        >
                          {msg.searchMode === 'hybrid'
                            ? 'Hybrid (Dense + BM25)'
                            : msg.searchMode === 'dense'
                              ? 'Dense Semantic'
                              : 'BM25 Keyword'}
                        </span>
                        {msg.routingStrategy && (
                          <span
                            className="font-mono-data text-[11px]"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            {msg.routingStrategy}
                          </span>
                        )}
                      </div>

                      {msg.telemetry && (
                        <span
                          className="font-mono-data text-[11px]"
                          style={{ color: 'var(--ink-secondary)' }}
                        >
                          {(msg.telemetry.total_latency_ms / 1000).toFixed(2)}s
                        </span>
                      )}
                    </div>

                    {/* Streamed Answer Body with Interactive Numbered Citations */}
                    <div className="max-w-[72ch]">
                      {msg.content ? (
                        <MessageContent
                          content={msg.content}
                          chunks={msg.chunks}
                          activeCitationIndex={activeCitationIndex}
                          isActiveMessage={isActiveMsg}
                          onSelectCitation={(idx) => onOpenCitation(msg.id, idx)}
                        />
                      ) : msg.isStreaming ? (
                        <div
                          className="flex items-center gap-2 py-2 text-[13.5px]"
                          style={{ color: 'var(--ink-secondary)' }}
                          role="status"
                          aria-live="polite"
                        >
                          <span>Retrieving passages and drafting answer</span>
                          <span className="inline-flex items-center gap-1" aria-hidden="true">
                            <span
                              className="typing-dot h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: 'var(--brand-primary)' }}
                            />
                            <span
                              className="typing-dot h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: 'var(--brand-primary)' }}
                            />
                            <span
                              className="typing-dot h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: 'var(--brand-primary)' }}
                            />
                          </span>
                        </div>
                      ) : null}

                      {msg.error && (
                        <div
                          role="alert"
                          className="mt-3 rounded-lg border px-3 py-2 text-[13px]"
                          style={{
                            backgroundColor: 'var(--status-danger-soft)',
                            borderColor: 'var(--status-danger)',
                            color: 'var(--status-danger)',
                          }}
                        >
                          {msg.error}
                        </div>
                      )}
                    </div>

                    {/* Clickable Retrieved Source Pills Footer */}
                    {msg.chunks.length > 0 && (
                      <div
                        className="mt-4 border-t pt-3"
                        style={{ borderColor: 'var(--border-subtle)' }}
                      >
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="text-[12px] font-medium"
                            style={{ color: 'var(--ink-secondary)' }}
                          >
                            Retrieved chunks:
                          </span>
                          {msg.chunks.map((chunk) => {
                            const active =
                              isActiveMsg &&
                              isDrawerOpen &&
                              activeCitationIndex === chunk.citation_index;
                            return (
                              <button
                                key={chunk.chunk_id}
                                type="button"
                                onClick={() =>
                                  onOpenCitation(msg.id, chunk.citation_index)
                                }
                                className="inline-flex max-w-[260px] cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[12px] transition-colors"
                                style={{
                                  backgroundColor: active
                                    ? 'var(--brand-accent-soft)'
                                    : 'var(--bg-canvas)',
                                  borderColor: active
                                    ? 'var(--brand-accent)'
                                    : 'var(--border-subtle)',
                                  color: 'var(--ink-primary)',
                                }}
                              >
                                <span
                                  className="font-mono-data shrink-0 font-semibold"
                                  style={{
                                    color: active
                                      ? 'var(--brand-accent)'
                                      : 'var(--brand-primary)',
                                  }}
                                >
                                  [{chunk.citation_index}]
                                </span>
                                <span className="min-w-0 truncate">
                                  {chunk.section_title}
                                </span>
                                <span
                                  className="font-mono-data shrink-0 text-[11px]"
                                  style={{ color: 'var(--ink-secondary)' }}
                                >
                                  {chunk.score.toFixed(2)}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
              <div ref={scrollEndRef} />
            </div>
          )}
        </div>
      </div>

      {/* Bottom Chat Composer */}
      <footer
        className="border-t px-4 py-3 sm:px-8"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!isStreaming && input.trim()) {
              onSubmit();
            }
          }}
          className="mx-auto w-full max-w-[760px]"
        >
          <div
            className="flex items-end gap-2 rounded-2xl border p-2 transition-colors focus-within:border-[var(--brand-primary)]"
            style={{
              backgroundColor: 'var(--bg-canvas)',
              borderColor: 'var(--border-strong)',
            }}
          >
            <label htmlFor="chat-query-input" className="sr-only">
              Ask a question about your indexed documents
            </label>
            <textarea
              id="chat-query-input"
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => onInputChange(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                selectedDoc
                  ? `Ask about ${selectedDoc.filename}...`
                  : 'Ask a question across your indexed documents...'
              }
              className="max-h-[180px] min-h-[42px] flex-1 resize-none border-0 bg-transparent px-2.5 py-2 text-[14.5px] leading-relaxed focus:outline-none"
              style={{ color: 'var(--ink-primary)' }}
            />

            {isStreaming ? (
              <button
                type="button"
                onClick={onStopStreaming}
                aria-label="Stop generating"
                className="inline-flex h-[42px] shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-4 text-[13px] font-semibold transition-colors"
                style={{
                  backgroundColor: 'var(--status-danger)',
                  color: 'var(--on-brand-primary)',
                }}
              >
                <Stop size={16} weight="fill" aria-hidden="true" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message"
                className="inline-flex h-[42px] shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-4 text-[13px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-45"
                style={{
                  backgroundColor: 'var(--brand-primary)',
                  color: 'var(--on-brand-primary)',
                }}
              >
                <PaperPlaneTilt size={16} weight="fill" aria-hidden="true" />
                <span>Send</span>
              </button>
            )}
          </div>

          <div
            className="mt-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11.5px]"
            style={{ color: 'var(--ink-secondary)' }}
          >
            <span>
              Mode:{' '}
              <strong className="font-medium">
                {searchMode === 'hybrid'
                  ? 'Hybrid Search (Dense + BM25 + Cross-Encoder)'
                  : searchMode === 'dense'
                    ? 'Dense Semantic Search'
                    : 'BM25 Keyword Search'}
              </strong>
            </span>
            <span>Enter to send · Shift+Enter for new line</span>
          </div>
        </form>
      </footer>
    </main>
  );
}
