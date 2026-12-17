import { useEffect, useState } from 'react';
import {
  CaretLeft,
  CaretRight,
  Check,
  Copy,
  FileText,
  Scales,
  X,
} from '@phosphor-icons/react';
import type { RetrievedChunk, SearchMode } from '../types/rag';

interface CitationDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  chunks: RetrievedChunk[];
  activeCitationIndex: number | null;
  onSelectCitationIndex: (index: number) => void;
  searchMode: SearchMode;
  queryLabel?: string;
}

function formatScoreMeter(chunk: RetrievedChunk): {
  label: string;
  formatted: string;
  percent: number;
} {
  if (chunk.score_type === 'rerank') {
    // Cross-Encoder logits typically range from -10 to +10; map smoothly via sigmoid
    const prob = 1 / (1 + Math.exp(-chunk.score));
    return {
      label: 'Cross-Encoder score',
      formatted: chunk.score.toFixed(3),
      percent: Math.round(Math.min(100, Math.max(4, prob * 100))),
    };
  }
  if (chunk.score_type === 'dense') {
    const pct = Math.round(Math.min(100, Math.max(4, chunk.score * 100)));
    return {
      label: 'Dense cosine score',
      formatted: chunk.score.toFixed(3),
      percent: pct,
    };
  }
  // BM25 scores are unbounded positive floats
  const pct = Math.round(Math.min(100, Math.max(8, (chunk.score / (chunk.score + 6)) * 100)));
  return {
    label: 'BM25 lexical score',
    formatted: chunk.score.toFixed(2),
    percent: pct,
  };
}

export function CitationDrawer({
  isOpen,
  onClose,
  chunks,
  activeCitationIndex,
  onSelectCitationIndex,
  searchMode,
  queryLabel,
}: CitationDrawerProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const activeChunk =
    chunks.find((c) => c.citation_index === activeCitationIndex) ?? chunks[0] ?? null;

  const currentArrayIdx = activeChunk
    ? chunks.findIndex((c) => c.citation_index === activeChunk.citation_index)
    : -1;

  const handleCopy = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // Clipboard API fallback ignored if denied
    }
  };

  const drawerBody = (
    <aside
      aria-label="Retrieved source evidence"
      className="flex h-full w-full flex-col border-l sm:w-[410px] xl:w-[440px]"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Drawer Header */}
      <div
        className="flex items-center justify-between gap-2 border-b px-4 py-3.5"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
            style={{
              backgroundColor: 'var(--brand-accent-soft)',
              color: 'var(--brand-accent)',
            }}
            aria-hidden="true"
          >
            <Scales size={17} weight="duotone" />
          </div>
          <div className="min-w-0">
            <h2 className="truncate text-[14.5px] font-semibold">
              Source evidence
            </h2>
            <p
              className="font-mono-data truncate text-[11.5px]"
              style={{ color: 'var(--ink-secondary)' }}
            >
              {chunks.length} {chunks.length === 1 ? 'chunk' : 'chunks'} · {searchMode.toUpperCase()}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {chunks.length > 1 && activeChunk && (
            <>
              <button
                type="button"
                disabled={currentArrayIdx <= 0}
                onClick={() =>
                  onSelectCitationIndex(chunks[currentArrayIdx - 1].citation_index)
                }
                aria-label="Previous retrieved chunk"
                title="Previous chunk"
                className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border transition-colors disabled:cursor-not-allowed disabled:opacity-40"
                style={{
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              >
                <CaretLeft size={15} />
              </button>
              <button
                type="button"
                disabled={currentArrayIdx >= chunks.length - 1}
                onClick={() =>
                  onSelectCitationIndex(chunks[currentArrayIdx + 1].citation_index)
                }
                aria-label="Next retrieved chunk"
                title="Next chunk"
                className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border transition-colors disabled:cursor-not-allowed disabled:opacity-40"
                style={{
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              >
                <CaretRight size={15} />
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close source drawer"
            title="Close drawer (Esc)"
            className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg transition-colors hover:opacity-80"
            style={{ color: 'var(--ink-secondary)' }}
          >
            <X size={18} />
          </button>
        </div>
      </div>

      {/* Query context strip */}
      {queryLabel && (
        <div
          className="border-b px-4 py-2.5 text-[12.5px]"
          style={{
            backgroundColor: 'var(--bg-canvas)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <span
            className="font-medium"
            style={{ color: 'var(--ink-secondary)' }}
          >
            Query:{' '}
          </span>
          <span className="line-clamp-2">{queryLabel}</span>
        </div>
      )}

      {/* Chunk selector pills */}
      {chunks.length > 0 && (
        <div
          className="flex flex-wrap gap-1.5 border-b px-4 py-2.5"
          style={{ borderColor: 'var(--border-subtle)' }}
          role="tablist"
          aria-label="Retrieved chunks"
        >
          {chunks.map((chunk) => {
            const selected = activeChunk?.citation_index === chunk.citation_index;
            return (
              <button
                key={chunk.chunk_id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => onSelectCitationIndex(chunk.citation_index)}
                className="font-mono-data inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg border px-2.5 py-1 text-[12px] font-medium transition-colors"
                style={{
                  backgroundColor: selected
                    ? 'var(--brand-primary)'
                    : 'var(--bg-canvas)',
                  borderColor: selected
                    ? 'var(--brand-primary)'
                    : 'var(--border-subtle)',
                  color: selected
                    ? 'var(--on-brand-primary)'
                    : 'var(--ink-primary)',
                }}
              >
                <span>[{chunk.citation_index}]</span>
                <span className="opacity-85">{chunk.score.toFixed(2)}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Active Chunk Detail + All Retrieved Chunks */}
      <div className="workbench-scroll flex-1 space-y-4 overflow-y-auto p-4">
        {!activeChunk ? (
          <div
            className="rounded-xl border border-dashed p-6 text-center text-[13.5px]"
            style={{
              borderColor: 'var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            Click any numbered citation badge like [1] in an assistant response to inspect the exact retrieved chunk and relevance scores here.
          </div>
        ) : (
          <>
            {/* Selected Chunk Card */}
            {(() => {
              const meter = formatScoreMeter(activeChunk);
              return (
                <section
                  aria-label={`Citation ${activeChunk.citation_index} detail`}
                  className="rounded-xl border p-4"
                  style={{
                    backgroundColor: 'var(--bg-canvas)',
                    borderColor: 'var(--brand-primary)',
                  }}
                >
                  {/* Provenance header */}
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span
                          className="font-mono-data inline-flex h-6 min-w-[26px] shrink-0 items-center justify-center rounded-md px-1.5 text-[12px] font-semibold"
                          style={{
                            backgroundColor: 'var(--brand-primary)',
                            color: 'var(--on-brand-primary)',
                          }}
                        >
                          [{activeChunk.citation_index}]
                        </span>
                        <h3 className="truncate text-[14px] font-semibold">
                          {activeChunk.section_title || 'Document Passage'}
                        </h3>
                        {activeChunk.citation_index === 1 && (
                          <span
                            className="font-mono-data shrink-0 rounded px-1.5 py-0.5 text-[10.5px] font-semibold"
                            style={{
                              backgroundColor: 'var(--brand-primary-soft)',
                              color: 'var(--brand-primary)',
                            }}
                          >
                            Rank #1
                          </span>
                        )}
                      </div>

                      <div
                        className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[12px]"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        <span className="inline-flex items-center gap-1">
                          <FileText size={13} aria-hidden="true" />
                          <span className="max-w-[200px] truncate">
                            {activeChunk.filename || activeChunk.doc_id}
                          </span>
                        </span>
                        <span className="font-mono-data">
                          Page {activeChunk.page_num}
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => handleCopy(activeChunk.text, activeChunk.chunk_id)}
                      className="inline-flex h-8 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 text-[12px] font-medium transition-colors"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    >
                      {copiedId === activeChunk.chunk_id ? (
                        <>
                          <Check size={14} style={{ color: 'var(--brand-primary)' }} />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy size={14} />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* Relevance Score Bar */}
                  <div
                    className="mt-3.5 rounded-lg border p-3"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    <div className="flex items-center justify-between gap-2 text-[12px]">
                      <span
                        className="font-medium"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        {meter.label}
                      </span>
                      <span
                        className="font-mono-data text-[13px] font-semibold"
                        style={{ color: 'var(--brand-primary)' }}
                      >
                        {meter.formatted}
                      </span>
                    </div>
                    <div
                      className="mt-2 h-2 w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: 'var(--bg-subtle)' }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${meter.percent}%`,
                          backgroundColor: 'var(--brand-primary)',
                        }}
                      />
                    </div>

                    {/* Multi-signal Hybrid Score Breakdown */}
                    {(activeChunk.dense_score !== null ||
                      activeChunk.bm25_score !== null ||
                      activeChunk.rrf_score !== null) && (
                      <div className="mt-2.5 flex flex-wrap gap-1.5">
                        {activeChunk.rerank_score !== null && (
                          <span
                            className="font-mono-data rounded-md px-2 py-0.5 text-[11px]"
                            style={{
                              backgroundColor: 'var(--brand-primary-soft)',
                              color: 'var(--brand-primary)',
                            }}
                          >
                            Rerank {activeChunk.rerank_score.toFixed(3)}
                          </span>
                        )}
                        {activeChunk.rrf_score !== null && (
                          <span
                            className="font-mono-data rounded-md px-2 py-0.5 text-[11px]"
                            style={{
                              backgroundColor: 'var(--bg-subtle)',
                              color: 'var(--ink-secondary)',
                            }}
                          >
                            RRF {activeChunk.rrf_score.toFixed(4)}
                          </span>
                        )}
                        {activeChunk.dense_score !== null && (
                          <span
                            className="font-mono-data rounded-md px-2 py-0.5 text-[11px]"
                            style={{
                              backgroundColor: 'var(--bg-subtle)',
                              color: 'var(--ink-secondary)',
                            }}
                          >
                            Dense {activeChunk.dense_score.toFixed(3)}
                          </span>
                        )}
                        {activeChunk.bm25_score !== null && (
                          <span
                            className="font-mono-data rounded-md px-2 py-0.5 text-[11px]"
                            style={{
                              backgroundColor: 'var(--brand-accent-soft)',
                              color: 'var(--brand-accent)',
                            }}
                          >
                            BM25 {activeChunk.bm25_score.toFixed(2)}
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Exact Verbatim Retrieved Chunk Text */}
                  <div className="mt-3.5">
                    <div
                      className="mb-1.5 flex items-center justify-between text-[11.5px]"
                      style={{ color: 'var(--ink-secondary)' }}
                    >
                      <span className="font-medium">Retrieved chunk text</span>
                      <span className="font-mono-data truncate max-w-[180px]" title={activeChunk.chunk_id}>
                        {activeChunk.chunk_id}
                      </span>
                    </div>
                    <blockquote
                      className="font-serif-display rounded-lg border p-3.5 text-[14.5px] leading-[1.7] whitespace-pre-wrap"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    >
                      {activeChunk.text}
                    </blockquote>
                  </div>
                </section>
              );
            })()}

            {/* Compact Overview of Other Retrieved Chunks */}
            {chunks.length > 1 && (
              <div className="space-y-2 pt-1">
                <h4
                  className="text-[12px] font-semibold"
                  style={{ color: 'var(--ink-secondary)' }}
                >
                  All retrieved chunks ({chunks.length})
                </h4>
                {chunks.map((chunk) => {
                  const isCurrent = chunk.citation_index === activeChunk.citation_index;
                  return (
                    <button
                      key={chunk.chunk_id}
                      type="button"
                      onClick={() => onSelectCitationIndex(chunk.citation_index)}
                      className="flex w-full cursor-pointer items-start justify-between gap-3 rounded-xl border p-3 text-left transition-colors"
                      style={{
                        backgroundColor: isCurrent
                          ? 'var(--brand-primary-soft)'
                          : 'var(--bg-canvas)',
                        borderColor: isCurrent
                          ? 'var(--brand-primary)'
                          : 'var(--border-subtle)',
                      }}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span
                            className="font-mono-data shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold"
                            style={{
                              backgroundColor: isCurrent
                                ? 'var(--brand-primary)'
                                : 'var(--bg-subtle)',
                              color: isCurrent
                                ? 'var(--on-brand-primary)'
                                : 'var(--ink-primary)',
                            }}
                          >
                            [{chunk.citation_index}]
                          </span>
                          <span className="truncate text-[12.5px] font-medium">
                            {chunk.section_title}
                          </span>
                        </div>
                        <p
                          className="mt-1 line-clamp-2 text-[12px] leading-snug"
                          style={{ color: 'var(--ink-secondary)' }}
                        >
                          {chunk.text}
                        </p>
                      </div>
                      <span
                        className="font-mono-data shrink-0 text-[11.5px] font-semibold"
                        style={{ color: 'var(--brand-primary)' }}
                      >
                        {chunk.score.toFixed(2)}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop docked right drawer */}
      <div className="hidden h-full lg:block">{drawerBody}</div>

      {/* Tablet/mobile overlay drawer */}
      <div className="fixed inset-0 z-40 flex justify-end lg:hidden">
        <div
          className="fixed inset-0 bg-black/45"
          onClick={onClose}
          aria-hidden="true"
        />
        <div className="relative z-50 h-full w-full max-w-[440px]">{drawerBody}</div>
      </div>
    </>
  );
}
