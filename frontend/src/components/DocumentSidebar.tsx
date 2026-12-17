import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowsClockwise,
  CheckCircle,
  CircleNotch,
  Clock,
  FilePdf,
  FileText,
  FolderOpen,
  MagnifyingGlass,
  Stack,
  Trash,
  UploadSimple,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import type { DocumentRecord, HealthStatus } from '../types/rag';

interface UploadProgressState {
  filename: string;
  stage: 'uploading' | 'indexing';
}

interface DocumentSidebarProps {
  documents: DocumentRecord[];
  selectedDocId: string | null;
  onSelectDoc: (docId: string | null) => void;
  onUploadFiles: (files: FileList | File[]) => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
  onRefreshDocuments: () => void;
  isLoadingDocs: boolean;
  deletingDocId: string | null;
  uploadProgress: UploadProgressState | null;
  uploadError: string | null;
  onDismissUploadError: () => void;
  health: HealthStatus | null;
  isBackendReachable: boolean;
  isOpenMobile: boolean;
  onCloseMobile: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function StatusBadge({ status }: { status: string }) {
  if (status === 'indexed') {
    return (
      <span
        className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] font-medium"
        style={{
          backgroundColor: 'var(--status-indexed-bg)',
          borderColor: 'var(--border-subtle)',
          color: 'var(--status-indexed-fg)',
        }}
      >
        <CheckCircle
          size={12}
          weight="fill"
          style={{ color: 'var(--status-indexed-dot)' }}
          aria-hidden="true"
        />
        Indexed
      </span>
    );
  }
  if (status === 'processing') {
    return (
      <span
        className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium"
        style={{
          backgroundColor: 'var(--brand-accent-soft)',
          color: 'var(--brand-accent)',
        }}
      >
        <CircleNotch size={12} className="animate-spin" aria-hidden="true" />
        Indexing
      </span>
    );
  }
  if (status === 'failed') {
    return (
      <span
        className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium"
        style={{
          backgroundColor: 'var(--status-danger-soft)',
          color: 'var(--status-danger)',
        }}
      >
        <WarningCircle size={12} weight="fill" aria-hidden="true" />
        Failed
      </span>
    );
  }
  return (
    <span
      className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium"
      style={{
        backgroundColor: 'var(--bg-subtle)',
        color: 'var(--ink-secondary)',
      }}
    >
      <Clock size={12} aria-hidden="true" />
      Pending
    </span>
  );
}

export function DocumentSidebar({
  documents,
  selectedDocId,
  onSelectDoc,
  onUploadFiles,
  onDeleteDocument,
  onRefreshDocuments,
  isLoadingDocs,
  deletingDocId,
  uploadProgress,
  uploadError,
  onDismissUploadError,
  health,
  isBackendReachable,
  isOpenMobile,
  onCloseMobile,
}: DocumentSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [filterQuery, setFilterQuery] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const indexedCount = useMemo(
    () => documents.filter((d) => d.status === 'indexed').length,
    [documents],
  );

  const filteredDocs = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (d) =>
        d.filename.toLowerCase().includes(q) ||
        d.doc_id.toLowerCase().includes(q),
    );
  }, [documents, filterQuery]);

  const handleFilePick = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      await onUploadFiles(files);
      e.target.value = '';
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      await onUploadFiles(e.dataTransfer.files);
    }
  };

  const sidebarContent = (
    <aside
      aria-label="Document library and upload"
      className="flex h-full w-[296px] shrink-0 flex-col border-r"
      style={{
        backgroundColor: 'var(--bg-sidebar)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Brand header */}
      <div
        className="flex items-center justify-between border-b px-4 py-3.5"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
            style={{
              backgroundColor: 'var(--brand-primary)',
              color: 'var(--on-brand-primary)',
            }}
            aria-hidden="true"
          >
            <Stack size={18} weight="bold" />
          </div>
          <div className="min-w-0">
            <h1 className="font-serif-display truncate text-[17px] font-semibold leading-tight">
              VerityClause
            </h1>
            <p
              className="truncate text-[12px]"
              style={{ color: 'var(--ink-secondary)' }}
            >
              Hybrid RAG workbench
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close document sidebar"
          className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg transition-colors lg:hidden"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <X size={18} />
        </button>
      </div>

      {/* Upload Dropzone & Primary CTA */}
      <div className="p-3.5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className="rounded-xl border-2 border-dashed p-3.5 transition-colors"
          style={{
            backgroundColor: isDragging
              ? 'var(--brand-primary-soft)'
              : 'var(--bg-surface)',
            borderColor: isDragging
              ? 'var(--brand-primary)'
              : 'var(--border-strong)',
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md,.markdown"
            multiple
            onChange={handleFilePick}
            className="sr-only"
            id="doc-upload-input"
          />

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploadProgress !== null}
            className="flex min-h-[42px] w-full cursor-pointer items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-[13.5px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-60"
            style={{
              backgroundColor: 'var(--brand-primary)',
              color: 'var(--on-brand-primary)',
            }}
          >
            {uploadProgress ? (
              <>
                <CircleNotch size={17} className="animate-spin" aria-hidden="true" />
                <span>
                  {uploadProgress.stage === 'uploading'
                    ? 'Uploading file...'
                    : 'Chunking & indexing...'}
                </span>
              </>
            ) : (
              <>
                <UploadSimple size={17} weight="bold" aria-hidden="true" />
                <span>Upload PDF or doc</span>
              </>
            )}
          </button>

          <p
            className="mt-2 text-center text-[12px]"
            style={{ color: 'var(--ink-secondary)' }}
          >
            Drop PDF, TXT, or Markdown files here
          </p>

          {uploadProgress && (
            <div
              className="mt-2.5 rounded-lg border px-2.5 py-2 text-[12px]"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                borderColor: 'var(--border-subtle)',
              }}
              role="status"
              aria-live="polite"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-medium">
                  {uploadProgress.filename}
                </span>
                <span
                  className="font-mono-data shrink-0 text-[11px]"
                  style={{ color: 'var(--brand-primary)' }}
                >
                  {uploadProgress.stage === 'uploading' ? 'Step 1/2' : 'Step 2/2'}
                </span>
              </div>
              <div
                className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: 'var(--bg-subtle)' }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: uploadProgress.stage === 'uploading' ? '45%' : '82%',
                    backgroundColor: 'var(--brand-primary)',
                  }}
                />
              </div>
            </div>
          )}

          {uploadError && (
            <div
              role="alert"
              className="mt-2.5 flex items-start justify-between gap-2 rounded-lg border px-2.5 py-2 text-[12px]"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                borderColor: 'var(--status-danger)',
                color: 'var(--status-danger)',
              }}
            >
              <span className="leading-snug">{uploadError}</span>
              <button
                type="button"
                onClick={onDismissUploadError}
                aria-label="Dismiss upload error"
                className="shrink-0 cursor-pointer rounded p-0.5"
              >
                <X size={14} />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Indexed Files Header & Search */}
      <div className="flex items-center justify-between px-4 pb-2 pt-1">
        <div className="flex items-center gap-2">
          <span className="text-[13px] font-semibold">Indexed files</span>
          <span
            className="font-mono-data rounded-full px-2 py-0.5 text-[11px] font-medium"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {indexedCount}/{documents.length}
          </span>
        </div>

        <button
          type="button"
          onClick={onRefreshDocuments}
          aria-label="Refresh indexed files"
          title="Refresh indexed files"
          className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg transition-colors hover:opacity-80"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <ArrowsClockwise
            size={15}
            className={isLoadingDocs ? 'animate-spin' : ''}
            aria-hidden="true"
          />
        </button>
      </div>

      {documents.length > 3 && (
        <div className="px-3.5 pb-2">
          <div className="relative">
            <MagnifyingGlass
              size={14}
              aria-hidden="true"
              className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2"
              style={{ color: 'var(--ink-muted)' }}
            />
            <input
              type="search"
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              placeholder="Filter files..."
              aria-label="Filter indexed files"
              className="w-full rounded-lg border py-1.5 pl-8 pr-2.5 text-[12.5px]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            />
          </div>
        </div>
      )}

      {/* Scope: All documents vs single document */}
      <div className="workbench-scroll flex-1 space-y-1.5 overflow-y-auto px-3.5 pb-3">
        <button
          type="button"
          onClick={() => {
            onSelectDoc(null);
            onCloseMobile();
          }}
          className="flex min-h-[42px] w-full cursor-pointer items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left transition-colors"
          style={{
            backgroundColor:
              selectedDocId === null ? 'var(--bg-surface)' : 'transparent',
            borderColor:
              selectedDocId === null
                ? 'var(--brand-primary)'
                : 'transparent',
            color: 'var(--ink-primary)',
          }}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <FolderOpen
              size={17}
              weight={selectedDocId === null ? 'fill' : 'regular'}
              style={{
                color:
                  selectedDocId === null
                    ? 'var(--brand-primary)'
                    : 'var(--ink-secondary)',
              }}
              aria-hidden="true"
            />
            <div className="min-w-0">
              <div className="truncate text-[13px] font-medium">
                All indexed files
              </div>
              <div
                className="truncate text-[11.5px]"
                style={{ color: 'var(--ink-secondary)' }}
              >
                Search entire corpus
              </div>
            </div>
          </div>
          {selectedDocId === null && (
            <span
              className="shrink-0 whitespace-nowrap rounded-md px-1.5 py-0.5 text-[10.5px] font-semibold"
              style={{
                backgroundColor: 'var(--brand-primary-soft)',
                color: 'var(--brand-primary)',
              }}
            >
              Active
            </span>
          )}
        </button>

        {filteredDocs.length === 0 ? (
          <div
            className="rounded-xl border border-dashed px-3 py-5 text-center text-[12.5px]"
            style={{
              borderColor: 'var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {documents.length === 0
              ? 'No uploaded files yet. Upload a PDF or text doc above to index its clauses.'
              : 'No files match your filter.'}
          </div>
        ) : (
          filteredDocs.map((doc) => {
            const isSelected = selectedDocId === doc.doc_id;
            const isPdf = doc.filename.toLowerCase().endsWith('.pdf');
            const isConfirmingDelete = confirmDeleteId === doc.doc_id;
            const isDeletingThis = deletingDocId === doc.doc_id;
            return (
              <div
                key={doc.doc_id}
                className="group relative flex w-full flex-col gap-1.5 rounded-xl border p-2.5 transition-colors"
                style={{
                  backgroundColor: isSelected
                    ? 'var(--bg-surface)'
                    : 'var(--bg-elevated)',
                  borderColor: isSelected
                    ? 'var(--brand-primary)'
                    : 'var(--border-subtle)',
                  boxShadow: isSelected
                    ? 'inset 3px 0 0 var(--brand-primary)'
                    : 'none',
                }}
              >
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      onSelectDoc(isSelected ? null : doc.doc_id);
                      onCloseMobile();
                    }}
                    aria-pressed={isSelected}
                    className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 text-left"
                  >
                    {isPdf ? (
                      <FilePdf
                        size={17}
                        weight="duotone"
                        className="shrink-0"
                        style={{
                          color: isSelected
                            ? 'var(--brand-primary)'
                            : 'var(--brand-accent)',
                        }}
                        aria-hidden="true"
                      />
                    ) : (
                      <FileText
                        size={17}
                        weight="duotone"
                        className="shrink-0"
                        style={{ color: 'var(--brand-primary)' }}
                        aria-hidden="true"
                      />
                    )}
                    <span
                      className="truncate text-[13px] font-medium"
                      title={doc.filename}
                    >
                      {doc.filename}
                    </span>
                  </button>

                  <div className="flex shrink-0 items-center gap-1">
                    <StatusBadge status={doc.status} />
                    {!isConfirmingDelete && (
                      <button
                        type="button"
                        disabled={isDeletingThis}
                        onClick={() => setConfirmDeleteId(doc.doc_id)}
                        aria-label={`Delete ${doc.filename}`}
                        title={`Delete ${doc.filename}`}
                        className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-md transition-colors hover:opacity-100 disabled:cursor-not-allowed disabled:opacity-40"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        {isDeletingThis ? (
                          <CircleNotch size={13} className="animate-spin" aria-hidden="true" />
                        ) : (
                          <Trash size={13} aria-hidden="true" />
                        )}
                      </button>
                    )}
                  </div>
                </div>

                {isConfirmingDelete ? (
                  <div
                    className="mt-0.5 flex items-center justify-between gap-2 rounded-lg border px-2 py-1.5 text-[11.5px]"
                    style={{
                      backgroundColor: 'var(--status-danger-soft)',
                      borderColor: 'var(--status-danger)',
                    }}
                  >
                    <span
                      className="truncate font-medium"
                      style={{ color: 'var(--status-danger)' }}
                    >
                      Delete file & vectors?
                    </span>
                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="cursor-pointer rounded px-2 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          color: 'var(--ink-primary)',
                        }}
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        disabled={isDeletingThis}
                        onClick={async () => {
                          setConfirmDeleteId(null);
                          await onDeleteDocument(doc.doc_id);
                        }}
                        className="cursor-pointer rounded px-2 py-0.5 text-[11px] font-semibold"
                        style={{
                          backgroundColor: 'var(--status-danger)',
                          color: 'var(--on-brand-primary)',
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      onSelectDoc(isSelected ? null : doc.doc_id);
                      onCloseMobile();
                    }}
                    className="font-mono-data flex w-full cursor-pointer flex-wrap items-center gap-x-2.5 gap-y-0.5 pl-6 text-left text-[11px]"
                    style={{ color: 'var(--ink-secondary)' }}
                  >
                    <span>{formatBytes(doc.file_size_bytes)}</span>
                    {doc.page_count !== null && (
                      <span>{doc.page_count}p</span>
                    )}
                    {doc.chunk_count !== null && (
                      <span>{doc.chunk_count} chunks</span>
                    )}
                  </button>
                )}

                {doc.status === 'failed' && doc.error_message && (
                  <p
                    className="line-clamp-2 pl-6 text-[11.5px]"
                    style={{ color: 'var(--status-danger)' }}
                  >
                    {doc.error_message}
                  </p>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Footer Corpus Health Status */}
      <div
        className="border-t px-4 py-3 text-[12px]"
        style={{
          borderColor: 'var(--border-subtle)',
          backgroundColor: 'var(--bg-sidebar)',
        }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className="h-2 w-2 shrink-0 rounded-full"
              style={{
                backgroundColor: isBackendReachable
                  ? 'var(--brand-primary)'
                  : 'var(--status-danger)',
              }}
              aria-hidden="true"
            />
            <span className="truncate font-medium">
              {isBackendReachable ? 'Qdrant index online' : 'API offline'}
            </span>
          </div>
          <span
            className="font-mono-data shrink-0 text-[11.5px]"
            style={{ color: 'var(--ink-secondary)' }}
          >
            {health ? `${health.points_count.toLocaleString()} vecs` : '—'}
          </span>
        </div>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop persistent left sidebar */}
      <div className="hidden h-full lg:block">{sidebarContent}</div>

      {/* Mobile/tablet slide-over sidebar */}
      {isOpenMobile && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/45 transition-opacity"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-50 h-full">{sidebarContent}</div>
        </div>
      )}
    </>
  );
}
