import type { RetrievedChunk } from '../types/rag';

interface CitationBadgeProps {
  citationNumber: number;
  chunk?: RetrievedChunk;
  isActive: boolean;
  onSelect: (citationNumber: number) => void;
}

export function CitationBadge({
  citationNumber,
  chunk,
  isActive,
  onSelect,
}: CitationBadgeProps) {
  const scoreLabel = chunk ? `score ${chunk.score.toFixed(3)}` : 'source chunk';
  const titleText = chunk
    ? `[${citationNumber}] ${chunk.section_title} (p.${chunk.page_num}, ${scoreLabel}) — Click to inspect`
    : `Inspect source ${citationNumber}`;

  return (
    <button
      type="button"
      onClick={() => onSelect(citationNumber)}
      title={titleText}
      aria-label={titleText}
      aria-pressed={isActive}
      className="font-mono-data mx-0.5 inline-flex h-[20px] min-w-[22px] shrink-0 cursor-pointer items-center justify-center rounded-md border px-1.5 align-baseline text-[11px] font-semibold leading-none transition-colors"
      style={{
        backgroundColor: isActive
          ? 'var(--brand-primary)'
          : 'var(--brand-primary-soft)',
        borderColor: isActive
          ? 'var(--brand-primary)'
          : 'var(--brand-primary)',
        color: isActive
          ? 'var(--on-brand-primary)'
          : 'var(--brand-primary)',
      }}
    >
      {citationNumber}
    </button>
  );
}
