import React from 'react';
import type { RetrievedChunk } from '../types/rag';
import { CitationBadge } from './CitationBadge';

interface MessageContentProps {
  content: string;
  chunks: RetrievedChunk[];
  activeCitationIndex: number | null;
  isActiveMessage: boolean;
  onSelectCitation: (citationIndex: number) => void;
}

function renderInlineSegments(
  line: string,
  chunks: RetrievedChunk[],
  activeCitationIndex: number | null,
  isActiveMessage: boolean,
  onSelectCitation: (citationIndex: number) => void,
  keyPrefix: string,
): React.ReactNode[] {
  // Split on inline citations [1], bold **text**, and inline code `code`
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    const citationMatch = /^\[(\d+)\]$/.exec(part);
    if (citationMatch) {
      const num = Number(citationMatch[1]);
      const matchedChunk = chunks.find((c) => c.citation_index === num);
      if (matchedChunk || (num >= 1 && num <= Math.max(chunks.length, 1))) {
        return (
          <CitationBadge
            key={key}
            citationNumber={num}
            chunk={matchedChunk}
            isActive={isActiveMessage && activeCitationIndex === num}
            onSelect={onSelectCitation}
          />
        );
      }
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={key} className="font-semibold">
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={key}
          className="font-mono-data rounded px-1.5 py-0.5 text-[13px]"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            color: 'var(--ink-primary)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export function MessageContent({
  content,
  chunks,
  activeCitationIndex,
  isActiveMessage,
  onSelectCitation,
}: MessageContentProps) {
  const lines = content.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let listItems: { id: string; text: string }[] = [];

  const flushList = (keySuffix: number) => {
    if (listItems.length === 0) return;
    blocks.push(
      <ul key={`list-${keySuffix}`} className="my-2 space-y-1.5 pl-5 list-disc">
        {listItems.map((item) => (
          <li key={item.id} className="leading-relaxed">
            {renderInlineSegments(
              item.text,
              chunks,
              activeCitationIndex,
              isActiveMessage,
              onSelectCitation,
              item.id,
            )}
          </li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  lines.forEach((rawLine, lineIdx) => {
    const trimmed = rawLine.trim();
    const bulletMatch = /^[-*]\s+(.+)$/.exec(trimmed);

    if (bulletMatch) {
      listItems.push({ id: `li-${lineIdx}`, text: bulletMatch[1] });
      return;
    }

    flushList(lineIdx);

    if (!trimmed) {
      return;
    }

    if (trimmed.startsWith('### ')) {
      blocks.push(
        <h4
          key={`h4-${lineIdx}`}
          className="mt-3 mb-1 text-[14.5px] font-semibold"
        >
          {renderInlineSegments(
            trimmed.slice(4),
            chunks,
            activeCitationIndex,
            isActiveMessage,
            onSelectCitation,
            `h4-${lineIdx}`,
          )}
        </h4>,
      );
      return;
    }

    if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
      const headingText = trimmed.replace(/^#{1,3}\s+/, '');
      blocks.push(
        <h3
          key={`h3-${lineIdx}`}
          className="font-serif-display mt-3 mb-1.5 text-[17px] font-semibold"
        >
          {renderInlineSegments(
            headingText,
            chunks,
            activeCitationIndex,
            isActiveMessage,
            onSelectCitation,
            `h3-${lineIdx}`,
          )}
        </h3>,
      );
      return;
    }

    blocks.push(
      <p key={`p-${lineIdx}`} className="my-1.5 leading-[1.65]">
        {renderInlineSegments(
          rawLine,
          chunks,
          activeCitationIndex,
          isActiveMessage,
          onSelectCitation,
          `p-${lineIdx}`,
        )}
      </p>,
    );
  });

  flushList(lines.length);

  return <div className="text-[14.5px]">{blocks}</div>;
}
