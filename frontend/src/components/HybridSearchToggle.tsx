import { Lightning, MagnifyingGlass, Sparkle } from '@phosphor-icons/react';
import type { SearchMode } from '../types/rag';

interface HybridSearchToggleProps {
  mode: SearchMode;
  onChange: (mode: SearchMode) => void;
  disabled?: boolean;
}

export function HybridSearchToggle({
  mode,
  onChange,
  disabled = false,
}: HybridSearchToggleProps) {
  const isHybrid = mode === 'hybrid';

  const handleSwitchToggle = () => {
    if (disabled) return;
    onChange(isHybrid ? 'dense' : 'hybrid');
  };

  return (
    <div
      className="flex flex-wrap items-center gap-2"
      role="group"
      aria-label="Retrieval search mode"
    >
      {/* Primary Hybrid Search Switch */}
      <button
        type="button"
        role="switch"
        aria-checked={isHybrid}
        disabled={disabled}
        onClick={handleSwitchToggle}
        className="flex min-h-[38px] cursor-pointer items-center gap-2.5 rounded-xl border px-3 py-1.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60"
        style={{
          backgroundColor: isHybrid
            ? 'var(--brand-primary-soft)'
            : 'var(--bg-surface)',
          borderColor: isHybrid
            ? 'var(--brand-primary)'
            : 'var(--border-subtle)',
          color: 'var(--ink-primary)',
        }}
        title="Toggle Hybrid Search (Dense semantic vectors + BM25 keyword matching + Cross-Encoder reranking)"
      >
        <span
          className="relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors"
          style={{
            backgroundColor: isHybrid
              ? 'var(--brand-primary)'
              : 'var(--border-strong)',
          }}
          aria-hidden="true"
        >
          <span
            className="inline-block h-3.5 w-3.5 rounded-full shadow-xs transition-transform"
            style={{
              backgroundColor: isHybrid
                ? 'var(--on-brand-primary)'
                : 'var(--ink-primary)',
              transform: isHybrid ? 'translateX(18px)' : 'translateX(3px)',
            }}
          />
        </span>
        <span className="flex flex-col leading-tight">
          <span className="whitespace-nowrap text-[12.5px] font-semibold">
            Hybrid Search
          </span>
          <span
            className="whitespace-nowrap text-[11px]"
            style={{
              color: isHybrid ? 'var(--brand-primary)' : 'var(--ink-secondary)',
            }}
          >
            {isHybrid ? 'Dense + BM25 + Rerank' : 'Single retriever'}
          </span>
        </span>
      </button>

      {/* Explicit Retriever Mode Selector */}
      <div
        className="inline-flex min-h-[38px] items-center rounded-xl border p-1"
        style={{
          backgroundColor: 'var(--bg-subtle)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        {(
          [
            {
              id: 'hybrid',
              label: 'Hybrid',
              icon: Lightning,
              hint: 'Dense + BM25 + RRF + Cross-Encoder',
            },
            {
              id: 'dense',
              label: 'Dense',
              icon: Sparkle,
              hint: 'Semantic vector similarity only',
            },
            {
              id: 'bm25',
              label: 'BM25',
              icon: MagnifyingGlass,
              hint: 'Exact keyword lexical match only',
            },
          ] as const
        ).map((option) => {
          const active = mode === option.id;
          const Icon = option.icon;
          return (
            <button
              key={option.id}
              type="button"
              disabled={disabled}
              onClick={() => onChange(option.id)}
              aria-pressed={active}
              title={option.hint}
              className="inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-[12px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-60"
              style={{
                backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                color: active ? 'var(--brand-primary)' : 'var(--ink-secondary)',
                boxShadow: active ? '0 1px 2px rgba(0, 0, 0, 0.06)' : 'none',
              }}
            >
              <Icon
                size={13}
                weight={active ? 'fill' : 'regular'}
                aria-hidden="true"
              />
              <span>{option.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
