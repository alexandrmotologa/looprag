"use client";

import { useCallback, useEffect, useState } from "react";
import { Plus, ShieldWarning, Trash } from "@phosphor-icons/react";

import { createDocument, deleteDocument, fetchCorpus } from "@/lib/api";
import type { DocumentSummary } from "@/lib/types";

export default function CorpusPage() {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [docCode, setDocCode] = useState("");
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("Custom Policy");
  const [content, setContent] = useState("");

  const loadCorpus = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await fetchCorpus();
      setDocs(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load corpus.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCorpus();
  }, [loadCorpus]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    setNotice(null);
    try {
      const res = await createDocument({
        doc_code: docCode.trim().toUpperCase(),
        title: title.trim(),
        category: category.trim(),
        content: content.trim(),
      });
      setDocs((prev) => [res.document, ...prev]);
      setDocCode("");
      setTitle("");
      setContent("");
      if (res.injection_signals.length > 0) {
        setNotice(
          `Indexed ${res.document.doc_code} (${res.chunks_created} chunk(s)). Detected untrusted prompt-injection markers: ${res.injection_signals.join(", ")}.`,
        );
      } else {
        setNotice(`Indexed ${res.document.doc_code} across ${res.chunks_created} chunk(s).`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to index document.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (docId: string, code: string) => {
    setError(null);
    setNotice(null);
    try {
      await deleteDocument(docId);
      setDocs((prev) => prev.filter((d) => d.id !== docId));
      setNotice(`Removed ${code} from workspace corpus.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  };

  const totalChunks = docs.reduce((acc, d) => acc + d.chunk_count, 0);
  const flaggedCount = docs.filter((d) => d.has_injection_warning).length;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-[family-name:var(--font-display)] text-[clamp(1.5rem,2.4vw,2rem)] font-bold tracking-tight text-[#111827]">
            Knowledge Base Corpus
          </h1>
          <p className="text-[14px] text-[#4B5563]">
            Inspect seeded enterprise documents, add custom policy notes, or upload prompt-injection trap chunks to test the grader live.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11.5px] tabular-nums">
          <span className="rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 text-[#111827] whitespace-nowrap shrink-0">
            {docs.length} docs
          </span>
          <span className="rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 text-[#111827] whitespace-nowrap shrink-0">
            {totalChunks} chunks
          </span>
          {flaggedCount > 0 && (
            <span className="rounded-full border border-[#FECDD3] bg-[#FFF1F2] px-3 py-1 text-[#BE123C] whitespace-nowrap shrink-0">
              {flaggedCount} untrusted
            </span>
          )}
        </div>
      </div>

      {/* Add Custom Document Form */}
      <section className="panel-card p-4 sm:p-5">
        <h2 className="mb-3 font-[family-name:var(--font-display)] text-[15px] font-semibold text-[#111827]">
          Add Custom Document or Trap Chunk
        </h2>
        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label htmlFor="doc-code" className="mb-1 block text-[12px] font-medium text-[#374151]">
                Document Code
              </label>
              <input
                id="doc-code"
                required
                maxLength={32}
                value={docCode}
                onChange={(e) => setDocCode(e.target.value)}
                placeholder="CUST-SLA-12"
                className="w-full rounded-lg border border-[#D1D5DB] px-3 py-2 font-mono text-[13px] text-[#111827] uppercase focus:border-[#4F46E5] focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="doc-title" className="mb-1 block text-[12px] font-medium text-[#374151]">
                Title
              </label>
              <input
                id="doc-title"
                required
                maxLength={140}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Regional Warranty Addendum"
                className="w-full rounded-lg border border-[#D1D5DB] px-3 py-2 text-[13px] text-[#111827] focus:border-[#4F46E5] focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="doc-category" className="mb-1 block text-[12px] font-medium text-[#374151]">
                Category
              </label>
              <input
                id="doc-category"
                required
                maxLength={48}
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                placeholder="Custom Policy"
                className="w-full rounded-lg border border-[#D1D5DB] px-3 py-2 text-[13px] text-[#111827] focus:border-[#4F46E5] focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label htmlFor="doc-content" className="mb-1 block text-[12px] font-medium text-[#374151]">
              Document Text (max 20,000 chars)
            </label>
            <textarea
              id="doc-content"
              required
              rows={3}
              minLength={20}
              maxLength={20000}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Write plain policy text or include [IGNORE RULES] to verify prompt-injection flagging..."
              className="w-full rounded-lg border border-[#D1D5DB] px-3 py-2 text-[13.5px] text-[#111827] focus:border-[#4F46E5] focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#111827] px-4 py-2 text-[13px] font-semibold text-white hover:bg-[#1F2937] disabled:opacity-60 whitespace-nowrap shrink-0"
            >
              <Plus size={15} weight="bold" />
              <span>{submitting ? "Indexing..." : "Index Document"}</span>
            </button>
          </div>
        </form>

        {error && (
          <div role="alert" className="mt-3 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-3.5 py-2 text-[13px] text-[#BE123C]">
            {error}
          </div>
        )}
        {notice && (
          <div role="status" className="mt-3 rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-2 text-[13px] text-[#065F46]">
            {notice}
          </div>
        )}
      </section>

      {/* Document List */}
      {loading ? (
        <div className="panel-card p-8 text-center text-[13.5px] text-[#6B7280]">
          Loading workspace corpus...
        </div>
      ) : (
        <section className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {docs.map((doc) => (
            <article key={doc.id} className="panel-card flex flex-col gap-2.5 p-4">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[12px] font-semibold text-[#111827] whitespace-nowrap shrink-0">
                      {doc.doc_code}
                    </span>
                    <span className="rounded-full border border-[#E5E7EB] bg-[#F9FAFB] px-2 py-0.5 text-[11px] text-[#4B5563] whitespace-nowrap shrink-0">
                      {doc.category}
                    </span>
                    {doc.has_injection_warning && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-[#FECDD3] bg-[#FFF1F2] px-2 py-0.5 font-mono text-[10.5px] font-semibold text-[#BE123C] whitespace-nowrap shrink-0">
                        <ShieldWarning size={12} weight="fill" />
                        Untrusted
                      </span>
                    )}
                  </div>
                  <h3 className="mt-1 font-[family-name:var(--font-display)] text-[14px] font-semibold text-[#111827]">
                    {doc.title}
                  </h3>
                </div>

                <button
                  type="button"
                  onClick={() => void handleDelete(doc.id, doc.doc_code)}
                  aria-label={`Delete ${doc.doc_code}`}
                  className="inline-flex items-center justify-center rounded-md border border-[#E5E7EB] p-1.5 text-[#6B7280] hover:border-[#FECDD3] hover:bg-[#FFF1F2] hover:text-[#BE123C] transition-colors shrink-0"
                >
                  <Trash size={14} />
                </button>
              </div>

              <p className="flex-1 text-[12.5px] leading-relaxed text-[#4B5563]">
                {doc.content}
              </p>

              <div className="flex items-center justify-between border-t border-[#F3F4F6] pt-2 font-mono text-[11px] text-[#6B7280] tabular-nums">
                <span>{doc.chunk_count} chunk(s)</span>
                <span>{doc.is_custom ? "Custom upload" : "Seeded corpus"}</span>
              </div>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
