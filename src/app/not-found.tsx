import Link from "next/link";

export default function NotFound() {
  return (
    <section className="panel-card mx-auto mt-10 max-w-[520px] p-8 text-center">
      <p className="font-mono text-[12px] font-semibold uppercase tracking-wide text-[#4338CA]">
        HTTP 404
      </p>
      <h1 className="mt-2 font-[family-name:var(--font-display)] text-[24px] font-bold tracking-tight text-[#111827]">
        Route not found
      </h1>
      <p className="mt-2 text-[14px] text-[#4B5563]">
        The requested path does not exist in looprag. Return to the Studio to run a control-loop trace.
      </p>
      <div className="mt-6 flex items-center justify-center gap-2">
        <Link
          href="/"
          className="inline-flex items-center rounded-lg bg-[#111827] px-4 py-2 text-[13px] font-semibold text-white hover:bg-[#1F2937] transition-colors whitespace-nowrap shrink-0"
        >
          Back to Studio
        </Link>
        <Link
          href="/traces"
          className="inline-flex items-center rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] px-4 py-2 text-[13px] font-medium text-[#111827] hover:bg-[#F3F4F6] transition-colors whitespace-nowrap shrink-0"
        >
          View Traces
        </Link>
      </div>
    </section>
  );
}
