"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ClockCounterClockwise, Database, GitBranch } from "@phosphor-icons/react";

import { fetchHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Studio", icon: GitBranch },
  { href: "/traces", label: "Traces", icon: ClockCounterClockwise },
  { href: "/corpus", label: "Corpus", icon: Database },
];

export function NavBar() {
  const pathname = usePathname();
  const [backendLabel, setBackendLabel] = useState<string>("Connecting");
  const [isPg, setIsPg] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((h) => {
        if (!active) return;
        const pg = h.storage_backend === "supabase_pgvector";
        setIsPg(pg);
        setBackendLabel(pg ? "pgvector + RRF" : "SQLite WAL");
      })
      .catch(() => {
        if (!active) return;
        setBackendLabel("Offline");
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b border-[#E5E7EB] bg-[#FFFFFF]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-2 px-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3 sm:gap-6 min-w-0">
          <Link
            href="/"
            className="flex items-center gap-2 text-[#111827] hover:opacity-85 transition-opacity whitespace-nowrap shrink-0"
          >
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect width="24" height="24" rx="6" fill="#111827" />
              <path
                d="M7 13.5C7 10.4624 9.46243 8 12.5 8H16M16 8L13.75 5.75M16 8L13.75 10.25"
                stroke="#34D399"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <path
                d="M17 11.5C17 14.5376 14.5376 17 11.5 17H8M8 17L10.25 14.75M8 17L10.25 19.25"
                stroke="#FBBF24"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span className="font-[family-name:var(--font-display)] text-[15px] font-bold tracking-tight whitespace-nowrap shrink-0">
              looprag
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="flex items-center gap-0.5 sm:gap-1">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
              return (
                <Link
                  key={href}
                  href={href}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 sm:px-3 py-1.5 text-[12.5px] sm:text-[13px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? "bg-[#111827] text-white"
                      : "text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827]"
                  }`}
                >
                  <Icon size={15} weight={active ? "bold" : "regular"} className="hidden sm:inline-block shrink-0" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="hidden sm:flex items-center gap-2 shrink-0">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium tabular-nums whitespace-nowrap shrink-0 ${
              isPg
                ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]"
                : "border-[#E5E7EB] bg-[#F9FAFB] text-[#4B5563]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${isPg ? "bg-[#059669]" : "bg-[#6B7280]"}`}
              aria-hidden="true"
            />
            {backendLabel}
          </span>
        </div>
      </div>
    </header>
  );
}
