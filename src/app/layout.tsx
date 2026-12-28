import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";

import "./globals.css";
import { NavBar } from "@/components/NavBar";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-jakarta",
  weight: ["500", "600", "700"],
  display: "swap",
});

const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  weight: ["400", "500", "600"],
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL("https://looprag.vercel.app"),
  title: "looprag | Corrective RAG State-Machine Debugger",
  description:
    "Interactive LangGraph Corrective RAG (CRAG) and Self-RAG cyclic control loop with SSE streaming, hybrid RRF retry, hallucination verification, and Linear Naive RAG comparison.",
  openGraph: {
    title: "looprag | Corrective RAG State-Machine Debugger",
    description:
      "Inspect live LangGraph CRAG/Self-RAG retry cycles, query rewrites, hybrid pgvector + tsvector RRF recovery, and verbatim-number grounding checks.",
    url: "https://looprag.vercel.app",
    siteName: "looprag",
    type: "website",
  },
  twitter: {
    card: "summary",
    title: "looprag | Corrective RAG State-Machine Debugger",
    description:
      "Interactive LangGraph CRAG/Self-RAG control loop with SSE streaming and Linear vs LoopRAG comparison.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jakarta.variable} ${jetbrains.variable}`}>
      <body className="min-h-screen font-sans text-[#111827] bg-[#FAFAF9]">
        <NavBar />
        <main className="mx-auto w-full max-w-[1360px] px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
          {children}
        </main>
      </body>
    </html>
  );
}
