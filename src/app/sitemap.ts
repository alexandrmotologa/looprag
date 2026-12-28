import type { MetadataRoute } from "next";

export default function sitemap(): MetadataRoute.Sitemap {
  const baseUrl = "https://looprag.vercel.app";
  return [
    { url: `${baseUrl}/`, changeFrequency: "weekly", priority: 1.0 },
    { url: `${baseUrl}/traces`, changeFrequency: "weekly", priority: 0.7 },
    { url: `${baseUrl}/corpus`, changeFrequency: "weekly", priority: 0.7 },
  ];
}
