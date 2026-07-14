import { useEffect, useState } from "react";
import { marked } from "marked";
import { api } from "../api";

/**
 * Docs viewer: renders the repository's canonical docs/*.md files, fetched
 * live from disk through the bridge. Single source of truth — the studio can
 * never drift from the markdown documentation.
 */
export function DocsView({ slug }: { slug: string }) {
  const [docs, setDocs] = useState<{ slug: string; title: string }[]>([]);
  const [html, setHtml] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .docs()
      .then((payload) => setDocs(payload.docs))
      .catch(() => setDocs([]));
  }, []);

  useEffect(() => {
    setError(null);
    api
      .doc(slug)
      .then((payload) => setHtml(rewriteLinks(marked.parse(payload.markdown, { async: false }) as string)))
      .catch(() => setError("Document not found."));
  }, [slug]);

  return (
    <div className="docs-layout">
      <nav className="docs-nav" aria-label="Documentation">
        {docs.map((doc) => (
          <a key={doc.slug} href={`#/docs/${doc.slug}`} className={doc.slug === slug ? "active" : ""}>
            {doc.title}
          </a>
        ))}
      </nav>
      <article className="markdown">
        {error ? (
          <div className="error-box" role="alert">
            {error}
          </div>
        ) : (
          // Trusted local content: the bridge only serves whitelisted files
          // from this repository's docs/ directory.
          <div dangerouslySetInnerHTML={{ __html: html }} />
        )}
      </article>
    </div>
  );
}

const slugByFile: Record<string, string> = {
  "README.md": "readme",
  "getting-started.md": "getting-started",
  "tutorial.md": "tutorial",
  "language.md": "language",
  "cli.md": "cli",
  "comparisons.md": "comparisons",
  "how-to.md": "how-to",
  "explanation.md": "explanation",
  "scheduling.md": "scheduling",
  "hybrid-execution.md": "hybrid-execution",
  "fusion.md": "fusion",
  "hardware-calibration.md": "hardware-calibration",
  "benchmark-suite.md": "benchmark-suite",
  "study.md": "study",
  "publication-evaluation.md": "publication-evaluation",
  "learning-path.md": "learning-path",
};

/** Rewrites relative .md links into viewer routes so navigation stays in-app. */
export function rewriteLinks(html: string): string {
  return html.replace(/href="([^"]+)"/g, (full, href: string) => {
    if (/^https?:\/\//.test(href)) return `${full} target="_blank" rel="noreferrer"`;
    const clean = href.replace(/^\.\//, "").replace(/^docs\//, "").split("#")[0];
    const slug = slugByFile[clean];
    return slug ? `href="#/docs/${slug}"` : full;
  });
}
