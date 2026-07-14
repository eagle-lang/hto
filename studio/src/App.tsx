import { useEffect, useState } from "react";
import { Studio } from "./pages/Studio";
import { Results } from "./pages/Results";
import { ImageLab } from "./pages/ImageLab";
import { DocsView } from "./pages/DocsView";

type Route = { page: "studio" | "results" | "image" | "docs"; docSlug: string };

function readRoute(): Route {
  const hash = location.hash.replace(/^#\/?/, "");
  if (hash.startsWith("docs")) {
    const slug = hash.split("/")[1] || "readme";
    return { page: "docs", docSlug: slug };
  }
  if (hash.startsWith("results")) return { page: "results", docSlug: "readme" };
  if (hash.startsWith("image")) return { page: "image", docSlug: "readme" };
  return { page: "studio", docSlug: "readme" };
}

const links: { href: string; label: string; page: Route["page"] }[] = [
  { href: "#/", label: "Studio", page: "studio" },
  { href: "#/results", label: "Results", page: "results" },
  { href: "#/image", label: "Image lab", page: "image" },
  { href: "#/docs", label: "Docs", page: "docs" },
];

export function App() {
  const [route, setRoute] = useState<Route>(readRoute);
  useEffect(() => {
    const sync = () => setRoute(readRoute());
    addEventListener("hashchange", sync);
    return () => removeEventListener("hashchange", sync);
  }, []);
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [route.page, route.docSlug]);

  return (
    <>
      <header className="topbar">
        <a
          className="brand"
          href="#/"
          style={{ textDecoration: "none" }}
          aria-label="HTO Studio home"
        >
          HTO <small>STUDIO</small>
        </a>
        <nav aria-label="Primary">
          {links.map((link) => (
            <a key={link.page} href={link.href} className={route.page === link.page ? "active" : ""}>
              {link.label}
            </a>
          ))}
        </nav>
      </header>
      <div className="page">
        {route.page === "studio" && <Studio />}
        {route.page === "results" && <Results />}
        {route.page === "image" && <ImageLab />}
        {route.page === "docs" && <DocsView slug={route.docSlug} />}
      </div>
      <footer className="footer">
        <span>HTO — pipeline-aware heterogeneous execution. Local studio; every artifact comes from the real compiler.</span>
        <span>LLVM 21 · Apple Metal · reproducible evaluation</span>
      </footer>
    </>
  );
}
