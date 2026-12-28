import { Fragment, useMemo, useState } from "react";
import type { Paper } from "../types";
import { authorLine, paperLink, refNumber } from "../lib/research";

type SortKey = "ref" | "relevance" | "citations" | "year";

export function PapersTable({ papers, cited }: { papers: Paper[]; cited: Set<string> }) {
  const [sort, setSort] = useState<SortKey>("ref");
  const [open, setOpen] = useState<string | null>(null);

  const rows = useMemo(() => {
    const copy = [...papers];
    copy.sort((a, b) => {
      if (sort === "ref") return refNumber(a.ref) - refNumber(b.ref);
      if (sort === "year") return (b.year ?? 0) - (a.year ?? 0);
      return (b[sort] ?? 0) - (a[sort] ?? 0);
    });
    return copy;
  }, [papers, sort]);

  if (!papers.length) return <div className="card muted">No papers yet. They appear here as the search agents report back.</div>;

  const header = (key: SortKey, label: string, cls = "") => (
    <th className={`${cls} ${sort === key ? "sorted" : ""}`}>
      <button onClick={() => setSort(key)}>{label}</button>
    </th>
  );

  return (
    <div className="card table-card">
      <table className="papers">
        <thead>
          <tr>
            {header("ref", "Ref")}
            <th>Paper</th>
            {header("year", "Year", "num")}
            {header("citations", "Cites", "num")}
            {header("relevance", "Relevance", "num")}
            <th>Source</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((p) => (
            <Fragment key={p.ref}>
              <tr className={`${p.excluded ? "excluded" : ""} ${open === p.ref ? "open" : ""}`} onClick={() => setOpen(open === p.ref ? null : p.ref)}>
                <td>
                  <span className={`ref ${cited.has(p.ref) ? "cited" : ""}`}>{p.ref}</span>
                </td>
                <td>
                  <div className="p-title">{p.title}</div>
                  <div className="muted small">
                    {authorLine(p)}
                    {p.venue ? ` · ${p.venue}` : ""}
                    {p.excluded ? " · excluded" : ""}
                  </div>
                </td>
                <td className="num">{p.year ?? "–"}</td>
                <td className="num">{p.citations.toLocaleString()}</td>
                <td className="num">
                  <span className="rel"><i style={{ width: `${Math.round((p.relevance ?? 0) * 100)}%` }} /></span>
                </td>
                <td className="small">{p.source}</td>
              </tr>
              {open === p.ref && (
                <tr className="expand">
                  <td />
                  <td colSpan={5}>
                    <p>{p.abstract ?? "No abstract available."}</p>
                    <p className="muted small">
                      Found for: {p.found_by.join("; ") || "–"}
                      {paperLink(p) && (
                        <>
                          {" · "}
                          <a href={paperLink(p)} target="_blank" rel="noreferrer" onClick={(e) => e.stopPropagation()}>
                            Open paper ↗
                          </a>
                        </>
                      )}
                    </p>
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}
