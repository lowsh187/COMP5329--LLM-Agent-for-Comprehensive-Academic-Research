import type { Paper, ResearchResult, ReportReference } from "./types";

const paperId = String.raw`P[1-9]\d*`;
const chunkId = String.raw`[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}`;
// Bare percentile labels belong to the prose. An explicit citation can still name any paper ID.
const legacyPaperId = String.raw`(?!P(?:50|90|95|99)\b)` + paperId;
const marker = "\\x60?(?:\\[cite:\\b(" + paperId + "|" + chunkId + ")\\b\\]"
  + "|\\[?\\b(" + legacyPaperId + "|" + chunkId + ")\\b\\]?)\\x60?";
const markers = new RegExp(marker, "gi");
const cluster = new RegExp(marker + "(?:[ \\t]*[,;/][ \\t]*" + marker + ")*", "gi");

export function sourceHref(paper: Paper) {
  try {
    const url = new URL(paper.url);
    return ["https:", "http:"].includes(url.protocol) ? url.href : undefined;
  } catch {
    return undefined;
  }
}

function authorYear(paper: Paper) {
  const author = paper.authors[0]?.trim();
  const surname = author?.includes(",") ? author.split(",")[0] : author?.split(/\s+/).slice(-1)[0];
  const name = surname ? surname + (paper.authors.length > 1 ? " et al." : "") : paper.title;
  const year = paper.published?.match(/\b(?:19|20)\d{2}\b/)?.[0];
  return year ? name + ", " + year : name;
}

function pageLabel(binding: ReportReference) {
  if (!binding.page) return "";
  return binding.page_end && binding.page_end !== binding.page
    ? binding.page + "–" + binding.page_end : String(binding.page);
}

function decodeLegacyText(value: string) {
  // Some old exports store UTF-8 bytes decoded as Latin-1. Only repair a lossless whole-string round trip.
  if (!/[\u00c2\u00c3\u00e2][\u0080-\u00bf]/.test(value) || /[^\u0000-\u00ff]/.test(value)) return value;
  try {
    const bytes = Uint8Array.from(value, (character) => character.charCodeAt(0));
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return value;
  }
}

export function reportCitationRenderer(result: ResearchResult, missingLabel: string) {
  const references = new Map<string, ReportReference>();
  const audited = result.claim_ledger?.entries ?? [];
  for (const { source } of audited) {
    if (source?.chunk_id) references.set(source.chunk_id.toUpperCase(), source);
  }
  for (const [id, reference] of Object.entries(result.report_references ?? {})) {
    references.set(id.toUpperCase(), reference);
  }
  const legacyPaperIds = !result.agent_execution || result.report_references == null;
  const resolve = (id: string) => {
    const binding = references.get(id) ?? (legacyPaperIds && /^P[1-9]\d*$/.test(id) ? { paper_id: id } : undefined);
    if (!binding || !/^P[1-9]\d*$/.test(binding.paper_id)) return undefined;
    const paper = result.papers[Number(binding.paper_id.slice(1)) - 1];
    return paper ? { binding, paper } : undefined;
  };
  const used = new Set<Paper>();
  const missing = new Set<string>();
  const links = new Map<string, string>();
  function render(value: string) {
    const text = decodeLegacyText(value);
    return text.replace(cluster, (span: string, ...args: unknown[]) => {
      const offset = Number(args[args.length - 2]);
      const sources = new Map<Paper, Set<string>>();
      let unresolved = false;
      const ids = Array.from(span.matchAll(markers), ([, explicit, legacy]) => (explicit ?? legacy).toUpperCase());
      for (const id of ids) {
        const source = resolve(id);
        if (!source) {
          missing.add(id);
          unresolved = true;
          continue;
        }
        used.add(source.paper);
        const pages = sources.get(source.paper) ?? new Set<string>();
        const page = pageLabel(source.binding);
        if (page) pages.add(page);
        sources.set(source.paper, pages);
      }
      const labels = Array.from(sources, ([paper, pages]) => authorYear(paper) + (pages.size
        ? (pages.size > 1 || [...pages][0].includes("–") ? ", pp. " : ", p. ") + [...pages].join(", ") : ""));
      if (unresolved) labels.push(missingLabel);
      const label = labels.join("; ");
      if (sources.size === 1 && !unresolved) {
        for (const id of ids) {
          if (references.has(id)) {
            links.set(label, id);
            break;
          }
        }
      }
      const insideParentheses = /\([^()]*$/.test(text.slice(0, offset));
      return /^\[cite:/i.test(span) && !insideParentheses ? "(" + label + ")" : label;
    });
  }
  return { render, resolve, used, missing, links };
}

export function readerProposal(value: string) {
  const sections = value.split(/(?=^#{1,6}[ \t])/m);
  return sections
    .filter((section) => !/^#{1,6}[ \t]+(?:\d+[.)]\s*)?(?:evidence citation index|internal evidence index|tool execution log)(?:\b|$)/i.test(section.trimStart()))
    .join("")
    .replace(/\*\*(?:Approved primary comparison|Primary outcome|Assessment time)\s*\(verbatim\):\*\*\s*/gi, "")
    .replace(/\x60body_chunk_count=0\x60, so /g, "Only the abstract was available, so ")
    .replace(/ \x60body_chunk_count=0\x60[.]/g, " Only the abstract was available.")
    .replace(/ \(all \x60body_chunk_count=0\x60\)/g, " (abstracts only)")
    .replace(/have \x60body_chunk_count=0\x60/g, "are available here as abstracts");
}

export function referenceLine(paper: Paper) {
  const details = [paper.authors.join(", "), paper.published?.match(/\b(?:19|20)\d{2}\b/)?.[0], paper.title].filter(Boolean);
  return details.join(". ") + ".";
}

export function hasProposalBibliography(proposal: string) {
  return /^ {0,3}#{1,6}[ \t]+(?:\d+[.)][ \t]*)?(?:references|bibliography|works cited|参考文献|参考书目)[ \t]*#*[ \t]*\r?$/im.test(proposal);
}

export function proposalMarkdown(topic: string, proposal: string, papers: Iterable<Paper>, referencesHeading: string) {
  const lines = hasProposalBibliography(proposal) ? []
    : Array.from(papers, (paper) => "- " + referenceLine(paper) + (sourceHref(paper) ? " " + sourceHref(paper) : ""));
  return (/^#\s/m.test(proposal) ? "" : "# " + topic.replace(/\s+/g, " ") + "\n\n")
    + proposal.trim() + (lines.length ? "\n\n## " + referencesHeading + "\n\n" + lines.join("\n") : "") + "\n";
}
