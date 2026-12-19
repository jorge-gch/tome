export interface SearchHit {
  chunkId: string;
  docPath: string;
  docType: "code" | "markdown" | "latex" | "pdf";
  score: number;
  startLine?: number;
  endLine?: number;
  page?: number;
}

export function formatCitation(hit: SearchHit): string {
  if (hit.page !== undefined) {
    return `[${hit.docPath}, p. ${hit.page}]`;
  }
  if (hit.startLine !== undefined && hit.endLine !== undefined) {
    return `[${hit.docPath}:L${hit.startLine}-L${hit.endLine}]`;
  }
  return `[${hit.docPath}]`;
}

export class HybridClient {
  constructor(private readonly defaultTopK: number = 10) {}

  selectTopHits(hits: SearchHit[], topK: number = this.defaultTopK): SearchHit[] {
    return [...hits].sort((a, b) => b.score - a.score).slice(0, topK);
  }
}
