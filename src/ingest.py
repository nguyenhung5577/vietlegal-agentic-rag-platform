import os
import re
import unicodedata
import yaml
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.legal_graph import GraphEdge, GraphNode, LegalGraph


MAX_NODE_CHARS = 1800


@dataclass
class LegalNode:
    text: str
    metadata: Dict
    article_id: str


@dataclass
class AmendmentPatch:
    patch_id: str
    source_doc_number: str
    source_doc_title: str
    target_doc_number: str
    target_article_number: str
    target_article_id: str
    target_clauses: List[str]
    action: str  # "AMENDS" | "REPEALS" | "SUPPLEMENTS" | "REPLACES_TERM"
    effective_date: str
    issued_date: str
    text: str
    clause_header: str


def _safe_id(value: str) -> str:
    value = re.sub(r"\s+", "_", value.strip())
    return re.sub(r"[^0-9A-Za-zÀ-ỹ_/-]+", "_", value).replace("/", "_")


def _normalize_ascii(value: str) -> str:
    value = unicodedata.normalize("NFD", value or "")
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", value.lower()).strip()


def _extract_effective_date(content: str, fallback_issued_date: str = "") -> str:
    """Extract effective date from 'Hiệu lực thi hành' clauses, e.g. 'ngày 01 tháng 7 năm 2025'."""
    match = re.search(
        r"có\s+hiệu\s+lực\s+thi\s+hành\s+(?:kể\s+)?từ\s+ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
        content,
        re.IGNORECASE,
    )
    if match:
        d, m, y = match.groups()
        return f"{y}-{m.zfill(2)}-{d.zfill(2)}"
    return fallback_issued_date


def _detect_amendment_action(header_and_body: str) -> str:
    norm = _normalize_ascii(header_and_body[:350])
    if "bai bo" in norm:
        return "REPEALS"
    if "thay the tu" in norm or "thay the cum tu" in norm:
        return "REPLACES_TERM"
    if norm.startswith("bo sung") or re.search(r"^\d+\.\s*bo sung\b", norm):
        return "SUPPLEMENTS"
    return "AMENDS"


def _extract_target_clauses(header_and_body: str) -> List[str]:
    """Extract clause/point identifiers referenced in an amendment header."""
    first_block = header_and_body.split("như sau:", 1)[0]
    clauses: List[str] = []
    for m in re.finditer(r"khoản\s+(\d+[a-z]?)", first_block, re.IGNORECASE):
        val = m.group(1)
        if val not in clauses:
            clauses.append(val)
    # Also scan sub-items like 'a) Bãi bỏ khoản 3 và khoản 4;'
    for m in re.finditer(r"(?:bãi bỏ|sửa đổi,?\s*bổ sung|bổ sung)\s+khoản\s+(\d+[a-z]?)(?:\s+và\s+khoản\s+(\d+[a-z]?))?", header_and_body[:600], re.IGNORECASE):
        for g in m.groups():
            if g and g not in clauses:
                clauses.append(g)
    return clauses


class HierarchicalLegalIngestor:
    def __init__(self, input_dir: str):
        self.input_dir = input_dir
        self.chapter_pattern = re.compile(r"^##\s+(Chương\s+.+)$", re.MULTILINE | re.IGNORECASE)
        self.article_pattern = re.compile(
            r"^(?:###\s+|\*\*)(Điều\s+\d+[a-z]?\..+?)(?:\*\*)?$",
            re.MULTILINE | re.IGNORECASE,
        )
        self.clause_pattern = re.compile(r"\n(\d+\.|[a-zđ]\))\s", re.IGNORECASE)
        self.numbered_item_pattern = re.compile(r"(?:^|\n)(\d+)\.\s+")
        self.phuluc_pattern = re.compile(r"^(PHỤ LỤC\s+[IVXLCDM]+[^\n]*)", re.MULTILINE | re.IGNORECASE)
        self.table_row_pattern = re.compile(r"^Theo mục\s+'(.+?)'.*?có các thông tin chi tiết sau:\s*(.+)$", re.DOTALL)
        self.section_pattern = re.compile(r"^([A-ZĐ]\.\s+.+|\d+\.\s+.+|[IVXLCDM]+\.\s+.+)$")

        # Dynamic registry mapping normalized law/decree names -> canonical doc_number
        self.doc_registry: Dict[str, str] = {
            "luat doanh nghiep": "59/2020/QH14",
            "luat dau tu 2020": "61/2020/QH14",
            "luat dau tu": "143/2025/QH15",
            "nghi dinh 31": "31/2021/NĐ-CP",
            "nghi dinh 47": "47/2021/NĐ-CP",
            "nghi dinh 153": "153/2020/NĐ-CP",
            "nghi dinh 168": "168/2025/NĐ-CP",
        }

    def _register_preamble_docs(self, content: str) -> Dict[str, str]:
        """Extract 'Luật <Tên> số <Số hiệu>' mappings from a statute preamble."""
        local_map: Dict[str, str] = {}
        preamble = content[:4000]
        pattern = re.compile(
            r"((?:Luật|Nghị định|Thông tư|Quyết định)\s+[A-ZÀ-Ỹa-zà-ỹ0-9,\s\-]{2,80}?)\s+số\s+(\d+/\d+/[A-ZĐ0-9\-]+)",
            re.IGNORECASE,
        )
        for m in pattern.finditer(preamble):
            name = _normalize_ascii(m.group(1))
            num = m.group(2).strip()
            local_map[name] = num
        return local_map

    def _extract_doc_title(self, content: str, frontmatter: dict) -> str:
        doc_num = frontmatter.get("number", "")
        issued_date = frontmatter.get("issued_date", "")
        year = issued_date[:4] if issued_date else ""

        match = re.search(
            r"^#\s+(LUẬT|NGHỊ ĐỊNH|THÔNG TƯ|QUYẾT ĐỊNH)\s*$\n+\s*(.+?)$",
            content,
            re.MULTILINE,
        )
        if match:
            doc_type = match.group(1).strip()
            doc_name = match.group(2).strip()
            if doc_type == "LUẬT":
                title = f"Luật {doc_name.capitalize()}"
                return f"{title} {year}" if year else title
            return f"{doc_type.capitalize()} {doc_num}" if doc_num else doc_type.capitalize()

        return f"Văn bản {doc_num}"

    def _is_amending_document(self, content: str) -> bool:
        head = _normalize_ascii(content[:1500])
        return "sua doi, bo sung mot so dieu" in head

    def parse_file_with_patches(self, file_path: str) -> Tuple[List[LegalNode], List[AmendmentPatch]]:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        frontmatter: Dict = {}
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                frontmatter = yaml.safe_load(parts[1]) or {}
                main_content = parts[2]
            else:
                main_content = content
        else:
            main_content = content

        doc_num = str(frontmatter.get("number", "Unknown")).strip()
        issued_date = str(frontmatter.get("issued_date", "")).strip()
        effective_date = str(frontmatter.get("effective_date", "")).strip() or _extract_effective_date(
            main_content, fallback_issued_date=issued_date
        )
        doc_title = self._extract_doc_title(main_content, frontmatter)
        frontmatter["title"] = doc_title
        frontmatter["effective_date"] = effective_date
        frontmatter.setdefault("status", "active")

        preamble_docs = self._register_preamble_docs(main_content)
        norm_title = _normalize_ascii(doc_title)
        if norm_title and doc_num != "Unknown":
            self.doc_registry.setdefault(norm_title, doc_num)

        legal_body, appendix_body = self._split_legal_body_and_appendices(main_content)
        nodes = self._parse_articles(legal_body, frontmatter, doc_num, doc_title, preamble_docs)
        nodes.extend(self._parse_phuluc(appendix_body, frontmatter, doc_num, doc_title))

        patches: List[AmendmentPatch] = []
        if self._is_amending_document(main_content):
            patches = self._parse_amendment_patches(
                legal_body,
                doc_num=doc_num,
                doc_title=doc_title,
                effective_date=effective_date,
                issued_date=issued_date,
                preamble_docs=preamble_docs,
            )
            # Also add each amendment patch as a searchable LegalNode so vector/BM25 can hit it directly
            for patch in patches:
                patch_text = (
                    f"[{doc_title} ({doc_num})] [Cập nhật {patch.action} Điều {patch.target_article_number} "
                    f"({patch.target_doc_number}), hiệu lực {patch.effective_date}]\n{patch.text}"
                )
                patch_meta = {
                    **frontmatter,
                    "chapter": f"Sửa đổi {patch.target_doc_number}",
                    "article": f"Sửa đổi Điều {patch.target_article_number} ({patch.target_doc_number}) — {patch.clause_header[:90]}",
                    "article_number": patch.target_article_number,
                    "article_id": patch.patch_id,
                    "chunk_type": "amendment_patch",
                    "target_doc_number": patch.target_doc_number,
                    "target_article_id": patch.target_article_id,
                    "amendment_action": patch.action,
                    "cross_references": patch.target_article_id,
                }
                nodes.append(LegalNode(text=patch_text, metadata=patch_meta, article_id=f"{patch.patch_id}_C1"))

        return nodes, patches

    def parse_file(self, file_path: str) -> List[LegalNode]:
        nodes, _ = self.parse_file_with_patches(file_path)
        return nodes

    def _resolve_target_doc_from_article_header(self, art_title: str, preamble_docs: Dict[str, str]) -> Optional[str]:
        norm_header = _normalize_ascii(art_title)
        # Prefer preamble mappings (longest key first to avoid matching 'luat dau tu' before 'luat dau tu cong')
        combined = {**self.doc_registry, **preamble_docs}
        for name, num in sorted(combined.items(), key=lambda kv: len(kv[0]), reverse=True):
            if name in norm_header:
                return num
        return None

    def _parse_amendment_patches(
        self,
        legal_body: str,
        doc_num: str,
        doc_title: str,
        effective_date: str,
        issued_date: str,
        preamble_docs: Dict[str, str],
    ) -> List[AmendmentPatch]:
        patches: List[AmendmentPatch] = []
        for _chap_title, chap_content in self._split_with_headers(legal_body, self.chapter_pattern):
            for art_title, art_content in self._split_with_headers(chap_content, self.article_pattern):
                norm_art = _normalize_ascii(art_title)
                if "sua doi" not in norm_art and "bo sung" not in norm_art and "bai bo" not in norm_art:
                    continue

                target_doc = self._resolve_target_doc_from_article_header(art_title, preamble_docs)
                if not target_doc:
                    continue

                # Case A: Single-target article (e.g. "Điều 2. Sửa đổi, bổ sung điểm b khoản 2 Điều 12 của Luật...")
                header_art_match = re.search(r"Điều\s+(\d+[a-z]?)\s+của\s+", art_title, re.IGNORECASE)
                if header_art_match:
                    target_art_num = header_art_match.group(1)
                    target_article_id = _safe_id(f"{target_doc}_A{target_art_num}")
                    patch_id = _safe_id(f"{doc_num}_PATCH_{target_doc}_A{target_art_num}")
                    patches.append(
                        AmendmentPatch(
                            patch_id=patch_id,
                            source_doc_number=doc_num,
                            source_doc_title=doc_title,
                            target_doc_number=target_doc,
                            target_article_number=target_art_num,
                            target_article_id=target_article_id,
                            target_clauses=_extract_target_clauses(art_title + "\n" + art_content),
                            action=_detect_amendment_action(art_title + "\n" + art_content),
                            effective_date=effective_date,
                            issued_date=issued_date,
                            text=art_content.strip(),
                            clause_header=art_title.strip(),
                        )
                    )
                    continue

                # Case B: Multi-clause amending article (e.g. "Điều 1. Sửa đổi, bổ sung Luật Doanh nghiệp" with 1., 2., ..., 28.)
                items = self._split_top_level_numbered_items(art_content)
                for idx, item_text in items:
                    first_line = item_text.splitlines()[0].strip()
                    art_ref = re.search(r"Điều\s+(\d+[a-z]?)\b", first_line, re.IGNORECASE)
                    if not art_ref:
                        continue
                    target_art_num = art_ref.group(1)
                    target_article_id = _safe_id(f"{target_doc}_A{target_art_num}")
                    patch_id = _safe_id(f"{doc_num}_P{idx}_{target_doc}_A{target_art_num}")
                    patches.append(
                        AmendmentPatch(
                            patch_id=patch_id,
                            source_doc_number=doc_num,
                            source_doc_title=doc_title,
                            target_doc_number=target_doc,
                            target_article_number=target_art_num,
                            target_article_id=target_article_id,
                            target_clauses=_extract_target_clauses(item_text),
                            action=_detect_amendment_action(item_text),
                            effective_date=effective_date,
                            issued_date=issued_date,
                            text=item_text.strip(),
                            clause_header=first_line,
                        )
                    )
        return patches

    def _split_top_level_numbered_items(self, text: str) -> List[Tuple[str, str]]:
        """Split numbered clauses 1., 2., ..., 28. that start at line beginning (ignoring quoted text)."""
        matches = list(re.finditer(r"(?:^|\n)(\d+)\.\s+(?=[A-ZÀ-Ỹ])", text))
        if not matches:
            return []
        items: List[Tuple[str, str]] = []
        for i, m in enumerate(matches):
            # Ignore numbered items inside quotes like “5. Cổ tức...”
            start = m.start()
            line_start = text.rfind("\n", 0, m.start() + 1) + 1
            prefix = text[line_start : m.start()].strip()
            if prefix.startswith("“") or prefix.startswith('"'):
                continue
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.start() : end].strip()
            items.append((m.group(1), body))
        return items

    def _split_legal_body_and_appendices(self, content: str) -> Tuple[str, str]:
        first_appendix = self.phuluc_pattern.search(content)
        if not first_appendix:
            return content, ""
        return content[: first_appendix.start()].rstrip(), content[first_appendix.start() :].lstrip()

    def _parse_articles(
        self,
        content: str,
        frontmatter: dict,
        doc_num: str,
        doc_title: str,
        preamble_docs: Dict[str, str],
    ) -> List[LegalNode]:
        nodes = []
        for chap_title, chap_content in self._split_with_headers(content, self.chapter_pattern):
            for art_title, art_content in self._split_with_headers(chap_content, self.article_pattern):
                art_match = re.search(r"Điều\s+(\d+[a-z]?)", art_title, re.IGNORECASE)
                if not art_match:
                    continue

                art_num = art_match.group(1)
                base_id = _safe_id(f"{doc_num}_A{art_num}")
                chunks = self._split_article_content(art_content)

                for i, chunk_text in enumerate(chunks, start=1):
                    if not chunk_text.strip():
                        continue
                    contextual_text = f"[{doc_title} ({doc_num})] [{chap_title}] [{art_title}]\n{chunk_text.strip()}"
                    refs = self._extract_references(
                        chunk_text,
                        current_doc_num=doc_num,
                        current_article_id=base_id,
                        preamble_docs=preamble_docs,
                    )
                    metadata = {
                        **frontmatter,
                        "chapter": chap_title,
                        "article": art_title,
                        "article_number": art_num,
                        "clause_idx": i,
                        "article_id": base_id,
                        "chunk_type": "article",
                        "cross_references": ";".join(refs),
                    }
                    nodes.append(LegalNode(text=contextual_text, metadata=metadata, article_id=f"{base_id}_C{i}"))
        return nodes

    def _split_article_content(self, text: str) -> List[str]:
        if len(text) <= MAX_NODE_CHARS:
            return [text]

        clauses = self._split_by_clauses(text)
        chunks = []
        for clause in clauses:
            chunks.extend(self._split_long_text(clause, MAX_NODE_CHARS))
        return chunks

    def _parse_phuluc(self, content: str, frontmatter: dict, doc_num: str, doc_title: str) -> List[LegalNode]:
        nodes = []
        if not content.strip():
            return nodes

        pl_matches = list(self.phuluc_pattern.finditer(content))
        for i, pl_match in enumerate(pl_matches):
            pl_title = pl_match.group(1).strip()
            pl_start = pl_match.end()
            pl_end = pl_matches[i + 1].start() if i + 1 < len(pl_matches) else len(content)
            pl_body = content[pl_start:pl_end].strip()

            roman = re.search(r"PHỤ LỤC\s+([IVXLCDM]+)", pl_title, re.IGNORECASE)
            pl_token = f"PLUC_{roman.group(1)}" if roman else f"PLUC_{i + 1}"
            units = self._split_appendix_units(pl_body)

            for j, unit in enumerate(units, start=1):
                unit_title = self._appendix_unit_title(unit, j)
                base_id = _safe_id(f"{doc_num}_{pl_token}_U{j:04d}")
                text = f"[{doc_title} ({doc_num})] [{pl_title}] [{unit_title}]\n{unit.strip()}"
                metadata = {
                    **frontmatter,
                    "chapter": pl_title,
                    "article": f"{pl_title} - {unit_title}",
                    "appendix": pl_title,
                    "article_id": base_id,
                    "chunk_type": "appendix",
                    "cross_references": "",
                }
                nodes.append(LegalNode(text=text, metadata=metadata, article_id=f"{base_id}_C0"))

        return nodes

    def _split_appendix_units(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        units: List[str] = []
        buffer: List[str] = []

        def flush_buffer():
            if buffer:
                units.extend(self._split_long_text("\n\n".join(buffer), MAX_NODE_CHARS))
                buffer.clear()

        for paragraph in paragraphs:
            if paragraph.startswith("Theo mục"):
                flush_buffer()
                units.extend(self._split_long_text(paragraph, MAX_NODE_CHARS))
                continue

            first_line = paragraph.splitlines()[0].strip()
            starts_section = bool(self.section_pattern.match(first_line))
            if starts_section and buffer:
                flush_buffer()

            if sum(len(p) for p in buffer) + len(paragraph) > MAX_NODE_CHARS:
                flush_buffer()
            buffer.append(paragraph)

        flush_buffer()
        return units

    def _appendix_unit_title(self, text: str, idx: int) -> str:
        table_match = self.table_row_pattern.match(text)
        if table_match:
            return table_match.group(1).strip()[:120]

        for line in text.splitlines():
            clean = line.strip(" *")
            if clean:
                return clean[:120]
        return f"Mục {idx}"

    def _split_with_headers(self, text: str, pattern: re.Pattern) -> List[tuple]:
        matches = list(pattern.finditer(text))
        if not matches:
            return [("Nội dung không phân chương", text)]

        results = []
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            header = match.group(1).strip()
            body = text[match.end() : end].strip()
            results.append((header, body))
        return results

    def _split_by_clauses(self, text: str) -> List[str]:
        parts = self.clause_pattern.split(text)
        if len(parts) < 2:
            return [text]

        clauses = []
        intro = parts[0].strip()
        if intro:
            clauses.append(intro)

        for i in range(1, len(parts), 2):
            marker = parts[i]
            body = parts[i + 1] if i + 1 < len(parts) else ""
            clause = f"{marker} {body}".strip()
            if clause:
                clauses.append(clause)
        return clauses

    def _split_long_text(self, text: str, max_chars: int) -> List[str]:
        if len(text) <= max_chars:
            return [text]

        parts = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        chunks = []
        current = ""
        for part in parts:
            if len(part) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(part[i : i + max_chars] for i in range(0, len(part), max_chars))
                continue

            candidate = f"{current}\n{part}".strip() if current else part
            if len(candidate) > max_chars:
                chunks.append(current)
                current = part
            else:
                current = candidate

        if current:
            chunks.append(current)
        return chunks

    def _extract_references(
        self,
        text: str,
        current_doc_num: str,
        current_article_id: str,
        preamble_docs: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Extract resolved article references (fixing the legacy CURRENT_Axx bug)."""
        refs: List[str] = []
        combined_map = {**self.doc_registry, **(preamble_docs or {})}

        pattern = re.compile(
            r"Điều\s+(\d+[a-z]?)(?:\s+(?:của\s+)?(Luật này|Nghị định này|Thông tư này|(?:Nghị định|Luật|Văn bản|Thông tư)\s+[\w\s\d/.\-Đđ]{2,50}?))?(?=[,.;:\)\n]|$|\s+(?:và|hoặc|của|theo|tại|quy định))",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            art_num = match.group(1)
            doc_ref_raw = (match.group(2) or "").strip()
            doc_id = current_doc_num

            if doc_ref_raw:
                norm_ref = _normalize_ascii(doc_ref_raw)
                if norm_ref in {"luat nay", "nghi dinh nay", "thong tu nay"}:
                    doc_id = current_doc_num
                else:
                    num_match = re.search(r"(\d+/\d+/[A-ZĐ0-9\-]+)", doc_ref_raw)
                    if num_match:
                        doc_id = num_match.group(1)
                    else:
                        for name, num in sorted(combined_map.items(), key=lambda kv: len(kv[0]), reverse=True):
                            if name in norm_ref:
                                doc_id = num
                                break

            resolved_id = _safe_id(f"{doc_id}_A{art_num}")
            if resolved_id != current_article_id:
                refs.append(resolved_id)

        return sorted(set(refs))

    def build_local_graph(self, markdown_dir: Optional[str] = None) -> Tuple[List[LegalNode], LegalGraph]:
        """Ingest all markdown files in a directory and construct a LegalGraph with amendment edges."""
        target_dir = Path(markdown_dir or self.input_dir)
        all_nodes: List[LegalNode] = []
        all_patches: List[AmendmentPatch] = []

        for path in sorted(target_dir.glob("*.md")):
            nodes, patches = self.parse_file_with_patches(str(path))
            all_nodes.extend(nodes)
            all_patches.extend(patches)

        graph = LegalGraph()

        # 1. Aggregate chunks into article-level GraphNodes
        grouped: Dict[str, List[LegalNode]] = {}
        for node in all_nodes:
            base_id = node.metadata.get("article_id") or node.article_id.split("_C")[0]
            grouped.setdefault(base_id, []).append(node)

        for base_id, chunks in grouped.items():
            meta = chunks[0].metadata
            bodies = []
            for ch in chunks:
                parts = ch.text.split("\n", 1)
                bodies.append(parts[1].strip() if len(parts) > 1 else ch.text.strip())
            graph.add_node(
                GraphNode(
                    node_id=base_id,
                    node_type=str(meta.get("chunk_type", "article")),
                    doc_number=str(meta.get("number", "")),
                    doc_title=str(meta.get("title", "")),
                    article_title=str(meta.get("article", "")),
                    text="\n".join(bodies),
                    effective_date=str(meta.get("effective_date", "")),
                    issued_date=str(meta.get("issued_date", "")),
                    status=str(meta.get("status", "active")),
                    metadata={
                        "authority": meta.get("authority", ""),
                        "chapter": meta.get("chapter", ""),
                        "source": meta.get("source", ""),
                    },
                )
            )

        # 2. Add CITES edges
        for base_id, chunks in grouped.items():
            if chunks[0].metadata.get("chunk_type") == "amendment_patch":
                continue
            for ch in chunks:
                refs_raw = ch.metadata.get("cross_references", "")
                for ref_id in [r for r in refs_raw.split(";") if r]:
                    if ref_id in graph.nodes and ref_id != base_id:
                        graph.add_edge(GraphEdge(source=base_id, target=ref_id, relation="CITES"))

        # 3. Add typed AMENDMENT / REPEAL / SUPPLEMENT edges
        for patch in all_patches:
            if patch.patch_id not in graph.nodes:
                graph.add_node(
                    GraphNode(
                        node_id=patch.patch_id,
                        node_type="amendment_patch",
                        doc_number=patch.source_doc_number,
                        doc_title=patch.source_doc_title,
                        article_title=patch.clause_header,
                        text=patch.text,
                        effective_date=patch.effective_date,
                        issued_date=patch.issued_date,
                        status="active",
                    )
                )
            graph.add_edge(
                GraphEdge(
                    source=patch.patch_id,
                    target=patch.target_article_id,
                    relation=patch.action,
                    effective_date=patch.effective_date,
                    target_clauses=patch.target_clauses,
                    note=patch.clause_header,
                )
            )

        return all_nodes, graph


def main():
    ingestor = HierarchicalLegalIngestor("data/markdown")
    all_nodes, graph = ingestor.build_local_graph("data/markdown")
    print(f"Total chunks created: {len(all_nodes)}")
    print(f"LegalGraph stats: {graph.stats()}")
    graph.save("data/legal_graph_local.json")


if __name__ == "__main__":
    main()
