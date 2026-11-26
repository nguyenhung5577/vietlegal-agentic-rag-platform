from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingest import HierarchicalLegalIngestor
from src.legal_graph import LegalGraph


class TestAmendmentParserAndLegalGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ingestor = HierarchicalLegalIngestor(str(ROOT / "data" / "markdown"))
        cls.nodes, cls.graph = cls.ingestor.build_local_graph(str(ROOT / "data" / "markdown"))

    def test_no_broken_current_references(self) -> None:
        broken = [
            n.metadata.get("cross_references", "")
            for n in self.nodes
            if "CURRENT_A" in str(n.metadata.get("cross_references", ""))
        ]
        self.assertEqual(broken, [], f"Found unresolved CURRENT_A references: {broken[:5]}")

    def test_intra_document_citation_resolved(self) -> None:
        # Điều 4 Luật DN 2020 cites Điều 88 của Luật này -> should resolve to 59_2020_QH14_A88
        out_targets = {e.target for e in self.graph.out_edges.get("59_2020_QH14_A4", []) if e.relation == "CITES"}
        self.assertIn("59_2020_QH14_A88", out_targets)

    def test_amendment_2025_patches_article_17(self) -> None:
        consolidated = self.graph.consolidate_article("59_2020_QH14_A17")
        self.assertIsNotNone(consolidated)
        assert consolidated is not None
        self.assertEqual(consolidated["status"], "amended")
        sources = [a["source_doc_number"] for a in consolidated["amendments"]]
        self.assertIn("76/2025/QH15", sources)
        self.assertIn("khoa học, công nghệ, đổi mới sáng tạo", consolidated["consolidated_text"])

    def test_amendment_2025_repeals_clauses_of_article_26(self) -> None:
        consolidated = self.graph.consolidate_article("59_2020_QH14_A26")
        self.assertIsNotNone(consolidated)
        assert consolidated is not None
        self.assertEqual(consolidated["status"], "partially_repealed")
        patch = [a for a in consolidated["amendments"] if a["source_doc_number"] == "76/2025/QH15"][0]
        self.assertEqual(patch["relation"], "REPEALS")
        self.assertEqual(patch["effective_date"], "2025-07-01")
        self.assertIn("3", patch["target_clauses"])
        self.assertIn("4", patch["target_clauses"])

    def test_temporal_as_of_date_filtering(self) -> None:
        # Before 2025-07-01, Article 26 was NOT yet repealed by 76/2025/QH15
        before_2025 = self.graph.consolidate_article("59_2020_QH14_A26", as_of_date="2024-12-31")
        assert before_2025 is not None
        self.assertEqual(before_2025["status"], "active")
        self.assertEqual(len(before_2025["amendments"]), 0)

    def test_amendment_2022_patches_article_148(self) -> None:
        consolidated = self.graph.consolidate_article("59_2020_QH14_A148")
        assert consolidated is not None
        sources = [a["source_doc_number"] for a in consolidated["amendments"]]
        self.assertIn("03/2022/QH15", sources)

    def test_graph_save_and_reload(self) -> None:
        tmp_path = ROOT / "data" / ".tmp_test_graph.json"
        try:
            self.graph.save(tmp_path)
            reloaded = LegalGraph.load(tmp_path)
            self.assertEqual(reloaded.stats(), self.graph.stats())
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if __name__ == "__main__":
    unittest.main()
