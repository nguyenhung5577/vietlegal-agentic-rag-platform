from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retriever import LegalRetriever


class TestTemporalAmendmentRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = LegalRetriever()

    def test_exact_lookup_surfaces_2025_amendment_for_article_17(self) -> None:
        results = self.retriever.retrieve("Điều 17 Luật Doanh nghiệp 2020 quy định gì?", expand_links=False)
        self.assertTrue(results)
        top = results[0]
        self.assertEqual(top["id"], "59_2020_QH14_A17")
        self.assertEqual(top["metadata"]["temporal_status"], "amended")
        amending_docs = {a["source_doc_number"] for a in top["amendments"]}
        self.assertIn("76/2025/QH15", amending_docs)

    def test_exact_lookup_surfaces_2025_repeal_for_article_26(self) -> None:
        results = self.retriever.retrieve("Điều 26 Luật Doanh nghiệp 2020 quy định về đăng ký doanh nghiệp", expand_links=False)
        self.assertTrue(results)
        top = results[0]
        self.assertEqual(top["id"], "59_2020_QH14_A26")
        self.assertEqual(top["metadata"]["temporal_status"], "partially_repealed")
        self.assertIn("76/2025/QH15", {a["source_doc_number"] for a in top["amendments"]})

    def test_time_travel_2024_hides_2025_amendments(self) -> None:
        results = self.retriever.retrieve(
            "Điều 26 Luật Doanh nghiệp 2020 quy định gì?",
            expand_links=False,
            as_of_date="2024-12-31",
        )
        self.assertTrue(results)
        top = results[0]
        self.assertEqual(top["metadata"]["temporal_status"], "active")
        self.assertEqual(top["amendments"], [])

    def test_graph_expansion_resolves_real_citations(self) -> None:
        results = self.retriever.retrieve("Điều 4 Luật Doanh nghiệp 2020 quy định gì?", expand_links=True)
        refs = [r for r in results if r.get("is_reference")]
        self.assertTrue(len(refs) > 0, "Expected 1-hop CITES graph neighbors for Điều 4 Luật DN 2020")

    def test_phapdien_duplicate_canonicalizes_to_amended_article(self) -> None:
        self.assertEqual(self.retriever._canonicalize_node_id("Điều_12_1_LQ_31"), "59_2020_QH14_A31")
        self.assertEqual(self.retriever._canonicalize_node_id("Điều_12_1_NĐ_12_23"), "47_2021_NĐ-CP_A23")

    def test_query_aware_graph_expansion_prioritizes_relevant_neighbor(self) -> None:
        articles = {}
        for aid, sc in [("168_2025_NĐ-CP_A54", 0.85), ("59_2020_QH14_A176", 0.64)]:
            art = self.retriever._build_article_result(aid, score=sc)
            if art:
                articles[aid] = art
        self.retriever._expand_graph_neighbors(
            articles,
            max_neighbors=2,
            query_text="nghĩa vụ công bố thông tin định kỳ của doanh nghiệp nhà nước",
        )
        self.assertIn("59_2020_QH14_A109", articles)
        self.assertNotIn("59_2020_QH14_A191", articles)

    def test_select_and_format_context_preserves_all_facets_and_matches_budget(self) -> None:
        from src.agent import _select_and_format_context

        fake = [
            {
                "id": f"facet0_{i}",
                "score": 0.9 - i * 0.05,
                "is_reference": False,
                "matched_queries": [0],
                "metadata": {"title": "Luật A", "number": "1/2025/QH15", "article": f"Điều {i+1}"},
                "text": "Nội dung vế 1 " * 20,
                "amendments": [],
            }
            for i in range(6)
        ] + [
            {
                "id": "facet1_0",
                "score": 0.45,
                "is_reference": False,
                "matched_queries": [1],
                "metadata": {"title": "Luật B", "number": "59/2020/QH14", "article": "Điều 109"},
                "text": "Công bố thông tin định kỳ " * 20,
                "amendments": [{"source_doc_number": "03/2022/QH15"}],
            }
        ]
        selected, ctx = _select_and_format_context(fake)
        selected_ids = {r["id"] for r in selected}
        self.assertIn("facet1_0", selected_ids)
        self.assertIn("Điều 109", ctx)

    def test_temporal_trap_json_schema_valid(self) -> None:
        traps = json.loads((ROOT / "data" / "eval" / "temporal_amendment_trap.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(traps), 12)
        for item in traps:
            self.assertIn("id", item)
            self.assertIn("query", item)
            self.assertIn("category", item)


if __name__ == "__main__":
    unittest.main()
