from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.verifier import CitationTemporalVerifier


class TestCitationTemporalVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = CitationTemporalVerifier()
        self.sample_context = [
            {
                "id": "59_2020_QH14_A26",
                "metadata": {
                    "number": "59/2020/QH14",
                    "article": "Điều 26. Trình tự, thủ tục đăng ký doanh nghiệp",
                    "article_number": "26",
                    "temporal_status": "partially_repealed",
                    "amended_by": ["76/2025/QH15"],
                },
                "text": "1. Người thành lập doanh nghiệp nộp hồ sơ...\n--- [REPEALS] CẬP NHẬT HIỆU LỰC TỪ 2025-07-01 THEO 76/2025/QH15 ---\nBãi bỏ khoản 3 và khoản 4.",
                "amendments": [
                    {
                        "source_doc_number": "76/2025/QH15",
                        "relation": "REPEALS",
                        "effective_date": "2025-07-01",
                    }
                ],
            }
        ]

    def test_catches_hallucinated_article_citation(self) -> None:
        answer = "Theo Khoản 1 Điều 26 Luật Doanh nghiệp 59/2020/QH14 (đã sửa đổi theo 76/2025/QH15) và Điều 999 Luật Doanh nghiệp."
        report = self.verifier.verify(answer, self.sample_context)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.ungrounded_citations), 1)
        self.assertIn("999", report.ungrounded_citations[0])
        self.assertAlmostEqual(report.citation_precision, 0.5)

    def test_catches_temporal_blindness_on_repealed_article(self) -> None:
        answer = "Theo Điều 26 Luật Doanh nghiệp 59/2020/QH14, doanh nghiệp áp dụng khoản 3 và khoản 4 như bình thường."
        report = self.verifier.verify(answer, self.sample_context)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.ungrounded_citations), 0)
        self.assertEqual(len(report.temporal_warnings), 1)

    def test_passes_grounded_and_temporally_aware_answer(self) -> None:
        answer = "Theo Điều 26 Luật Doanh nghiệp 59/2020/QH14, lưu ý **Khoản 12 Điều 1 Luật số 76/2025/QH15** đã bãi bỏ khoản 3 và khoản 4 từ 01/07/2025."
        report = self.verifier.verify(answer, self.sample_context)
        self.assertTrue(report.passed)
        self.assertEqual(report.citation_precision, 1.0)
        self.assertEqual(report.temporal_warnings, [])

    def test_grounds_phapdien_codified_article_numbers(self) -> None:
        phapdien_ctx = [
            {
                "id": "Điều_22_2_LQ_57",
                "metadata": {"number": "49/2005/QH11", "article": "Điều 22.2.LQ.57. Bảo lãnh, chuyển nhượng, cầm cố"},
                "text": "Áp dụng tương tự quy định từ Điều 24 đến Điều 26.",
            },
            {
                "id": "Điều_22_2_TT_1_7",
                "metadata": {"number": "04/2013/TT-NHNN", "article": "Điều 22.2.TT.1.7. Điều kiện chiết khấu"},
                "text": "Công cụ chuyển nhượng phải phát hành hợp pháp.",
            },
        ]
        answer = "Theo Điều 57 Luật Các công cụ chuyển nhượng 49/2005/QH11 và Điều 7 Thông tư 04/2013/TT-NHNN."
        report = self.verifier.verify(answer, phapdien_ctx)
        self.assertTrue(report.passed)
        self.assertEqual(report.citation_precision, 1.0)


if __name__ == "__main__":
    unittest.main()
