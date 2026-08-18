"""EDGAR text plumbing: HTML→text, section extraction, filing_delta similarity.

All offline — no network. Uses a synthetic mini-filing that mimics the item
structure (TOC line + real body + trailing cross-reference) the extractor must
disambiguate.
"""
import unittest

import numpy as np

from quantlib.edgar import html_to_text, extract_sections


_FILING_10K = """
<html><body>
<table><tr><td>Item 1A. Risk Factors</td><td>12</td></tr>
<tr><td>Item 1B. Unresolved Staff Comments</td><td>20</td></tr></table>
<p>Item 1A. Risk Factors</p>
<p>{risk_body}</p>
<p>Item 1B. Unresolved Staff Comments</p>
<p>None.</p>
<p>Item 7. Management's Discussion and Analysis of Financial Condition</p>
<p>{mda_body}</p>
<p>Item 7A. Quantitative and Qualitative Disclosures</p>
<p>See note. As discussed in Item 1A. Risk Factors above, risks remain.</p>
</body></html>
"""


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.risk = "RISKBODY " * 400      # >500 chars, distinctive token
        self.mda = "MDABODY " * 400
        self.html = _FILING_10K.format(risk_body=self.risk, mda_body=self.mda)

    def test_html_to_text_strips_tags(self):
        txt = html_to_text(self.html)
        self.assertNotIn("<p>", txt)
        self.assertIn("Risk Factors", txt)

    def test_extracts_real_body_not_toc_or_xref(self):
        sec = extract_sections(html_to_text(self.html), "10-K")
        self.assertIsNotNone(sec["risk_factors"])
        self.assertIsNotNone(sec["mda"])
        # the real risk body (long) is captured, not the 1-line TOC/cross-ref
        self.assertIn("RISKBODY", sec["risk_factors"])
        self.assertGreater(len(sec["risk_factors"]), 1000)
        self.assertIn("MDABODY", sec["mda"])
        # risk section must stop at Item 1B — must not swallow the MD&A
        self.assertNotIn("MDABODY", sec["risk_factors"])

    def test_unbounded_section_is_missed_not_blobbed(self):
        # a heading with no following end-anchor → honest None, not a giant blob
        html = "<p>Item 1A. Risk Factors</p><p>" + "x " * 1000 + "</p>"
        sec = extract_sections(html_to_text(html), "10-K")
        self.assertIsNone(sec["risk_factors"])


class FilingDeltaTests(unittest.TestCase):
    def test_cosine_similarity_ranks_change(self):
        import importlib.util, os
        # import the project-12 module directly (not on default path)
        path = os.path.join(os.path.dirname(__file__), "..",
                            "studies", "text_alpha", "src", "filing_delta.py")
        spec = importlib.util.spec_from_file_location("filing_delta", path)
        fd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fd)

        base = "the company operates in competitive markets with supply risk " * 40
        same = base
        changed = base + ("a material adverse litigation and impairment event "
                          "arose this year affecting liquidity ") * 40
        sim_same = fd._tfidf_cosine(base, same)
        sim_changed = fd._tfidf_cosine(base, changed)
        self.assertAlmostEqual(sim_same, 1.0, places=6)   # identical → 1
        self.assertLess(sim_changed, sim_same)            # rewritten → lower


if __name__ == "__main__":
    unittest.main()
