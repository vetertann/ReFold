"""The bundled P57 reference helpers retain positive and rejection checks offline."""

import copy
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from engine.boxpleat.layer_certificate import check_layer_order_certificate
from engine.boxpleat.signed_terminal_audit import SignedTerminalArtifactError, label_closure


class ReferenceChecks(unittest.TestCase):
    def fixture(self, name):
        run = HERE / "demo" / name
        cp = json.loads((run / "pose" / "signed_base.fold").read_text())
        cert = json.loads((run / "p57-reference" / "base-layer-certificate.json").read_text())
        points = json.loads((run / "base" / "base.fold").read_text())["vertices_coords"]
        return cp, cert, [tuple(Fraction(str(v)) for v in p) for p in points]

    def check_order(self, cp, cert, order=None):
        return check_layer_order_certificate(
            cp, cert["order"] if order is None else order,
            pair_orders=[{"faces": [a, b], "assignment": v} for a, b, v in cert["fixed_orders"]],
            constraints=cert["constraints"])

    def test_both_bundled_reference_orders_and_exact_closure(self):
        for name in ("cat", "gecko"):
            with self.subTest(name=name):
                cp, cert, points = self.fixture(name)
                result = self.check_order(cp, cert)
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["checked_pair_order_count"], len(cert["fixed_orders"]))
                self.assertEqual(sum(result["constraint_counts"].values()), len(cert["constraints"]))
                maps, _, visits = label_closure(cp, points)
                self.assertEqual(len(maps), len(cp["faces_vertices"]))
                self.assertGreater(visits, 0)

    def test_reversed_order_is_rejected(self):
        cp, cert, _ = self.fixture("cat")
        result = self.check_order(cp, cert, list(reversed(cert["order"])))
        self.assertFalse(result["valid"])
        self.assertIn("pair_order_violation", {e["type"] for e in result["errors"]})

    def test_missing_face_is_rejected_by_both_helpers(self):
        cp, cert, points = self.fixture("cat")
        cp = copy.deepcopy(cp)
        cp["faces_vertices"].pop()
        result = self.check_order(cp, cert)
        self.assertFalse(result["valid"])
        with self.assertRaises(SignedTerminalArtifactError):
            label_closure(cp, points)


if __name__ == "__main__":
    unittest.main()
