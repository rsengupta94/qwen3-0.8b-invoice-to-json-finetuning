"""Comprehensive deterministic unit tests for Stage 2 scorecard (`scripts/06_scorecard.py`)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

# Import scripts/06_scorecard.py cleanly despite leading digits in filename
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCORECARD_PATH = REPO_ROOT / "scripts" / "06_scorecard.py"
_spec = importlib.util.spec_from_file_location("scorecard_06", SCORECARD_PATH)
assert _spec is not None and _spec.loader is not None
sc = importlib.util.module_from_spec(_spec)
sys.modules["scorecard_06"] = sc
_spec.loader.exec_module(sc)


# ---------------------------------------------------------------------------
# Helpers for building synthetic test records & predictions
# ---------------------------------------------------------------------------
def make_target(
    headers: dict[str, str | None] | None = None,
    line_items: list[dict[str, str | None]] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {k: None for k in sc.HEADER_KEYS}
    if headers:
        for k, v in headers.items():
            obj[k] = v
    rows: list[dict[str, str | None]] = []
    for r in (line_items or []):
        row = {ck: r.get(ck) for ck in sc.LINE_ITEM_KEYS}
        rows.append(row)
    obj["line_items"] = rows
    return obj


def make_gt_record(
    doc_id: str = "doc_1",
    component_id: int = 1,
    headers: dict[str, str | None] | None = None,
    line_items: list[dict[str, str | None]] | None = None,
    multi_box_headers: dict[str, list[str]] | None = None,
    multi_box_lines: list[dict[str, list[str]]] | None = None,
    source: str = "pif",
    document_type: str = "tax_invoice",
    orientation: str = "portrait",
) -> dict[str, Any]:
    td = make_target(headers=headers, line_items=line_items)
    n_li = len(td["line_items"])
    mb_h = {
        k: (multi_box_headers[k] if multi_box_headers and k in multi_box_headers else ([td[k]] if td[k] is not None else []))
        for k in sc.HEADER_KEYS
    }
    mb_l: list[dict[str, list[str]]] = []
    for idx, row in enumerate(td["line_items"]):
        custom_r = multi_box_lines[idx] if (multi_box_lines and idx < len(multi_box_lines)) else {}
        mb_l.append(
            {
                ck: (custom_r[ck] if ck in custom_r else ([row[ck]] if row[ck] is not None else []))
                for ck in sc.LINE_ITEM_KEYS
            }
        )
    return {
        "doc_id": doc_id,
        "split": "val",
        "metadata": {
            "source": source,
            "document_type": document_type,
            "cluster_id": component_id,
            "component_id": component_id,
            "orientation": orientation,
            "line_item_count": n_li,
            "line_item_bucket": sc._infer_bucket(n_li),
        },
        "target_direct": td,
        "target_direct_json": json.dumps(td, ensure_ascii=False, separators=(",", ":")),
        "multi_box_candidates": {
            "headers": mb_h,
            "line_items": mb_l,
        },
    }


# ---------------------------------------------------------------------------
# 1. Canonical Normalization Tests
# ---------------------------------------------------------------------------
class TestCanonicalNormalization:
    def test_null_remains_none(self) -> None:
        for field in list(sc.HEADER_KEYS) + list(sc.LINE_ITEM_KEYS):
            assert sc.canonicalize_field(field, None) is None

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("$2,652.50", "2652.5"),
            ("2,652.50", "2652.5"),
            ("2652.5", "2652.5"),
            ("2652.500", "2652.5"),
            ("$ 2,652.50", "2652.5"),
            ("USD 2,652.50", "2652.5"),
            ("$2,652.50 USD", "2652.5"),
            ("NOK 199.60", "199.6"),
            ("DEM 132.66", "132.66"),
            ("S$ 50.00", "50"),
            ("US$ 100.00", "100"),
            ("€ 1,200.00", "1200"),
            # Accounting parentheses & trailing minus
            ("(125.00)", "-125"),
            ("($125.00)", "-125"),
            ("$(125.00)", "-125"),
            ("(1,250.50)", "-1250.5"),
            ("(125.00 USD)", "-125"),
            ("125.00-", "-125"),
            ("$125.00-", "-125"),
            ("1,269.12-", "-1269.12"),
            ("-125.00", "-125"),
            ("- $125.00", "-125"),
            ("$-125.00", "-125"),
            # Zeros
            ("0.00", "0"),
            ("$0.00", "0"),
            ("$ 00.00", "0"),
            ("(0.00)", "0"),
            ("-0.00", "0"),
            ("0.00 $", "0"),
            # Non-numeric fallback (must not parse NaN/Inf as Decimal)
            ("[Package]", "[package]"),
            ("-", "-"),
            ("NaN", "nan"),
            ("Inf", "inf"),
        ],
    )
    def test_money_normalization(self, raw: str, expected: str) -> None:
        assert sc.canonicalize_money(raw) == expected

    def test_money_equivalence(self) -> None:
        assert sc.field_values_match("amount_due", "$2,652.50", "2652.5")
        assert sc.field_values_match("amount_total_gross", "(125.00)", "125.00-")
        assert sc.field_values_match("amount", "($1,250.50)", "-1250.5")
        assert not sc.field_values_match("amount", "(125.00)", "125.00")

    @pytest.mark.parametrize(
        "a,b,expected",
        [
            ("5,223", "5223", True),
            ("5,223", "5223.0", True),
            ("5223.00", "5223", True),
            ("0.10", ".1", True),
            ("-2.0", "-2", True),
            ("4 cartons/ 200 cig.", "  4  Cartons/ 200 CIG. ", True),
            ("5", "6", False),
        ],
    )
    def test_quantity_normalization(self, a: str, b: str, expected: bool) -> None:
        assert sc.field_values_match("quantity", a, b) is expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("$", "USD"),
            ("US$", "USD"),
            ("USD$", "USD"),
            ("U.S.$", "USD"),
            ("USD", "USD"),
            ("US", "USD"),
            ("$.", "USD"),
            ("$́", "USD"),  # combining acute accent from DocILE OCR
            ("€", "EUR"),
            ("EUR", "EUR"),
            ("euro", "EUR"),
            ("£", "GBP"),
            ("gbp", "GBP"),
            ("¥", "JPY"),
            ("Yen", "JPY"),
            ("C$", "CAD"),
            ("A$", "AUD"),
            ("S$", "SGD"),
            ("₹", "INR"),
            ("CHF", "CHF"),
            ("  nok ", "NOK"),
        ],
    )
    def test_currency_normalization(self, raw: str, expected: str) -> None:
        assert sc.canonicalize_currency(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("2021-03-04", "2021-03-04"),
            ("2021/3/4", "2021-03-04"),
            ("01/17/00", "2000-01-17"),
            ("17/01/00", "2000-01-17"),
            ("02/29/00", "2000-02-29"),
            ("03/03/2021", "2021-03-03"),
            ("January 28, 1999", "1999-01-28"),
            ("Jan 28 99", "1999-01-28"),
            ("17-FEB-00", "2000-02-17"),
            ("JUN25/99", "1999-06-25"),
            ("June 7,1999", "1999-06-07"),
            ("April 3rd, 2000", "2000-04-03"),
            ("Aug. 30, 2020", "2020-08-30"),
            ("28JAN1999", "1999-01-28"),
            ("2021-Mar-04", "2021-03-04"),
            # Ambiguous stays lowercase text
            ("03/04/2021", "03/04/2021"),
        ],
    )
    def test_date_canonicalization(self, raw: str, expected: str) -> None:
        assert sc.canonicalize_date(raw) == expected

    def test_ambiguous_vs_unambiguous_date_matching(self) -> None:
        # Unambiguous matches across equivalent formats
        assert sc.dates_match("2000-01-17", "01/17/00")
        assert sc.dates_match("Jan 17, 2000", "17-JAN-00")
        assert not sc.dates_match("2000-01-18", "01/17/00")

        # Ambiguous GT ("03/04/2021"):
        # - Exact same numeric ordering matches across separators & 2-digit years
        assert sc.dates_match("03/04/2021", "03/04/2021")
        assert sc.dates_match("3/4/21", "03/04/2021")
        assert sc.dates_match("03-04-2021", "03/04/2021")
        # - Swapped ambiguous numeric MUST NOT match (prevents cross-locale swap error)
        assert not sc.dates_match("04/03/2021", "03/04/2021")
        assert not sc.dates_match("4/3/21", "03/04/2021")
        # - Unambiguous pred consistent with either MM/DD or DD/MM of GT raw string matches
        assert sc.dates_match("2021-03-04", "03/04/2021")
        assert sc.dates_match("March 4, 2021", "03/04/2021")
        assert sc.dates_match("2021-04-03", "03/04/2021")
        assert sc.dates_match("April 3, 2021", "03/04/2021")
        assert not sc.dates_match("2021-05-03", "03/04/2021")

        # Unambiguous GT ("March 4, 2021"):
        # - Ambiguous numeric pred MUST NOT falsely match via swapped locale
        assert not sc.dates_match("04/03/2021", "March 4, 2021")
        assert not sc.dates_match("03/04/2021", "April 3, 2021")
        assert sc.dates_match("2021-03-04", "March 4, 2021")
        assert not sc.dates_match("2021-04-03", "March 4, 2021")

    def test_identifier_preserves_leading_zeros_hyphens_slashes(self) -> None:
        assert sc.canonicalize_identifier("000578") == "000578"
        assert sc.canonicalize_identifier("  #000578 ") == "000578"
        assert sc.canonicalize_identifier("# 000578") == "000578"
        assert sc.canonicalize_identifier("SP-01103") == "sp-01103"
        assert sc.canonicalize_identifier("14935/10230") == "14935/10230"
        assert sc.field_values_match("invoice_number", "#000578", "000578")
        assert not sc.field_values_match("invoice_number", "578", "000578")
        assert not sc.field_values_match("customer_id", "14935-10230", "14935/10230")

    def test_freetext_normalization(self) -> None:
        assert sc.canonicalize_freetext("  Acme   Corp., ") == "acme corp"
        assert sc.canonicalize_freetext("(Net   30 Days.)") == "net 30 days"
        assert sc.canonicalize_freetext("-") == "-"


# ---------------------------------------------------------------------------
# 2. Schema Validation & Invalid JSON Handling
# ---------------------------------------------------------------------------
class TestSchemaValidity:
    def test_valid_exact_order(self) -> None:
        obj = make_target(headers={"vendor_name": "Acme"}, line_items=[{"description": "Item", "quantity": "1", "unit_price": "10", "amount": "10"}])
        parsed, jv, sv, ko, err = sc.parse_and_validate_prediction(json.dumps(obj))
        assert parsed == obj and jv and sv and ko and err is None

    def test_valid_reordered_keys(self) -> None:
        obj = make_target(headers={"vendor_name": "Acme"})
        reordered = dict(reversed(list(obj.items())))
        parsed, jv, sv, ko, err = sc.parse_and_validate_prediction(json.dumps(reordered))
        assert parsed is not None and jv and sv and not ko and err is None

    @pytest.mark.parametrize(
        "bad_pred",
        [
            None,
            "",
            "not json at all",
            "```json\n{}\n```",
            "[]",
            json.dumps({"vendor_name": "Acme"}),  # missing keys
            json.dumps({**make_target(), "extra_key": "x"}),  # extra key
            json.dumps({**make_target(), "amount_due": 125.0}),  # float instead of str|null
            json.dumps({**make_target(), "line_items": "none"}),  # non-list line_items
            json.dumps({**make_target(), "line_items": [{"description": "A"}]}),  # missing row keys
            json.dumps({**make_target(), "line_items": [{"description": "A", "quantity": 1, "unit_price": None, "amount": None}]}),  # int cell
        ],
    )
    def test_invalid_predictions_score_zero_on_all_fields(self, bad_pred: Any) -> None:
        gt = make_gt_record(
            headers={"vendor_name": "Acme", "amount_due": "100.00"},
            line_items=[{"description": "Widget", "quantity": "2", "unit_price": "50.00", "amount": "100.00"}],
        )
        res = sc.score_document(gt, bad_pred)
        assert not res["schema_valid"]
        assert res["header_tp"] == 0 and res["header_fn"] == 2
        assert res["li_gated"]["tp"] == 0 and res["li_gated"]["fn"] == 4
        assert not res["document_exact_match"]
        assert not res["header_exact_match"]

        metrics = sc.evaluate_dataset([gt], [bad_pred])
        assert metrics["validity"]["schema_valid_rate"] == 0.0
        assert metrics["headline"]["all_slot_micro_f1"] == 0.0
        assert metrics["headline"]["balanced_macro_field_f1"] == 0.0
        assert metrics["restricted_anls"]["overall"] == 0.0


# ---------------------------------------------------------------------------
# 3. Multi-Box Ground-Truth Candidate Fairness
# ---------------------------------------------------------------------------
class TestMultiBoxFairness:
    def test_header_and_line_item_secondary_candidates_score_tp(self) -> None:
        gt = make_gt_record(
            headers={"vendor_name": "ACME CORP", "invoice_number": "INV-100"},
            line_items=[{"description": "Widget A", "quantity": "2", "unit_price": "10.00", "amount": "20.00"}],
            multi_box_headers={"vendor_name": ["ACME CORP", "Acme Corporation"]},
            multi_box_lines=[{"description": ["Widget A", "Widget A (Standard)"]}],
        )
        pred = make_target(
            headers={"vendor_name": "Acme Corporation", "invoice_number": "#inv-100"},
            line_items=[{"description": "widget a (standard)", "quantity": "2.0", "unit_price": "$10", "amount": "20"}],
        )
        metrics = sc.evaluate_dataset([gt], [pred])
        assert metrics["headline"]["all_slot_micro_f1"] == 1.0
        assert metrics["headline"]["balanced_macro_field_f1"] == 1.0
        assert metrics["exact_match"]["document_exact_match"] == 1.0
        assert metrics["restricted_anls"]["overall"] == 1.0


# ---------------------------------------------------------------------------
# 4. Compatibility-Gated Hungarian Matching & Spurious-Match Gate
# ---------------------------------------------------------------------------
class TestSpuriousMatchGate:
    def test_hallucinated_row_sharing_only_quantity_1_is_rejected_zero_tp(self) -> None:
        gt = make_gt_record(
            line_items=[
                {"description": "Ergonomic Laptop Stand", "quantity": "1", "unit_price": "45.00", "amount": "45.00"}
            ]
        )
        pred = make_target(
            line_items=[
                {"description": "Hallucinated Shipping Fee", "quantity": "1", "unit_price": "12.00", "amount": "12.00"}
            ]
        )
        res = sc.score_document(gt, pred)

        # Gated Hungarian MUST reject this spurious pair -> 0 TP, 4 FP, 4 FN
        assert res["li_gated"]["n_matched_rows"] == 0
        assert res["li_gated"]["rejected_by_gate_rows"] == 1
        assert res["li_gated"]["tp"] == 0
        assert res["li_gated"]["fp"] == 4
        assert res["li_gated"]["fn"] == 4
        assert res["li_gated"]["hallucination"] == 4
        assert res["li_gated"]["omission"] == 4

        # Ungated Hungarian logged for transparency shows the spurious 1 TP it would have given
        assert res["li_ungated"]["n_matched_rows"] == 1
        assert res["li_ungated"]["tp"] == 1

        metrics = sc.evaluate_dataset([gt], [pred])
        assert metrics["line_item_metrics"]["gated_hungarian"]["f1"] == 0.0
        assert metrics["line_item_metrics"]["ungated_hungarian"]["f1"] == pytest.approx(0.25)

    def test_gate_condition_a_two_exact_cells_passes_even_without_desc_match(self) -> None:
        gt = make_gt_record(
            line_items=[
                {"description": "Alpha Service", "quantity": "3", "unit_price": "25.00", "amount": "75.00"}
            ]
        )
        pred = make_target(
            line_items=[
                {"description": "Completely Different", "quantity": "3", "unit_price": "99.00", "amount": "75.00"}
            ]
        )
        res = sc.score_document(gt, pred)
        assert res["li_gated"]["n_matched_rows"] == 1
        assert res["li_gated"]["tp"] == 2
        assert res["li_gated"]["wrong_value"] == 2

    def test_gate_condition_b_description_anls_ge_050_passes(self) -> None:
        gt = make_gt_record(
            line_items=[
                {"description": "Consulting Services", "quantity": "10", "unit_price": "100.00", "amount": "1000.00"}
            ]
        )
        # Minor typo in description (ANLS ~ 0.89 >= 0.50), wrong numbers -> row accepted via condition (b)
        pred = make_target(
            line_items=[
                {"description": "Consulting Service", "quantity": "1", "unit_price": "50.00", "amount": "50.00"}
            ]
        )
        res = sc.score_document(gt, pred)
        assert res["li_gated"]["n_matched_rows"] == 1
        assert res["li_gated"]["tp"] == 0
        assert res["li_gated"]["wrong_value"] == 4
        assert res["freetext_anls"]["description"][0] > 0.85

    def test_gate_condition_c_single_cell_gt_row_passes(self) -> None:
        gt = make_gt_record(
            line_items=[
                {"description": None, "quantity": None, "unit_price": None, "amount": "125.00"}
            ]
        )
        pred = make_target(
            line_items=[
                {"description": None, "quantity": None, "unit_price": None, "amount": "$125"}
            ]
        )
        res = sc.score_document(gt, pred)
        assert res["li_gated"]["n_matched_rows"] == 1
        assert res["li_gated"]["tp"] == 1
        assert res["document_exact_match"]

    def test_rejected_pair_does_not_block_valid_gated_assignment(self) -> None:
        # Pair (0, 0) has only 1 match (fails gate), while (0, 1) and (1, 0) each have 2 matches (pass gate)
        gt = make_gt_record(
            line_items=[
                {"description": "Row A", "quantity": "1", "unit_price": "10.00", "amount": "10.00"},
                {"description": "Row B", "quantity": "2", "unit_price": "20.00", "amount": "40.00"},
            ]
        )
        pred = make_target(
            line_items=[
                {"description": "Wrong", "quantity": "2", "unit_price": "99.00", "amount": "40.00"},  # matches GT 1 on 2 cells
                {"description": "Wrong", "quantity": "1", "unit_price": "10.00", "amount": "99.00"},  # matches GT 0 on 2 cells
            ]
        )
        res = sc.score_document(gt, pred)
        assert res["li_gated"]["n_matched_rows"] == 2
        assert res["li_gated"]["tp"] == 4


# ---------------------------------------------------------------------------
# 5. Order-Preserving Line-Item F1 & Row Kendall's Tau
# ---------------------------------------------------------------------------
class TestRowOrderMetrics:
    def test_swapped_rows_hurt_order_preserving_f1_and_kendall_tau(self) -> None:
        row0 = {"description": "Item Alpha", "quantity": "1", "unit_price": "10.00", "amount": "10.00"}
        row1 = {"description": "Item Beta", "quantity": "2", "unit_price": "25.00", "amount": "50.00"}
        gt = make_gt_record(line_items=[row0, row1])

        # Exact order
        m_exact = sc.evaluate_dataset([gt], [make_target(line_items=[row0, row1])])
        assert m_exact["line_item_metrics"]["gated_hungarian"]["f1"] == 1.0
        assert m_exact["line_item_metrics"]["order_preserving_dp"]["f1"] == 1.0
        assert m_exact["line_item_metrics"]["row_order"]["mean_kendall_tau"] == 1.0

        # Swapped order [row1, row0]
        m_swap = sc.evaluate_dataset([gt], [make_target(line_items=[row1, row0])])
        assert m_swap["line_item_metrics"]["gated_hungarian"]["f1"] == 1.0
        assert m_swap["line_item_metrics"]["order_preserving_dp"]["f1"] == pytest.approx(0.5)
        assert m_swap["line_item_metrics"]["row_order"]["mean_kendall_tau"] == pytest.approx(-1.0)
        assert m_swap["exact_match"]["document_exact_match_order_strict"] == 0.0

    def test_three_rows_partial_swap_kendall_tau(self) -> None:
        rows = [
            {"description": "First Item", "quantity": "1", "unit_price": "10", "amount": "10"},
            {"description": "Second Item", "quantity": "2", "unit_price": "20", "amount": "40"},
            {"description": "Third Item", "quantity": "3", "unit_price": "30", "amount": "90"},
        ]
        gt = make_gt_record(line_items=rows)
        # Swap first two: [1, 0, 2] -> 2 concordant ((1,2),(0,2)), 1 discordant ((1,0)) -> tau = +1/3
        m = sc.evaluate_dataset([gt], [make_target(line_items=[rows[1], rows[0], rows[2]])])
        assert m["line_item_metrics"]["gated_hungarian"]["f1"] == 1.0
        assert m["line_item_metrics"]["order_preserving_dp"]["f1"] == pytest.approx(2.0 / 3.0)
        assert m["line_item_metrics"]["row_order"]["mean_kendall_tau"] == pytest.approx(1.0 / 3.0)

    def test_duplicate_identical_rows_preserve_natural_order_tau_1(self) -> None:
        dup = {"description": "PROMOTION-BUYDOWNS", "quantity": "360", "unit_price": "0.50", "amount": "-180.00"}
        gt = make_gt_record(line_items=[dup, dup, dup])
        m = sc.evaluate_dataset([gt], [make_target(line_items=[dup, dup, dup])])
        assert m["line_item_metrics"]["row_order"]["mean_kendall_tau"] == 1.0


# ---------------------------------------------------------------------------
# 6. Empty-Table Accuracy, Null Safety, 3-Way Errors, DocILE & Slices
# ---------------------------------------------------------------------------
class TestAggregateMetricsAndSlices:
    def test_empty_table_accuracy_and_null_hallucination(self) -> None:
        gt_empty_1 = make_gt_record(doc_id="e1", component_id=1, headers={"vendor_name": "V1"}, line_items=[])
        gt_empty_2 = make_gt_record(doc_id="e2", component_id=2, headers={"vendor_name": "V2"}, line_items=[])
        gt_empty_3 = make_gt_record(doc_id="e3", component_id=3, headers={"vendor_name": "V3"}, line_items=[])

        preds = {
            "e1": make_target(headers={"vendor_name": "V1"}, line_items=[]),  # exact empty table
            "e2": make_target(
                headers={"vendor_name": "V2", "customer_id": "HALLUC"},
                line_items=[{"description": "Fake Row", "quantity": "1", "unit_price": "5", "amount": "5"}],
            ),  # hallucinated table + hallucinated header
            "e3": "{bad json",  # invalid JSON fails empty table accuracy
        }
        m = sc.evaluate_dataset([gt_empty_1, gt_empty_2, gt_empty_3], preds)
        assert m["null_safety"]["empty_table_docs"] == 3
        assert m["null_safety"]["empty_table_exact"] == 1
        assert m["null_safety"]["empty_table_accuracy"] == pytest.approx(1.0 / 3.0)
        assert m["null_safety"]["empty_table_hallucinations"] == 1
        assert m["null_safety"]["header_null_hallucinations"] == 1
        assert m["null_safety"]["header_null_slots"] == 33  # 11 null headers * 3 docs
        assert m["null_safety"]["combined_null_hallucination_rate"] == pytest.approx(2.0 / 36.0)

    def test_headline_three_way_errors_docile_and_slices(self) -> None:
        gt1 = make_gt_record(
            doc_id="d1",
            component_id=10,
            source="pif",
            document_type="tax_invoice",
            orientation="portrait",
            headers={"vendor_name": "Acme Inc", "invoice_number": "001", "amount_due": "50.00"},
            line_items=[{"description": "Paper", "quantity": "5", "unit_price": "10.00", "amount": "50.00"}],
        )
        gt2 = make_gt_record(
            doc_id="d2",
            component_id=20,
            source="ucsf",
            document_type="receipt",
            orientation="landscape",
            headers={"vendor_name": "Beta LLC", "amount_due": "20.00"},
            line_items=[],
        )
        p1 = make_target(
            headers={"vendor_name": "Acme Inc", "invoice_number": None, "amount_due": "99.00", "currency": "USD"},
            # vendor=TP, invoice=Omission, amount_due=WrongValue, currency=Hallucination
            line_items=[{"description": "Paper", "quantity": "5", "unit_price": "10.00", "amount": "50.00"}],
        )
        p2 = make_target(
            headers={"vendor_name": "Beta LLC", "amount_due": "20.00"},
            line_items=[],
        )
        m = sc.evaluate_dataset([gt1, gt2], {"d1": p1, "d2": p2})

        # Header: TP=3 (Acme, Beta, 20.00), FP=2 (99.00 wrong + USD halluc), FN=2 (001 omission + 50.00 wrong)
        hm = m["header_metrics"]["micro"]
        assert (hm["tp"], hm["fp"], hm["fn"]) == (3, 2, 2)
        assert hm["f1"] == pytest.approx(6.0 / 10.0)
        # Line items: TP=4, FP=0, FN=0 -> F1=1.0
        lm = m["line_item_metrics"]["gated_hungarian"]
        assert (lm["tp"], lm["fp"], lm["fn"]) == (4, 0, 0)
        assert lm["f1"] == 1.0
        # All-Slot Micro F1: TP=7, FP=2, FN=2 -> 14 / 18
        assert m["headline"]["all_slot_micro_f1"] == pytest.approx(14.0 / 18.0)
        # Balanced Macro F1: 0.5 * 0.6 + 0.5 * 1.0 = 0.8
        assert m["headline"]["balanced_macro_field_f1"] == pytest.approx(0.8)

        # 3-way accounting identity
        eb = m["error_breakdown"]["all_slots"]
        assert (eb["omission"], eb["hallucination"], eb["wrong_value"]) == (1, 1, 1)
        assert m["headline"]["all_slot_tp"] + eb["omission"] + eb["wrong_value"] == eb["gt_nonnull"]
        assert m["headline"]["all_slot_tp"] + eb["hallucination"] + eb["wrong_value"] == eb["pred_nonnull"]

        # DocILE KILE & LIR mappings present
        assert set(m["docile_alignment"]["kile_per_class"].keys()) == set(sc.DOCILE_KILE_MAP.values())
        assert set(m["docile_alignment"]["lir_per_class"].keys()) == set(sc.DOCILE_LIR_MAP.values())
        assert m["docile_alignment"]["kile_micro"]["f1"] == pytest.approx(hm["f1"])
        assert m["docile_alignment"]["lir_micro_gated"]["f1"] == pytest.approx(lm["f1"])

        # Restricted ANLS strictly on the 4 free-text fields (Acme, Beta, Paper -> 3 slots, all 1.0)
        assert m["restricted_anls"]["count"] == 3
        assert m["restricted_anls"]["overall"] == 1.0

        # Slices present across all 4 dimensions
        assert set(m["slices"]["source"].keys()) == {"pif", "ucsf"}
        assert set(m["slices"]["document_type"].keys()) == {"tax_invoice", "receipt"}
        assert set(m["slices"]["line_item_bucket"].keys()) == {"0", "1-5"}
        assert set(m["slices"]["orientation"].keys()) == {"portrait", "landscape"}


# ---------------------------------------------------------------------------
# 7. Paired Cluster Bootstrap Determinism & Locked Win Rule
# ---------------------------------------------------------------------------
class TestPairedClusterBootstrap:
    def _build_paired_dataset(
        self, n_clusters: int = 30, extra_correct_a: int = 2
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        gt_recs: list[dict[str, Any]] = []
        preds_a: dict[str, Any] = {}
        preds_b: dict[str, Any] = {}
        for c in range(n_clusters):
            for k in range(2):
                did = f"doc_{c}_{k}"
                gt = make_gt_record(
                    doc_id=did,
                    component_id=c,
                    headers={
                        "vendor_name": f"Vendor {c}",
                        "invoice_number": f"INV-{c}-{k}",
                        "amount_due": f"{100 + c}.00",
                        "currency": "USD",
                    },
                    line_items=[
                        {"description": f"Prod {c}", "quantity": "2", "unit_price": "50.00", "amount": "100.00"}
                    ],
                )
                gt_recs.append(gt)
                # Model B misses invoice_number and currency on every doc (6/8 TP)
                preds_b[did] = make_target(
                    headers={"vendor_name": f"Vendor {c}", "invoice_number": None, "amount_due": f"{100 + c}.00", "currency": None},
                    line_items=[{"description": f"Prod {c}", "quantity": "2", "unit_price": "50.00", "amount": "100.00"}],
                )
                # Model A recovers `extra_correct_a` fields
                pa_headers: dict[str, str | None] = {
                    "vendor_name": f"Vendor {c}",
                    "invoice_number": f"INV-{c}-{k}" if extra_correct_a >= 1 else None,
                    "amount_due": f"{100 + c}.00",
                    "currency": "USD" if extra_correct_a >= 2 else None,
                }
                preds_a[did] = make_target(
                    headers=pa_headers,
                    line_items=[{"description": f"Prod {c}", "quantity": "2", "unit_price": "50.00", "amount": "100.00"}],
                )
        res_a = sc.evaluate_dataset(gt_recs, preds_a, include_per_doc=True)["per_doc"]
        res_b = sc.evaluate_dataset(gt_recs, preds_b, include_per_doc=True)["per_doc"]
        return res_a, res_b

    def test_bootstrap_determinism_and_order_invariance(self) -> None:
        res_a, res_b = self._build_paired_dataset(n_clusters=25, extra_correct_a=2)
        bs1 = sc.paired_cluster_bootstrap(res_a, res_b, n_resamples=10_000, seed=42)
        bs2 = sc.paired_cluster_bootstrap(list(reversed(res_a)), list(reversed(res_b)), n_resamples=10_000, seed=42)
        assert bs1 == bs2
        assert bs1["n_clusters"] == 25
        assert bs1["n_resamples"] == 10_000
        assert bs1["seed"] == 42
        assert bs1["point_diff"] > 0.02
        assert bs1["ci_95"][0] > 0.0
        assert bs1["statistically_significant_win"] is True

    def test_bootstrap_locked_win_rule_requires_ge_2pp(self) -> None:
        # Construct a tiny (+0.5pp) consistent gain -> CI_low > 0, but point_diff < +2.0pp -> win MUST be False
        gt_recs = []
        pa = {}
        pb = {}
        for c in range(20):
            did = f"d_{c}"
            # 10 non-null slots per doc -> 200 slots total
            gt = make_gt_record(
                doc_id=did,
                component_id=c,
                headers={
                    "vendor_name": f"V{c}",
                    "customer_name": f"C{c}",
                    "invoice_number": f"I{c}",
                    "date_issue": "2021-01-15",
                    "currency": "USD",
                    "amount_due": "100.00",
                },
                line_items=[{"description": "Item", "quantity": "2", "unit_price": "50", "amount": "100"}],
            )
            gt_recs.append(gt)
            pa[did] = gt["target_direct"]  # 100% F1
            # Model B drops 1 field on only 2 of 20 clusters -> ~0.5% diff
            pb_obj = json.loads(gt["target_direct_json"])
            if c < 2:
                pb_obj["currency"] = None
            pb[did] = pb_obj

        res_a = sc.evaluate_dataset(gt_recs, pa, include_per_doc=True)["per_doc"]
        res_b = sc.evaluate_dataset(gt_recs, pb, include_per_doc=True)["per_doc"]
        bs = sc.paired_cluster_bootstrap(res_a, res_b, n_resamples=2000, seed=42)
        assert 0.0 < bs["point_diff"] < 0.02
        assert bs["statistically_significant_win"] is False

    def test_bootstrap_identical_models_zero_diff(self) -> None:
        res_a, _ = self._build_paired_dataset(n_clusters=10, extra_correct_a=2)
        bs = sc.paired_cluster_bootstrap(res_a, res_a, n_resamples=1000, seed=42)
        assert bs["point_diff"] == 0.0
        assert bs["ci_95"] == [0.0, 0.0]
        assert bs["statistically_significant_win"] is False


# ---------------------------------------------------------------------------
# 8. Real `val.json` Oracle & All-Null Sanity Checks
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (REPO_ROOT / "data/splits/val.json").exists(), reason="val.json not present")
class TestValJsonSanity:
    def test_val_oracle_100_percent(self) -> None:
        val_records = json.loads((REPO_ROOT / "data/splits/val.json").read_text(encoding="utf-8"))
        oracle_preds = sc.make_oracle_predictions(val_records)
        m = sc.evaluate_dataset(val_records, oracle_preds)

        assert m["validity"]["json_valid_rate"] == 1.0
        assert m["validity"]["schema_valid_rate"] == 1.0
        assert m["headline"]["all_slot_micro_f1"] == 1.0
        assert m["headline"]["balanced_macro_field_f1"] == 1.0
        assert m["header_metrics"]["micro"]["f1"] == 1.0
        assert m["line_item_metrics"]["gated_hungarian"]["f1"] == 1.0
        assert m["line_item_metrics"]["order_preserving_dp"]["f1"] == 1.0
        assert m["line_item_metrics"]["row_order"]["mean_kendall_tau"] == 1.0
        assert m["docile_alignment"]["kile_micro"]["f1"] == 1.0
        assert m["docile_alignment"]["lir_micro_gated"]["f1"] == 1.0
        assert m["exact_match"]["document_exact_match"] == 1.0
        assert m["exact_match"]["header_exact_match"] == 1.0
        assert m["null_safety"]["combined_null_hallucination_rate"] == 0.0
        assert m["null_safety"]["empty_table_accuracy"] == 1.0
        assert m["error_breakdown"]["all_slots"]["total_errors"] == 0
        assert m["restricted_anls"]["overall"] == 1.0

    def test_val_all_null_zero_f1_100_empty_table_zero_halluc(self) -> None:
        val_records = json.loads((REPO_ROOT / "data/splits/val.json").read_text(encoding="utf-8"))
        null_preds = sc.make_all_null_predictions(val_records)
        m = sc.evaluate_dataset(val_records, null_preds)

        assert m["validity"]["json_valid_rate"] == 1.0
        assert m["validity"]["schema_valid_rate"] == 1.0
        assert m["headline"]["all_slot_micro_f1"] == 0.0
        assert m["headline"]["balanced_macro_field_f1"] == 0.0
        assert m["header_metrics"]["micro"]["f1"] == 0.0
        assert m["line_item_metrics"]["gated_hungarian"]["f1"] == 0.0
        assert m["line_item_metrics"]["order_preserving_dp"]["f1"] == 0.0
        assert m["docile_alignment"]["kile_micro"]["f1"] == 0.0
        assert m["docile_alignment"]["lir_micro_gated"]["f1"] == 0.0
        assert m["exact_match"]["document_exact_match"] == 0.0
        assert m["exact_match"]["header_exact_match"] == 0.0
        assert m["null_safety"]["combined_null_hallucination_rate"] == 0.0
        assert m["null_safety"]["header_null_hallucination_rate"] == 0.0
        assert m["null_safety"]["empty_table_accuracy"] == 1.0
        assert m["error_breakdown"]["all_slots"]["hallucination"] == 0
        assert m["error_breakdown"]["all_slots"]["wrong_value"] == 0
        assert m["restricted_anls"]["overall"] == 0.0
