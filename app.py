import copy
import json
import math
import os
import uuid
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# CONSTANTS & EXACT ROB-4 CONFIGURATION
# ==============================================================================
EXPECTED_TEAM_ID = "coconut"
EXPECTED_PATHWAY_ID = "ROB-4"
EXPECTED_COURSE = "AP Statistics"
EXPECTED_STATE_VERSION = "1.0.0"

REQUIRED_SNAPSHOT_FIELDS = [
    "team_id",
    "course",
    "pathway_id",
    "snapshot_id",
    "state_version",
    "simulation_date",
    "base_period",
    "working_days",
    "currency",
    "level_by_skill",
    "assumptions",
    "sources",
    "offerings",
    "funding",
    "cost_lines",
    "capacity",
    "ledger",
    "campaigns",
    "decisions",
]


def dec(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def fmt_usd(val: Any) -> str:
    d = dec(val)
    if d < 0:
        return f"-${abs(d):,.2f}"
    return f"${d:,.2f}"


# ==============================================================================
# INITIAL STATE & SCHEMA FACTORY
# ==============================================================================
def create_initial_state() -> Dict[str, Any]:
    return {
        "team_id": EXPECTED_TEAM_ID,
        "course": EXPECTED_COURSE,
        "pathway_id": EXPECTED_PATHWAY_ID,
        "snapshot_id": f"snap-{uuid.uuid4().hex[:8]}",
        "state_version": EXPECTED_STATE_VERSION,
        "simulation_date": "2027-01-01",
        "base_period": "monthly",
        "working_days": 20,
        "currency": "USD",
        "level_by_skill": {
            "statistical_inference": "Advanced",
            "experimental_design": "Advanced",
            "decision_under_uncertainty": "Advanced",
        },
        "assumptions": [
            {
                "id": "ASM-01",
                "name": "Base Monthly Demand (D0)",
                "value": 40,
                "unit": "kits/month",
                "source_type": "Fictional Starter Default",
            },
            {
                "id": "ASM-02",
                "name": "Build Time per Kit",
                "value": 3,
                "unit": "productive hours/unit",
                "source_type": "Fictional Starter Default",
            },
            {
                "id": "ASM-03",
                "name": "Synthetic A/B Experiment",
                "value": "n=80 (40 A, 40 B), seed=2027",
                "unit": "prospects",
                "source_type": "Synthetic Simulation Data (Not Real Market Evidence)",
            },
        ],
        "sources": [
            {
                "id": "SRC-01",
                "label": "Career Venture Lab ROB-4 Package Defaults",
                "kind": "fictional_default",
            },
            {
                "id": "SRC-02",
                "label": "sample_data/experiment.csv (rng=2027)",
                "kind": "synthetic_experiment",
            },
        ],
        "offerings": [
            {
                "id": "OFF-01",
                "name": "Standard Robotics Kit",
                "base_price": "120.00",
                "component_unit_cost": "30.00",
                "hours_per_unit": 3,
                "defect_rate": 0.0,
            }
        ],
        "funding": [
            {
                "id": "FND-01",
                "type": "Owner Contribution",
                "amount": "12000.00",
                "date": "2027-01-01",
            }
        ],
        "cost_lines": [
            # Variable costs per attempted unit ($65.00 total)
            {"id": "VC-01", "category": "variable", "name": "components_COGS", "amount": "30.00", "cash_on_attempt": False},
            {"id": "VC-02", "category": "variable", "name": "assembly_labor", "amount": "20.00", "cash_on_attempt": True},
            {"id": "VC-03", "category": "variable", "name": "packaging", "amount": "10.00", "cash_on_attempt": True},
            {"id": "VC-04", "category": "variable", "name": "warranty_consumables", "amount": "5.00", "cash_on_attempt": True},
            # Monthly fixed costs ($600.00 total)
            {"id": "FC-01", "category": "fixed", "name": "workspace", "amount": "250.00"},
            {"id": "FC-02", "category": "fixed", "name": "software", "amount": "100.00"},
            {"id": "FC-03", "category": "fixed", "name": "equipment_maintenance", "amount": "150.00"},
            {"id": "FC-04", "category": "fixed", "name": "admin", "amount": "100.00"},
        ],
        "capacity": {
            "staff_hours": 90,
            "hours_per_unit": 3,
            "opening_stock_units": 100,
            "component_unit_cost": "30.00",
        },
        "balances": {
            "owner_contribution": "12000.00",
            "equipment_assets": "4000.00",
            "pre_opening_expense": "0.00",
            "opening_inventory_value": "3000.00",
            "current_inventory_value": "3000.00",
            "current_stock_units": 100,
            "opening_cash": "5000.00",
            "current_cash": "5000.00",
            "retained_earnings": "0.00",
        },
        "ledger": [],
        "campaigns": [],
        "decisions": [],
        "processed_run_ids": [],
    }


# ==============================================================================
# DETERMINISTIC ROB-4 SIMULATION & ACCOUNTING ENGINE
# ==============================================================================
def get_cost_totals(state: Dict[str, Any]) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
    comp_unit = Decimal("0.00")
    noncomp_var = Decimal("0.00")
    fixed_total = Decimal("0.00")

    for line in state["cost_lines"]:
        amt = dec(line["amount"])
        if line["category"] == "variable":
            if line["name"] == "components_COGS":
                comp_unit += amt
            else:
                noncomp_var += amt
        elif line["category"] == "fixed":
            fixed_total += amt

    var_total = comp_unit + noncomp_var
    return comp_unit, noncomp_var, var_total, fixed_total


def simulate_rob_period(
    state: Dict[str, Any],
    period_label: str,
    requested: int,
    price: Decimal,
    staff_hours: int,
    hours_per_unit: int,
    restock_units: int,
    defect_rate: float,
    ad_cost: Decimal,
    capacity_override: Optional[int] = None,
    record_type: str = "actual",
    run_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Executes one deterministic period of the ROB-4 robotics kit & repair studio.
    Returns (updated_state, period_summary).
    """
    if requested < 0 or staff_hours < 0 or hours_per_unit <= 0 or restock_units < 0:
        raise ValueError("Quantities/hours must be nonnegative and hours_per_unit > 0.")
    if price <= Decimal("0.00"):
        raise ValueError("Price must be greater than $0.00.")
    if not (0.0 <= defect_rate <= 1.0):
        raise ValueError("Defect rate must be between 0.0 and 1.0.")

    new_state = copy.deepcopy(state)
    if run_id:
        if run_id in new_state["processed_run_ids"]:
            raise ValueError(f"Duplicate run_id rejected: '{run_id}' has already been executed.")

    comp_unit_cost, noncomp_var_per_unit, var_per_unit, fixed_expense = get_cost_totals(new_state)

    opening_stock = int(new_state["balances"]["current_stock_units"])
    opening_inv_val = dec(new_state["balances"]["current_inventory_value"])
    opening_cash = dec(new_state["balances"]["current_cash"])
    opening_re = dec(new_state["balances"]["retained_earnings"])

    # Capacity calculation
    if capacity_override is not None:
        if capacity_override < 0:
            raise ValueError("capacity_override must be nonnegative.")
        capacity = int(capacity_override)
    else:
        capacity = math.floor(staff_hours / hours_per_unit)

    available_stock = opening_stock + restock_units
    attempted = min(int(requested), capacity, available_stock)
    failed = math.floor(attempted * defect_rate)
    sold = attempted - failed

    # Income statement calculations
    revenue = dec(price * Decimal(sold))
    consumed_component_cost = dec(comp_unit_cost * Decimal(attempted))
    noncomp_var_expense = dec(noncomp_var_per_unit * Decimal(attempted))
    variable_expense = dec(var_per_unit * Decimal(attempted))
    ad_expense = dec(ad_cost)
    total_expense = dec(variable_expense + fixed_expense + ad_expense)
    operating_profit = dec(revenue - total_expense)

    # Balance sheet & cash flow calculations
    restock_cash_outflow = dec(comp_unit_cost * Decimal(restock_units))
    cash_inflow = revenue
    cash_outflow = dec(restock_cash_outflow + noncomp_var_expense + fixed_expense + ad_expense)
    closing_cash = dec(opening_cash + cash_inflow - cash_outflow)

    closing_stock = available_stock - attempted
    closing_inv_val = dec(opening_inv_val + restock_cash_outflow - consumed_component_cost)
    closing_re = dec(opening_re + operating_profit)

    summary = {
        "run_id": run_id or f"run-{uuid.uuid4().hex[:8]}",
        "period": period_label,
        "record_type": record_type,
        "fixture_override_used": capacity_override is not None,
        "requested": int(requested),
        "capacity": capacity,
        "opening_stock": opening_stock,
        "restock_units": int(restock_units),
        "attempted": attempted,
        "failed": failed,
        "sold": sold,
        "price": str(dec(price)),
        "revenue": str(revenue),
        "consumed_component_cost": str(consumed_component_cost),
        "noncomp_var_expense": str(noncomp_var_expense),
        "variable_expense": str(variable_expense),
        "fixed_expense": str(fixed_expense),
        "ad_expense": str(ad_expense),
        "total_expense": str(total_expense),
        "operating_profit": str(operating_profit),
        "restock_cash_outflow": str(restock_cash_outflow),
        "opening_cash": str(opening_cash),
        "closing_cash": str(closing_cash),
        "closing_stock": closing_stock,
        "closing_inventory_value": str(closing_inv_val),
        "closing_retained_earnings": str(closing_re),
    }

    if record_type == "actual":
        new_state["balances"]["current_stock_units"] = closing_stock
        new_state["balances"]["current_inventory_value"] = str(closing_inv_val)
        new_state["balances"]["current_cash"] = str(closing_cash)
        new_state["balances"]["retained_earnings"] = str(closing_re)
        new_state["simulation_date"] = f"{period_label}-28" if len(period_label) == 7 else period_label
        if run_id:
            new_state["processed_run_ids"].append(run_id)

        tx_date = f"{period_label}-28" if len(period_label) == 7 else period_label
        base_id = len(new_state["ledger"]) + 1
        entries = [
            {
                "id": f"LED-{base_id:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Sales Revenue",
                "amount": str(revenue),
                "cash_impact": str(revenue),
                "units": sold,
            },
            {
                "id": f"LED-{base_id+1:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Components COGS (Consumed)",
                "amount": str(-consumed_component_cost),
                "cash_impact": "0.00",
                "units": attempted,
            },
            {
                "id": f"LED-{base_id+2:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Inventory Restock Purchase",
                "amount": "0.00",
                "cash_impact": str(-restock_cash_outflow),
                "units": restock_units,
            },
            {
                "id": f"LED-{base_id+3:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Non-Component Variable Expense",
                "amount": str(-noncomp_var_expense),
                "cash_impact": str(-noncomp_var_expense),
                "units": attempted,
            },
            {
                "id": f"LED-{base_id+4:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Monthly Fixed Overhead",
                "amount": str(-fixed_expense),
                "cash_impact": str(-fixed_expense),
                "units": 0,
            },
            {
                "id": f"LED-{base_id+5:04d}",
                "run_id": summary["run_id"],
                "date": tx_date,
                "period": period_label,
                "record_type": "actual",
                "account": "Advertising Expense",
                "amount": str(-ad_expense),
                "cash_impact": str(-ad_expense),
                "units": 0,
            },
        ]
        new_state["ledger"].extend(entries)

    return new_state, summary


# ==============================================================================
# JSON SNAPSHOT VALIDATION & IMPORT/EXPORT
# ==============================================================================
def validate_snapshot_json(raw_data: Any) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    if not isinstance(raw_data, dict):
        return False, "Invalid JSON root: expected a JSON object.", None

    missing = [f for f in REQUIRED_SNAPSHOT_FIELDS if f not in raw_data]
    if missing:
        return False, f"Missing required snapshot fields: {', '.join(missing)}", None

    if raw_data.get("team_id") != EXPECTED_TEAM_ID:
        return (
            False,
            f"Team ID mismatch: expected '{EXPECTED_TEAM_ID}', got '{raw_data.get('team_id')}'. Rejected.",
            None,
        )

    if raw_data.get("state_version") != EXPECTED_STATE_VERSION:
        return (
            False,
            f"Stale or incompatible state_version: expected '{EXPECTED_STATE_VERSION}', got '{raw_data.get('state_version')}'. Rejected.",
            None,
        )

    if raw_data.get("pathway_id") != EXPECTED_PATHWAY_ID:
        return (
            False,
            f"Pathway ID mismatch: expected '{EXPECTED_PATHWAY_ID}', got '{raw_data.get('pathway_id')}'.",
            None,
        )

    try:
        datetime.strptime(str(raw_data["simulation_date"]), "%Y-%m-%d")
    except ValueError:
        return False, f"Invalid simulation_date format '{raw_data.get('simulation_date')}'. Expected YYYY-MM-DD.", None

    if not isinstance(raw_data.get("working_days"), int) or raw_data["working_days"] < 0:
        return False, "working_days must be a nonnegative integer.", None

    list_fields = [
        "assumptions",
        "sources",
        "offerings",
        "funding",
        "cost_lines",
        "ledger",
        "campaigns",
        "decisions",
    ]
    for lf in list_fields:
        if not isinstance(raw_data.get(lf), list):
            return False, f"Field '{lf}' must be a list.", None
        seen_ids = set()
        for item in raw_data[lf]:
            if isinstance(item, dict) and "id" in item:
                if item["id"] in seen_ids:
                    return False, f"Duplicate ID '{item['id']}' found in '{lf}'.", None
                seen_ids.add(item["id"])

    balances = raw_data.get("balances", {})
    if balances:
        if int(balances.get("current_stock_units", 0)) < 0:
            return False, "Negative stock units are not allowed.", None
        if dec(balances.get("current_cash", "0")) < Decimal("0.00"):
            return False, "Negative cash balance in snapshot.", None

    return True, "Snapshot validated successfully.", raw_data


# ==============================================================================
# SAMPLE DATA & AP STATISTICS ENGINE
# ==============================================================================
def load_or_generate_experiment_df() -> pd.DataFrame:
    csv_path = os.path.join("sample_data", "experiment.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(2027)
    groups = np.array(["A"] * 40 + ["B"] * 40)
    converted = np.array([1] * 12 + [0] * 28 + [1] * 20 + [0] * 20)
    perm = rng.permutation(80)
    df = pd.DataFrame(
        {
            "prospect_id": [f"P{i:03d}" for i in range(1, 81)],
            "group": groups[perm],
            "converted": converted[perm],
        }
    )
    return df


def load_or_default_fixture_df() -> pd.DataFrame:
    csv_path = os.path.join("sample_data", "monthly_fixture.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return pd.DataFrame(
        [
            {"month": "2027-01", "requested": 40, "capacity_override": 30, "ad_cost": 0},
            {"month": "2027-02", "requested": 44, "capacity_override": 30, "ad_cost": 100},
            {"month": "2027-03", "requested": 36, "capacity_override": 22, "ad_cost": 0},
        ]
    )


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_two_prop_stats(df: pd.DataFrame) -> Dict[str, float]:
    grp_a = df[df["group"] == "A"]["converted"]
    grp_b = df[df["group"] == "B"]["converted"]
    n_a, n_b = len(grp_a), len(grp_b)
    x_a, x_b = int(grp_a.sum()), int(grp_b.sum())
    p_a = x_a / n_a
    p_b = x_b / n_b
    diff = p_b - p_a

    se_unpooled = math.sqrt((p_a * (1 - p_a) / n_a) + (p_b * (1 - p_b) / n_b))
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pooled = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z_stat = diff / se_pooled if se_pooled > 0 else 0.0
    p_val = 2.0 * (1.0 - normal_cdf(abs(z_stat)))

    return {
        "n_a": n_a,
        "x_a": x_a,
        "p_a": p_a,
        "n_b": n_b,
        "x_b": x_b,
        "p_b": p_b,
        "diff": diff,
        "se_unpooled": se_unpooled,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_pool": p_pool,
        "se_pooled": se_pooled,
        "z_stat": z_stat,
        "p_val": p_val,
    }


# ==============================================================================
# IN-APP BROWSER VERIFICATION SUITE (STAGE 1 FIXTURE & EDGE-CASE TESTS)
# ==============================================================================
def run_stage1_verification_suite() -> pd.DataFrame:
    results = []

    # 1. Fixture Replay (2027-01 through 2027-03)
    st_test = create_initial_state()
    fixture_rows = [
        ("2027-01", 40, 30, Decimal("0.00"), 30, Decimal("3600.00"), Decimal("2550.00"), Decimal("1050.00"), Decimal("6950.00"), 70),
        ("2027-02", 44, 30, Decimal("100.00"), 30, Decimal("3600.00"), Decimal("2650.00"), Decimal("950.00"), Decimal("8800.00"), 40),
        ("2027-03", 36, 22, Decimal("0.00"), 22, Decimal("2640.00"), Decimal("2030.00"), Decimal("610.00"), Decimal("10070.00"), 18),
    ]
    for m, req, cap_ov, ad, exp_sold, exp_rev, exp_exp, exp_prof, exp_cash, exp_stock in fixture_rows:
        st_test, s = simulate_rob_period(
            state=st_test,
            period_label=m,
            requested=req,
            price=Decimal("120.00"),
            staff_hours=90,
            hours_per_unit=3,
            restock_units=0,
            defect_rate=0.0,
            ad_cost=ad,
            capacity_override=cap_ov,
            record_type="actual",
            run_id=f"fixture-{m}",
        )
        passed = (
            s["sold"] == exp_sold
            and dec(s["revenue"]) == exp_rev
            and dec(s["total_expense"]) == exp_exp
            and dec(s["operating_profit"]) == exp_prof
            and dec(s["closing_cash"]) == exp_cash
            and s["closing_stock"] == exp_stock
        )
        results.append(
            {
                "Test Case": f"Fixture Replay {m}",
                "Expected": f"Sold {exp_sold}, Rev {fmt_usd(exp_rev)}, Exp {fmt_usd(exp_exp)}, Prof {fmt_usd(exp_prof)}, Cash {fmt_usd(exp_cash)}, Stock {exp_stock}",
                "Actual": f"Sold {s['sold']}, Rev {fmt_usd(s['revenue'])}, Exp {fmt_usd(s['total_expense'])}, Prof {fmt_usd(s['operating_profit'])}, Cash {fmt_usd(s['closing_cash'])}, Stock {s['closing_stock']}",
                "Status": "PASS" if passed else "FAIL",
            }
        )

    # 2. Business-Specific Reset Test (stock=10, defects=0, restock=0, requested=10)
    st_reset = create_initial_state()
    st_reset["balances"]["current_stock_units"] = 10
    st_reset["balances"]["current_inventory_value"] = "300.00"
    st_reset, s_res = simulate_rob_period(
        state=st_reset,
        period_label="2027-01",
        requested=10,
        price=Decimal("120.00"),
        staff_hours=90,
        hours_per_unit=3,
        restock_units=0,
        defect_rate=0.0,
        ad_cost=Decimal("0.00"),
        record_type="actual",
        run_id="reset-stock-10",
    )
    reset_pass = (
        s_res["sold"] == 10
        and dec(s_res["revenue"]) == Decimal("1200.00")
        and dec(s_res["total_expense"]) == Decimal("1250.00")
        and dec(s_res["operating_profit"]) == Decimal("-50.00")
        and s_res["closing_stock"] == 0
        and dec(s_res["closing_cash"]) == Decimal("5250.00")
    )
    results.append(
        {
            "Test Case": "Reset Test (stock=10, req=10)",
            "Expected": "Sold 10, Rev $1,200.00, Exp $1,250.00, Prof -$50.00, Stock 0, Cash $5,250.00",
            "Actual": f"Sold {s_res['sold']}, Rev {fmt_usd(s_res['revenue'])}, Exp {fmt_usd(s_res['total_expense'])}, Prof {fmt_usd(s_res['operating_profit'])}, Stock {s_res['closing_stock']}, Cash {fmt_usd(s_res['closing_cash'])}",
            "Status": "PASS" if reset_pass else "FAIL",
        }
    )

    # 3. Zero Sales Edge Case (Profit -$600)
    st_zero = create_initial_state()
    _, s_zero = simulate_rob_period(
        state=st_zero,
        period_label="2027-01",
        requested=0,
        price=Decimal("120.00"),
        staff_hours=90,
        hours_per_unit=3,
        restock_units=0,
        defect_rate=0.0,
        ad_cost=Decimal("0.00"),
        record_type="projected",
    )
    zero_pass = s_zero["sold"] == 0 and dec(s_zero["operating_profit"]) == Decimal("-600.00")
    results.append(
        {
            "Test Case": "Edge Case: Zero Sales",
            "Expected": "Sold 0, Profit -$600.00",
            "Actual": f"Sold {s_zero['sold']}, Profit {fmt_usd(s_zero['operating_profit'])}",
            "Status": "PASS" if zero_pass else "FAIL",
        }
    )

    # 4. Duplicate run_id Rejection
    dup_rejected = False
    try:
        simulate_rob_period(
            state=st_test,
            period_label="2027-01",
            requested=40,
            price=Decimal("120.00"),
            staff_hours=90,
            hours_per_unit=3,
            restock_units=0,
            defect_rate=0.0,
            ad_cost=Decimal("0.00"),
            record_type="actual",
            run_id="fixture-2027-01",
        )
    except ValueError:
        dup_rejected = True
    results.append(
        {
            "Test Case": "Edge Case: Duplicate run_id",
            "Expected": "Rejected with ValueError",
            "Actual": "Rejected with ValueError" if dup_rejected else "Allowed duplicate",
            "Status": "PASS" if dup_rejected else "FAIL",
        }
    )

    # 5. Wrong team_id Rejection
    bad_team = copy.deepcopy(st_test)
    bad_team["team_id"] = "other_team"
    ok_team, msg_team, _ = validate_snapshot_json(bad_team)
    results.append(
        {
            "Test Case": "Edge Case: Wrong team_id",
            "Expected": "Rejected (False)",
            "Actual": f"Rejected ({ok_team}): {msg_team[:42]}...",
            "Status": "PASS" if not ok_team else "FAIL",
        }
    )

    # 6. Stale state_version Rejection
    bad_ver = copy.deepcopy(st_test)
    bad_ver["state_version"] = "0.9.0"
    ok_ver, msg_ver, _ = validate_snapshot_json(bad_ver)
    results.append(
        {
            "Test Case": "Edge Case: Stale state_version",
            "Expected": "Rejected (False)",
            "Actual": f"Rejected ({ok_ver}): {msg_ver[:42]}...",
            "Status": "PASS" if not ok_ver else "FAIL",
        }
    )

    # 7. JSON Save / Restore Reconciliation
    json_blob = json.dumps(st_test)
    reloaded = json.loads(json_blob)
    ok_json, _, validated_obj = validate_snapshot_json(reloaded)
    recon_pass = (
        ok_json
        and validated_obj is not None
        and dec(validated_obj["balances"]["current_cash"]) == Decimal("10070.00")
        and validated_obj["balances"]["current_stock_units"] == 18
    )
    results.append(
        {
            "Test Case": "JSON Save & Restore Reconciliation",
            "Expected": "Valid JSON, Cash $10,070.00, Stock 18",
            "Actual": f"Valid={ok_json}, Cash {fmt_usd(validated_obj['balances']['current_cash'])}, Stock {validated_obj['balances']['current_stock_units']}",
            "Status": "PASS" if recon_pass else "FAIL",
        }
    )

    return pd.DataFrame(results)


# ==============================================================================
# STREAMLIT UI & NAVIGATION
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title="Team coconut | ROB-4 Robotics Studio (Stage 1)",
        page_icon="🤖",
        layout="wide",
    )

    if "app_state" not in st.session_state:
        st.session_state["app_state"] = create_initial_state()
    if "last_sim_summary" not in st.session_state:
        st.session_state["last_sim_summary"] = None

    state: Dict[str, Any] = st.session_state["app_state"]

    # Sidebar: Team Identity & Durable JSON Save/Load
    with st.sidebar:
        st.title("🤖 Team `coconut`")
        st.caption(f"**Pathway:** `{state['pathway_id']}` (Robotics Kit & Repair Studio)")
        st.caption(f"**Course:** `{state['course']}` | **Level:** `Advanced`")
        st.caption(f"**State Version:** `{state['state_version']}` | **Stage 1**")
        st.divider()

        st.subheader("💾 Durable Save / Restore JSON")
        st.caption("Render disk is ephemeral—export JSON to save your team's state.")
        snapshot_json_str = json.dumps(state, indent=2)
        st.download_button(
            label="⬇️ Export Snapshot JSON",
            data=snapshot_json_str,
            file_name=f"{state['team_id']}_{state['pathway_id']}_{state['simulation_date']}.json",
            mime="application/json",
            use_container_width=True,
        )

        uploaded_json = st.file_uploader("⬆️ Import Snapshot JSON", type=["json"])
        if uploaded_json is not None:
            if st.button("Validate & Restore Snapshot", use_container_width=True):
                try:
                    parsed = json.load(uploaded_json)
                    is_valid, msg, clean_state = validate_snapshot_json(parsed)
                    if is_valid and clean_state is not None:
                        st.session_state["app_state"] = clean_state
                        st.session_state["last_sim_summary"] = None
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
                except Exception as exc:
                    st.error(f"Failed to parse JSON file: {exc}")

        st.divider()
        if st.button("🔄 Reset to Opening Balances", use_container_width=True):
            st.session_state["app_state"] = create_initial_state()
            st.session_state["last_sim_summary"] = None
            st.rerun()

    # Main Header Metrics
    bal = state["balances"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Spendable Cash", fmt_usd(bal["current_cash"]))
    c2.metric("Component Stock", f"{bal['current_stock_units']} kits")
    c3.metric("Inventory Value", fmt_usd(bal["current_inventory_value"]))
    c4.metric("Equipment Assets", fmt_usd(bal["equipment_assets"]))
    c5.metric("Retained Earnings", fmt_usd(bal["retained_earnings"]))

    # Staged Navigation Tabs
    tabs = st.tabs(
        [
            "Overview",
            "Inputs and Funding",
            "Math Skills and Levels",
            "Cross-Course Connections",
            "Customers",
            "Operations",
            "Finance",
            "AI Recommendations",
            "Marketing Studio",
            "Report Center",
            "Assessment",
            "Decisions",
            "Storefront (Optional)",
        ]
    )

    # --------------------------------------------------------------------------
    # TAB 0: OVERVIEW & STAGE 1 RENDER VERIFICATION SUITE
    # --------------------------------------------------------------------------
    with tabs[0]:
        st.header("Overview — Robotics Kit & Repair Studio (`ROB-4`)")
        st.info(
            "**Stage 1 Delivery Scope:** Deterministic ROB-4 accounting & operations engine, dated ledger, "
            "AP Statistics adapter (`Advanced`), manual JSON snapshot save/restore, and fixture verification. "
            "No live paid AI APIs are used."
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Active Stage 1 Modules")
            st.markdown(
                """
                - **Overview:** Opening balance sheet, system status, and browser verification suite.
                - **Inputs and Funding:** Startup financing ($12,000 owner contribution), unit economics ($120 price, $65 variable, $600 fixed).
                - **Math Skills and Levels:** AP Statistics (`Foundation`, `Applied`, `Advanced`) using `sample_data/experiment.csv`.
                - **Operations:** Normal Mode vs. Fixture-Test Mode simulation runner & monthly fixture replay.
                - **Finance:** Dated transaction ledger (actual vs. projected separation) and balance sheet reconciliation.
                """
            )
        with col_b:
            st.subheader("Unimplemented Stage 2–4 Roadmap")
            st.markdown(
                """
                - **Stage 2:** Cross-Course Connections, Customers CRM cohorts, AI Recommendations import parser.
                - **Stage 3:** Marketing Studio campaign builder, Report Center PDF/CSV packs, Decisions log.
                - **Stage 4:** Student Assessment generator & optional simulated Storefront.
                """
            )

        st.divider()
        st.subheader("🧪 Browser-Only Render Verification Suite (Stage 1)")
        st.write(
            "Click below to execute all required Stage 1 fixture replay checks (`2027-01` through `2027-03`), "
            "the `stock=10` reset test, and edge-case validations directly in your browser."
        )
        if st.button("▶️ Run Stage 1 Verification Suite", type="primary"):
            test_df = run_stage1_verification_suite()
            all_passed = (test_df["Status"] == "PASS").all()
            if all_passed:
                st.success("✅ ALL 9 STAGE 1 VERIFICATION CHECKS PASSED!")
            else:
                st.error("❌ One or more Stage 1 checks failed. Review the table below.")
            st.dataframe(test_df, use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 1: INPUTS AND FUNDING
    # --------------------------------------------------------------------------
    with tabs[1]:
        st.header("Inputs and Startup Funding (`ROB-4` Defaults)")
        f1, f2 = st.columns(2)
        with f1:
            st.subheader("Opening Balance Sheet (Pre-Simulation)")
            opening_df = pd.DataFrame(
                [
                    {"Line Item": "Owner Contribution (Equity)", "Amount": fmt_usd(bal["owner_contribution"]), "Accounting Treatment": "Opening Capital"},
                    {"Line Item": "Equipment Assets", "Amount": fmt_usd(bal["equipment_assets"]), "Accounting Treatment": "Capitalized Asset (Not Re-Expensed)"},
                    {"Line Item": "Pre-Opening Expense", "Amount": fmt_usd(bal["pre_opening_expense"]), "Accounting Treatment": "Opening Expense"},
                    {"Line Item": "Opening Inventory (100 sets @ $30)", "Amount": fmt_usd(bal["opening_inventory_value"]), "Accounting Treatment": "Asset; Expensed as Consumed COGS"},
                    {"Line Item": "Post-Startup Spendable Cash", "Amount": fmt_usd(bal["opening_cash"]), "Accounting Treatment": "Opening Cash Balance"},
                    {"Line Item": "Retained Earnings", "Amount": fmt_usd(bal["retained_earnings"]), "Accounting Treatment": "Begins at $0.00"},
                ]
            )
            st.table(opening_df)

        with f2:
            st.subheader("Unit Economics & Cost Structure")
            cost_df = pd.DataFrame(state["cost_lines"])
            cost_df["amount_formatted"] = cost_df["amount"].apply(fmt_usd)
            st.table(cost_df[["id", "category", "name", "amount_formatted"]])
            st.caption(
                "**Cash Timing Rule:** `components_COGS` ($30/unit) is recognized as an expense when a kit is attempted/consumed, "
                "whereas cash leaves the bank only when `restock_units` are purchased. Non-component variable costs ($35/unit) and fixed costs ($600/mo) are paid in cash."
            )

    # --------------------------------------------------------------------------
    # TAB 2: MATH SKILLS AND LEVELS (AP STATISTICS — ADVANCED)
    # --------------------------------------------------------------------------
    with tabs[2]:
        st.header("Math Skills and Levels — AP Statistics (`Advanced`)")
        st.warning(
            "**Synthetic Data Disclosure:** `sample_data/experiment.csv` contains 80 fictional prospects (`P001`..`P080`, `seed=2027`) "
            "generated for statistical practice. It is **not** real market evidence and does **not** automatically change dashboard sales."
        )

        exp_df = load_or_generate_experiment_df()
        stats = compute_two_prop_stats(exp_df)

        selected_skill_level = st.radio(
            "Select AP Statistics Complexity Level:",
            ["Foundation", "Applied", "Advanced"],
            index=2,
            horizontal=True,
        )

        st.subheader("1. Foundation: Sample Displays, Counts & Proportions")
        m1, m2, m3 = st.columns(3)
        m1.metric("Group A (Control) Conversion", f"{stats['p_a']:.1%}", f"{stats['x_a']} / {stats['n_a']} prospects")
        m2.metric("Group B (Treatment) Conversion", f"{stats['p_b']:.1%}", f"{stats['x_b']} / {stats['n_b']} prospects")
        m3.metric("Observed Difference (p̂B − p̂A)", f"{stats['diff']:+.1%}", f"+{stats['x_b'] - stats['x_a']} conversions")

        chart_df = pd.DataFrame(
            {
                "Group": ["Group A (Standard Listing)", "Group B (Repair Bundle Offer)"],
                "Converted": [stats["x_a"], stats["x_b"]],
                "Not Converted": [stats["n_a"] - stats["x_a"], stats["n_b"] - stats["x_b"]],
            }
        ).set_index("Group")
        st.bar_chart(chart_df)

        if selected_skill_level in ["Applied", "Advanced"]:
            st.divider()
            st.subheader("2. Applied: Two-Proportion z-Interval & Pooled z-Test (H₀: pB = pA)")
            a1, a2, a3 = st.columns(3)
            a1.metric("95% Confidence Interval (pB − pA)", f"[{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]")
            a2.metric("Two-Sided Pooled z-Statistic", f"{stats['z_stat']:.3f}")
            a3.metric("Two-Sided p-Value", f"{stats['p_val']:.4f}")
            st.caption(
                f"Conditions check: Random assignment via seed 2027; successes/failures in A ({stats['x_a']}, {stats['n_a']-stats['x_a']}) "
                f"and B ({stats['x_b']}, {stats['n_b']-stats['x_b']}) are all ≥ 10."
            )

        if selected_skill_level == "Advanced":
            st.divider()
            st.subheader("3. Advanced: Power / Sample-Size Sensitivity & Conversion Confidence Scenarios")
            st.info(
                "**Statistical Distinction:** A **confidence interval** (`[ci_low, ci_high]`) estimates the true population difference "
                "in conversion rates ($p_B - p_A$), whereas a **forecast band** predicts future monthly unit sales variability under demand noise."
            )

            adv1, adv2 = st.columns(2)
            with adv1:
                st.markdown("**Power & Sample-Size Sensitivity Simulator (Seed = 2027)**")
                sim_n = st.slider("Prospects per Group (n)", min_value=20, max_value=200, value=40, step=10)
                true_lift = st.slider("Assumed True Lift (pB − pA)", min_value=0.05, max_value=0.35, value=0.20, step=0.05)
                rng_pwr = np.random.default_rng(2027)
                n_sims = 1000
                sim_a = rng_pwr.binomial(sim_n, 0.30, size=n_sims)
                sim_b = rng_pwr.binomial(sim_n, min(0.95, 0.30 + true_lift), size=n_sims)
                p_a_s = sim_a / sim_n
                p_b_s = sim_b / sim_n
                p_pl = (sim_a + sim_b) / (2 * sim_n)
                se_pl = np.sqrt(np.maximum(1e-9, p_pl * (1 - p_pl) * (2 / sim_n)))
                z_s = (p_b_s - p_a_s) / se_pl
                est_power = float(np.mean(np.abs(z_s) >= 1.96))
                st.metric("Estimated Statistical Power (α = 0.05, two-sided)", f"{est_power:.1%}")
                st.caption(
                    f"At n={sim_n}/group and lift={true_lift:.0%}, {est_power:.1%} of 1,000 simulated trials reject H₀: pB = pA."
                )

            with adv2:
                st.markdown("**Confidence-Bound Conversion Economics (100 Monthly Leads)**")
                leads_per_month = st.number_input("Monthly Leads Exposed", min_value=20, max_value=500, value=100, step=10)
                contribution_margin = Decimal("55.00")
                low_lift = max(0.0, stats["ci_low"])
                point_lift = stats["diff"]
                high_lift = stats["ci_high"]

                econ_df = pd.DataFrame(
                    [
                        {
                            "Scenario": "Lower 95% CI Bound",
                            "Incremental Conv. Rate": f"{low_lift:+.1%}",
                            "Extra Kits Demanded": round(leads_per_month * low_lift, 1),
                            "Est. Contribution Impact ($55/kit)": fmt_usd(Decimal(str(leads_per_month * low_lift)) * contribution_margin),
                        },
                        {
                            "Scenario": "Point Estimate (p̂B − p̂A)",
                            "Incremental Conv. Rate": f"{point_lift:+.1%}",
                            "Extra Kits Demanded": round(leads_per_month * point_lift, 1),
                            "Est. Contribution Impact ($55/kit)": fmt_usd(Decimal(str(leads_per_month * point_lift)) * contribution_margin),
                        },
                        {
                            "Scenario": "Upper 95% CI Bound",
                            "Incremental Conv. Rate": f"{high_lift:+.1%}",
                            "Extra Kits Demanded": round(leads_per_month * high_lift, 1),
                            "Est. Contribution Impact ($55/kit)": fmt_usd(Decimal(str(leads_per_month * high_lift)) * contribution_margin),
                        },
                    ]
                )
                st.table(econ_df)

        with st.expander("View Raw `sample_data/experiment.csv` (First 15 Rows)"):
            st.dataframe(exp_df.head(15), use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 5: OPERATIONS (NORMAL MODE & FIXTURE-TEST MODE)
    # --------------------------------------------------------------------------
    with tabs[5]:
        st.header("Operations — Production & Capacity Simulator")
        mode = st.radio(
            "Execution Mode:",
            ["Normal Mode (Derive Capacity from Staff Hours)", "Fixture-Test Mode (Use capacity_override)"],
            horizontal=True,
        )

        if mode.startswith("Fixture-Test"):
            st.warning(
                "⚠️ **FIXTURE-TEST MODE ACTIVE:** `capacity_override` overrides `floor(staff_hours / hours_per_unit)`. "
                "Use this mode only for verifying deterministic test fixtures."
            )
            fixture_df = load_or_default_fixture_df()
            st.dataframe(fixture_df, use_container_width=True, hide_index=True)
            if st.button("Replay All 3 Fixture Months (`2027-01` → `2027-03`) into Ledger", type="primary"):
                try:
                    temp_state = st.session_state["app_state"]
                    last_s = None
                    for _, row in fixture_df.iterrows():
                        temp_state, last_s = simulate_rob_period(
                            state=temp_state,
                            period_label=str(row["month"]),
                            requested=int(row["requested"]),
                            price=Decimal("120.00"),
                            staff_hours=90,
                            hours_per_unit=3,
                            restock_units=0,
                            defect_rate=0.0,
                            ad_cost=dec(row["ad_cost"]),
                            capacity_override=int(row["capacity_override"]),
                            record_type="actual",
                            run_id=f"ui-fixture-{row['month']}",
                        )
                    st.session_state["app_state"] = temp_state
                    st.session_state["last_sim_summary"] = last_s
                    st.success("Fixture replay completed and recorded to the dated ledger!")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
        else:
            with st.form("normal_sim_form"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    period_label = st.text_input("Simulation Month (YYYY-MM)", value="2027-01")
                    requested = st.number_input("Requested Kits (Demand)", min_value=0, max_value=500, value=40, step=1)
                    price_in = st.number_input("Unit Price ($ USD)", min_value=1.0, max_value=1000.0, value=120.0, step=5.0)
                with col2:
                    staff_hours = st.number_input("Productive Staff Hours / Month", min_value=0, max_value=1000, value=90, step=3)
                    hours_per_unit = st.number_input("Hours per Kit", min_value=1, max_value=40, value=3, step=1)
                    defect_rate = st.slider("Build Defect Rate", min_value=0.0, max_value=0.50, value=0.0, step=0.01)
                with col3:
                    restock_units = st.number_input("Restock Component Sets Purchased", min_value=0, max_value=500, value=0, step=5)
                    ad_cost_in = st.number_input("Advertising Expense ($ USD)", min_value=0.0, max_value=10000.0, value=0.0, step=25.0)
                    record_type = st.selectbox("Ledger Mode", ["projected", "actual"])

                run_id_input = st.text_input(
                    "Unique Run ID (Required for 'actual' runs to prevent duplicates)",
                    value=f"run-{period_label}-{uuid.uuid4().hex[:4]}",
                )
                submitted = st.form_submit_button("Run ROB-4 Period Simulation", type="primary")

                if submitted:
                    try:
                        updated_st, summary = simulate_rob_period(
                            state=st.session_state["app_state"],
                            period_label=period_label.strip(),
                            requested=int(requested),
                            price=dec(price_in),
                            staff_hours=int(staff_hours),
                            hours_per_unit=int(hours_per_unit),
                            restock_units=int(restock_units),
                            defect_rate=float(defect_rate),
                            ad_cost=dec(ad_cost_in),
                            capacity_override=None,
                            record_type=record_type,
                            run_id=run_id_input.strip(),
                        )
                        if record_type == "actual":
                            st.session_state["app_state"] = updated_st
                        st.session_state["last_sim_summary"] = summary
                        if record_type == "actual":
                            st.success(f"Actual run `{run_id_input}` committed to ledger and balances!")
                            st.rerun()
                        else:
                            st.info("Projected scenario calculated (opening balances unchanged).")
                    except ValueError as err:
                        st.error(str(err))

        if st.session_state["last_sim_summary"]:
            s = st.session_state["last_sim_summary"]
            st.subheader(f"Latest Run Output ({s['period']} — {s['record_type'].upper()})")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Capacity / Attempted / Sold", f"{s['capacity']} / {s['attempted']} / {s['sold']}")
            r2.metric("Revenue", fmt_usd(s["revenue"]))
            r3.metric("Total Expense", fmt_usd(s["total_expense"]))
            r4.metric("Operating Profit", fmt_usd(s["operating_profit"]))

            r5, r6, r7, r8 = st.columns(4)
            r5.metric("Restock Cash Outflow", fmt_usd(s["restock_cash_outflow"]))
            r6.metric("Closing Cash", fmt_usd(s["closing_cash"]))
            r7.metric("Closing Stock", f"{s['closing_stock']} sets")
            r8.metric("Closing Inventory Value", fmt_usd(s["closing_inventory_value"]))

    # --------------------------------------------------------------------------
    # TAB 6: FINANCE (DATED LEDGER & AGGREGATION)
    # --------------------------------------------------------------------------
    with tabs[6]:
        st.header("Finance — Dated Ledger & Period Aggregation")
        ledger_entries = state["ledger"]
        if not ledger_entries:
            st.info("No actual transactions recorded yet. Run an 'actual' month in Operations or run the Fixture Replay.")
        else:
            led_df = pd.DataFrame(ledger_entries)
            agg_view = st.selectbox("Aggregation Granularity", ["Transaction Level", "Monthly Summary", "Yearly Summary"])

            if agg_view == "Transaction Level":
                st.dataframe(led_df, use_container_width=True, hide_index=True)
            elif agg_view == "Monthly Summary":
                led_df["amount_num"] = led_df["amount"].apply(lambda x: float(dec(x)))
                led_df["cash_num"] = led_df["cash_impact"].apply(lambda x: float(dec(x)))
                m_grp = led_df.groupby(["period", "record_type"], as_index=False)[["amount_num", "cash_num"]].sum()
                m_grp.rename(columns={"amount_num": "Net Income Impact ($)", "cash_num": "Net Cash Impact ($)"}, inplace=True)
                st.dataframe(m_grp, use_container_width=True, hide_index=True)
            else:
                led_df["year"] = led_df["date"].str.slice(0, 4)
                led_df["amount_num"] = led_df["amount"].apply(lambda x: float(dec(x)))
                led_df["cash_num"] = led_df["cash_impact"].apply(lambda x: float(dec(x)))
                y_grp = led_df.groupby(["year", "record_type"], as_index=False)[["amount_num", "cash_num"]].sum()
                y_grp.rename(columns={"amount_num": "Net Income Impact ($)", "cash_num": "Net Cash Impact ($)"}, inplace=True)
                st.dataframe(y_grp, use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # STAGE 2-4 PLACEHOLDER TABS (HONESTLY MARKED)
    # --------------------------------------------------------------------------
    stage_placeholders = {
        3: ("Cross-Course Connections", "Stage 2"),
        4: ("Customers", "Stage 2"),
        7: ("AI Recommendations", "Stage 2"),
        8: ("Marketing Studio", "Stage 3"),
        9: ("Report Center", "Stage 3"),
        10: ("Assessment", "Stage 4"),
        11: ("Decisions", "Stage 3"),
        12: ("Storefront (Optional)", "Stage 4"),
    }
    for tab_idx, (tab_title, target_stage) in stage_placeholders.items():
        with tabs[tab_idx]:
            st.header(tab_title)
            st.warning(f"🚧 **Not Yet Implemented ({target_stage})** — Scheduled after Stage 1 fixture verification is approved.")


if __name__ == "__main__":
    main()
