# Nathaniel-Anabwani
Project
# Career Venture Lab — Team `coconut` (`ROB-4` | AP Statistics — Advanced)

## Stage 1: Robotics Kit & Repair Studio Simulation

This Streamlit application implements **Stage 1** of the Career Venture Lab business simulation for **Team `coconut`** (`pathway_id: ROB-4`, `course: AP Statistics`, `level: Advanced`).

### Included in Stage 1
- **Deterministic Business & Accounting Engine:** Uses exact `Decimal` currency math, separates consumed component COGS from cash restock outflows, and tracks startup balances without double-counting startup inventory or equipment.
- **Dated Ledger & Scenario Separation:** Records actual simulated runs separately from projected scenarios and enforces duplicate `run_id` protection.
- **AP Statistics Adapter (Foundation, Applied, Advanced):** Analyzes `sample_data/experiment.csv` (80 synthetic prospects, `seed=2027`) with sample displays, two-proportion $z$-intervals and $z$-tests, and Advanced power/sample-size sensitivity simulations + conversion confidence-bound scenarios.
- **Durable Save/Restore JSON:** Full schema validation (`team_id="coconut"`, `state_version="1.0.0"`, non-negative checks, unique IDs) designed for stateless hosting on Render.
- **Browser-Only Render Verification Suite:** Built-in test runner on the Overview tab verifying the `2027-01` through `2027-03` fixture replay, the `stock=10` reset test, and edge-case rejections.

### Render Deployment Settings
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`
