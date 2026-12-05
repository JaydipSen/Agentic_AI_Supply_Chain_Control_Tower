# Agentic AI Supply Chain Control Tower

A Streamlit multi-agent supply-chain decision-support prototype. It combines specialist agents, deterministic inventory simulation and supplier allocation, disruption scenarios, optional OpenAI-assisted reasoning, and a human approval workflow.

## Features
- Demand Intelligence Agent: demand growth, variability and peak-period analysis.
- Inventory Management Agent: projected shortage and service-level monitoring.
- Supplier Risk Agent: relative risk scoring using reliability, lead time and capacity.
- Procurement Agent: capacity-constrained supplier allocation recommendations.
- Resilience Agent: disruption scenario assessment.
- Executive synthesis of agent findings.
- Optional OpenAI-powered natural-language interpretation and Q&A.
- Human approval/rejection records for proposed actions.
- Baseline-versus-disruption comparison and CSV exports.

## Prototype boundaries
This is a decision-support simulation, not a production autonomous procurement platform. It does not connect to ERP/WMS/TMS, supplier portals or carriers, and it does not issue purchase orders or execute external transactions. Numerical outputs are calculated by Python; the optional LLM provides explanatory text. Approval records are stored only in the active Streamlit session.

## Files
- `app.py` — Streamlit application
- `requirements.txt` — pinned dependencies
- `README.md` — setup and operating notes
- `Agentic_AI_Supply_Chain_Control_Tower_Guide.docx` — comprehensive user guide (included in the package ZIP)

## Run locally
Use **Python 3.11**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt` and `README.md` to GitHub.
2. Create a new app in Streamlit Community Cloud and select `app.py`.
3. Select Python 3.11 in app settings where available.
4. Deploy and inspect logs if installation fails.

NumPy 1.26.4 is pinned for compatibility with the tested dependency set. Newer Python runtimes may not have a compatible wheel for this NumPy release and may attempt a source build.

## Optional OpenAI feature
The app works without an API key. To enable LLM interpretation, enter an OpenAI API key in the sidebar at runtime and use a model available to your account (default: `gpt-4o-mini`). Never commit credentials to GitHub. For production, use Streamlit secrets or a managed secret store.

## How to use
1. Edit supplier and demand inputs in **Data & assumptions**.
2. Set inventory, safety stock and cost assumptions in the sidebar.
3. Choose a disruption type, severity and affected supplier/region.
4. Select **Run agent team**.
5. Review the executive overview and specialist findings.
6. Compare baseline and disruption outcomes in **Scenario lab**.
7. Approve or reject proposals in **Human approvals**.
8. Export simulation and decision-history CSV files as needed.

## Model assumptions
- Demand is monthly and user supplied.
- Supplier reliability is treated as an expected fulfillment proportion.
- Replenishment target = period demand + safety-stock target.
- Order quantity = max(0, replenishment target − opening inventory).
- Allocation ranks suppliers using cost (45%), lead time (20%) and reliability (35%), then respects capacity.
- Expected receipts = allocated units × effective supplier reliability.
- Receipts are treated as available in the same planning period; detailed time-phased lead-time pipeline is not modelled.
- Disruption scenarios reduce effective capacity and reliability.

These simplifications are for demonstration. Validate assumptions and calculations before business use.

## Future production enhancements
Add authenticated enterprise data integrations, lead-time pipeline modelling, probabilistic forecasting, Monte Carlo scenarios, constrained optimization, persistent audit storage, role-based access, agent evaluation and carefully permissioned action tools with human approval.

## License
Add a license file appropriate to your intended use before publishing.
