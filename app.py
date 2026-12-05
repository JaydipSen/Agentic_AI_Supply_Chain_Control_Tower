import json
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

st.set_page_config(page_title="Agentic AI Supply Chain Control Tower", page_icon="🤖", layout="wide")
st.title("🤖 Agentic AI Supply Chain Control Tower")
st.caption("Multi-agent decision support for demand, inventory, supplier risk, procurement and resilience.")

SUPPLIERS = pd.DataFrame([
    {"Supplier":"Northstar Components","Region":"North","Unit Cost":18.5,"Lead Time (days)":8,"Reliability":0.96,"Capacity (units/month)":650},
    {"Supplier":"Apex Industrial","Region":"West","Unit Cost":17.8,"Lead Time (days)":12,"Reliability":0.91,"Capacity (units/month)":550},
    {"Supplier":"Meridian Global","Region":"East","Unit Cost":16.9,"Lead Time (days)":18,"Reliability":0.84,"Capacity (units/month)":700},
    {"Supplier":"Vertex Supply","Region":"South","Unit Cost":19.2,"Lead Time (days)":6,"Reliability":0.98,"Capacity (units/month)":400},
])
DEMAND = pd.DataFrame({"Month":["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
                       "Demand":[780,820,850,890,940,980,1020,990,960,1040,1120,1210]})
for key, value in {"suppliers":SUPPLIERS.copy(),"demand":DEMAND.copy(),"result":None,"decisions":[]}.items():
    if key not in st.session_state: st.session_state[key]=value

def disruption_adjust(df, scenario, severity, anchor):
    x=df.copy()
    x["Effective Capacity"]=x["Capacity (units/month)"].astype(float)
    x["Effective Reliability"]=x["Reliability"].astype(float)
    if scenario=="Supplier outage":
        mask=x.Supplier==anchor
    elif scenario=="Regional disruption":
        region=x.loc[x.Supplier==anchor,"Region"].iloc[0]
        mask=x.Region==region
    elif scenario=="Industry-wide disruption":
        mask=pd.Series(True,index=x.index)
    else:
        mask=pd.Series(False,index=x.index)
    x.loc[mask,"Effective Capacity"]*=1-severity/100
    x.loc[mask,"Effective Reliability"]*=1-severity/125
    return x

def allocate(suppliers, required):
    x=suppliers.copy()
    x["Score"]=(x["Unit Cost"]/x["Unit Cost"].min())*.45+(x["Lead Time (days)"]/x["Lead Time (days)"].max())*.20+(1-x["Effective Reliability"])*5*.35
    x=x.sort_values("Score")
    remaining=float(max(required,0)); qty=[]
    for _,r in x.iterrows():
        q=min(remaining,float(r["Effective Capacity"])); qty.append(q); remaining-=q
    x["Recommended Order (units)"]=qty
    x["Expected Receipts"]=x["Recommended Order (units)"]*x["Effective Reliability"]
    x["Procurement Cost"]=x["Recommended Order (units)"]*x["Unit Cost"]
    x["Unfilled Need"]=0.0
    if remaining>0: x.loc[x.index[0],"Unfilled Need"]=remaining
    return x

def simulate(demand, suppliers, opening, safety, scenario, severity, anchor, hold, penalty, order_cost):
    effective=disruption_adjust(suppliers,scenario,severity,anchor)
    inventory=float(opening); rows=[]; orders=[]
    for _,r in demand.iterrows():
        need=max(0,float(r.Demand)+safety-inventory)
        alloc=allocate(effective,need)
        receipts=alloc["Expected Receipts"].sum()
        available=inventory+receipts
        served=min(available,float(r.Demand))
        shortage=max(0,float(r.Demand)-served)
        ending=max(0,available-served)
        procurement=alloc["Procurement Cost"].sum()
        fixed=order_cost if need>0 else 0
        rows.append({"Month":r.Month,"Demand":r.Demand,"Opening Inventory":inventory,"Order Quantity":need,
                     "Expected Receipts":receipts,"Units Served":served,"Shortage":shortage,"Ending Inventory":ending,
                     "Service Level (%)":served/r.Demand*100 if r.Demand else 100,
                     "Procurement Cost":procurement,"Holding Cost":ending*hold,"Shortage Cost":shortage*penalty,
                     "Ordering Cost":fixed,"Total Cost":procurement+ending*hold+shortage*penalty+fixed})
        if need>0:
            part=alloc[alloc["Recommended Order (units)"]>0].copy()
            if not part.empty:
                part.insert(0,"Month",r.Month); orders.append(part)
        inventory=ending
    return pd.DataFrame(rows), pd.concat(orders,ignore_index=True) if orders else pd.DataFrame(), effective

def run_agents(suppliers,demand,opening,safety,scenario,severity,anchor,hold,penalty,order_cost):
    sim,orders,effective=simulate(demand,suppliers,opening,safety,scenario,severity,anchor,hold,penalty,order_cost)
    vals=demand.Demand.astype(float)
    growth=(vals.iloc[-1]/vals.iloc[0]-1)*100 if vals.iloc[0] else 0
    cv=vals.std()/vals.mean()*100 if vals.mean() else 0
    risk=effective.copy()
    risk["Risk Score"]=(1-risk.Reliability)*50+(risk["Lead Time (days)"]/risk["Lead Time (days)"].max())*25+(1-risk["Capacity (units/month)"]/risk["Capacity (units/month)"].max())*25
    top=risk.sort_values("Risk Score",ascending=False).iloc[0]
    findings=[
      ("Demand Intelligence Agent",f"Demand growth across the horizon is {growth:.1f}%; coefficient of variation is {cv:.1f}%. Peak month: {demand.loc[vals.idxmax(),'Month']}.","Review demand trends and test safety-stock sensitivity.","High" if cv>=20 else "Medium"),
      ("Inventory Management Agent",f"Projected shortage is {sim.Shortage.sum():,.0f} units; minimum monthly service is {sim['Service Level (%)'].min():.1f}%.","Prioritize replenishment ahead of low-coverage periods.","Critical" if sim.Shortage.sum()>0 else "Medium"),
      ("Supplier Risk Agent",f"{top.Supplier} has the highest relative supplier risk score ({top['Risk Score']:.1f}/100).","Validate backup capacity and avoid excessive supplier dependence.","High"),
      ("Procurement Agent",f"Recommended allocation is {orders['Recommended Order (units)'].sum() if not orders.empty else 0:,.0f} units; uncovered capacity need is {orders['Unfilled Need'].sum() if not orders.empty else 0:,.0f}.","Review proposed quantities, supplier capacities and costs before issuing orders.","Critical" if not orders.empty and orders["Unfilled Need"].sum()>0 else "Medium"),
      ("Resilience Agent",f"Scenario '{scenario}' produces average service of {sim['Service Level (%)'].mean():.1f}% and shortage of {sim.Shortage.sum():,.0f} units.","Compare with baseline; consider dual sourcing and capacity buffers.","Critical" if sim.Shortage.sum()>0 else "Medium"),
    ]
    summary=f"Average service level: {sim['Service Level (%)'].mean():.1f}%. Total simulated cost: ${sim['Total Cost'].sum():,.0f}. Cumulative shortage: {sim.Shortage.sum():,.0f} units."
    return {"simulation":sim,"orders":orders,"effective":effective,"findings":findings,"summary":summary}

with st.sidebar:
    st.header("Planning controls")
    opening=st.number_input("Opening inventory (units)",0,100000,1250,50)
    safety=st.number_input("Safety stock (units)",0,100000,350,25)
    hold=st.number_input("Holding cost ($/unit/period)",0.0,1000.0,1.25,.25)
    penalty=st.number_input("Shortage penalty ($/unit)",0.0,10000.0,12.0,1.0)
    order_cost=st.number_input("Fixed ordering cost ($/order)",0.0,100000.0,180.0,10.0)
    scenario=st.selectbox("Disruption scenario",["None","Supplier outage","Regional disruption","Industry-wide disruption"])
    supplier_names=st.session_state.suppliers.Supplier.tolist()
    anchor=st.selectbox("Affected supplier / region anchor",supplier_names)
    severity=st.slider("Disruption severity (%)",0,90,35,5)
    st.divider()
    st.subheader("Optional LLM reasoning")
    api_key=st.text_input("OpenAI API key",type="password",help="Optional; built-in agents work without it.")
    model=st.text_input("OpenAI model", "gpt-4o-mini")
    run=st.button("▶ Run agent team",type="primary",use_container_width=True)

tabs=st.tabs(["Executive overview","Agent workspace","Data & assumptions","Scenario lab","Human approvals","Ask the control tower","About"])
with tabs[2]:
    st.subheader("Edit planning data")
    a,b=st.columns(2)
    with a:
        st.markdown("**Supplier master**")
        s_edit=st.data_editor(st.session_state.suppliers,num_rows="dynamic",use_container_width=True,key="s_edit",
            column_config={"Reliability":st.column_config.NumberColumn(min_value=0,max_value=1,step=.01),
                           "Unit Cost":st.column_config.NumberColumn(min_value=.01),
                           "Lead Time (days)":st.column_config.NumberColumn(min_value=1),
                           "Capacity (units/month)":st.column_config.NumberColumn(min_value=0)})
        if st.button("Save supplier data"): st.session_state.suppliers=s_edit.copy(); st.success("Supplier data saved.")
    with b:
        st.markdown("**Monthly demand**")
        d_edit=st.data_editor(st.session_state.demand,num_rows="dynamic",use_container_width=True,key="d_edit")
        if st.button("Save demand data"): st.session_state.demand=d_edit.copy(); st.success("Demand data saved.")
    st.info("Starter values are illustrative. Reliability is treated as expected fulfillment, not a shipment-level probability simulation.")

if run:
    try:
        s=st.session_state.suppliers.copy(); d=st.session_state.demand.copy()
        for c in ["Unit Cost","Lead Time (days)","Reliability","Capacity (units/month)"]: s[c]=pd.to_numeric(s[c],errors="raise")
        d["Demand"]=pd.to_numeric(d["Demand"],errors="raise")
        if s.empty or d.empty or (s[["Unit Cost","Lead Time (days)"]]<=0).any().any() or ((s.Reliability<0)|(s.Reliability>1)).any() or (d.Demand<0).any() or (s["Capacity (units/month)"]<0).any():
            raise ValueError("Check that supplier costs/lead times are positive, reliability is 0–1, and demand/capacity are non-negative.")
        result=run_agents(s,d,opening,safety,scenario,severity,anchor,hold,penalty,order_cost)
        result["llm"]=""
        if api_key and OpenAI:
            client=OpenAI(api_key=api_key)
            payload={"findings":result["findings"],"summary":result["summary"],"monthly_results":result["simulation"][["Month","Demand","Ending Inventory","Shortage","Service Level (%)"]].to_dict("records")}
            response=client.chat.completions.create(model=model,temperature=.2,messages=[
                {"role":"system","content":"You are a cautious supply-chain decision-support analyst. Use only supplied data. Distinguish facts from recommendations. Do not claim to execute external actions."},
                {"role":"user","content":json.dumps(payload,default=str)+"\nInterpret this run and give prioritized management actions."}])
            result["llm"]=response.choices[0].message.content or ""
        st.session_state.result=result
        st.success("Agent team completed. Recommendations are ready for human review.")
    except Exception as e: st.error(f"Could not run agents: {e}")

result=st.session_state.result
with tabs[0]:
    if result is None:
        st.info("Edit inputs if required, then select Run agent team in the sidebar.")
        st.plotly_chart(px.line(st.session_state.demand,x="Month",y="Demand",markers=True,title="Illustrative demand profile"),use_container_width=True)
    else:
        sim=result["simulation"]
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Average service",f"{sim['Service Level (%)'].mean():.1f}%")
        c2.metric("Total cost",f"${sim['Total Cost'].sum():,.0f}")
        c3.metric("Shortage",f"{sim.Shortage.sum():,.0f} units")
        c4.metric("Ending inventory",f"{sim.iloc[-1]['Ending Inventory']:,.0f} units")
        st.subheader("Executive assessment"); st.write(result["summary"])
        if result["llm"]: st.subheader("LLM-assisted interpretation"); st.write(result["llm"])
        x,y=st.columns(2)
        with x: st.plotly_chart(px.line(sim,x="Month",y=["Demand","Units Served"],markers=True,title="Demand versus units served"),use_container_width=True)
        with y: st.plotly_chart(px.bar(sim,x="Month",y=["Opening Inventory","Ending Inventory"],barmode="group",title="Inventory by period"),use_container_width=True)
        st.dataframe(sim,use_container_width=True,hide_index=True)
        st.download_button("Download simulation CSV",sim.to_csv(index=False).encode(), "supply_chain_simulation.csv","text/csv")
with tabs[1]:
    if result is None: st.info("Run the agent team to see findings.")
    else:
        for name,finding,recommendation,priority in result["findings"]:
            with st.container(border=True):
                left,right=st.columns([4,1])
                left.markdown(f"**{name}**"); left.write(finding); left.caption("Recommendation: "+recommendation)
                right.metric("Priority",priority)
        st.subheader("Procurement allocation")
        if result["orders"].empty: st.info("No orders were generated.")
        else: st.dataframe(result["orders"],use_container_width=True,hide_index=True)
        st.subheader("Effective supplier position"); st.dataframe(result["effective"],use_container_width=True,hide_index=True)
with tabs[3]:
    st.subheader("Baseline versus disruption")
    try:
        base,_,_=simulate(st.session_state.demand,st.session_state.suppliers,opening,safety,"None",0,anchor,hold,penalty,order_cost)
        stress,_,_=simulate(st.session_state.demand,st.session_state.suppliers,opening,safety,scenario,severity,anchor,hold,penalty,order_cost)
        comp=pd.DataFrame([
            {"Scenario":"Baseline","Average service (%)":base["Service Level (%)"].mean(),"Total cost ($)":base["Total Cost"].sum(),"Shortage (units)":base.Shortage.sum()},
            {"Scenario":scenario,"Average service (%)":stress["Service Level (%)"].mean(),"Total cost ($)":stress["Total Cost"].sum(),"Shortage (units)":stress.Shortage.sum()}])
        st.dataframe(comp,use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(comp,x="Scenario",y="Average service (%)",text_auto=".1f"),use_container_width=True)
    except Exception as e: st.warning(f"Scenario comparison unavailable: {e}")
with tabs[4]:
    st.subheader("Human-in-the-loop action centre")
    st.write("Recommendations are proposals only. No purchase orders or external actions are executed.")
    if result is None: st.info("Run the agent team first.")
    else:
        proposals=[("Review procurement allocation",f"Review {result['orders']['Recommended Order (units)'].sum() if not result['orders'].empty else 0:,.0f} recommended units.","Medium"),
                   ("Review supplier risk","Validate backup capacity and supplier reliability assumptions.","Medium")]
        if result["simulation"].Shortage.sum()>0: proposals.insert(0,("Escalate shortage risk",f"Investigate {result['simulation'].Shortage.sum():,.0f} projected shortage units.","High"))
        for i,(name,detail,risk) in enumerate(proposals):
            with st.container(border=True):
                st.markdown(f"**{name}**"); st.write(detail); st.caption("Risk: "+risk)
                l,r=st.columns(2)
                if l.button("Approve",key=f"ap{i}",type="primary"): st.session_state.decisions.append({"Action":name,"Decision":"Approved","Details":detail}); st.success("Approval recorded for this session.")
                if r.button("Reject",key=f"re{i}"): st.session_state.decisions.append({"Action":name,"Decision":"Rejected","Details":detail}); st.warning("Rejection recorded for this session.")
        if st.session_state.decisions:
            st.dataframe(pd.DataFrame(st.session_state.decisions),use_container_width=True,hide_index=True)
            st.download_button("Download decision history",pd.DataFrame(st.session_state.decisions).to_csv(index=False).encode(),"decision_history.csv","text/csv")
with tabs[5]:
    st.subheader("Ask the control tower")
    question=st.text_area("Your supply-chain question",placeholder="What should management prioritize if the East supplier is disrupted?")
    if st.button("Analyze question"):
        if not question.strip(): st.warning("Enter a question.")
        elif result is None: st.warning("Run the agent team first.")
        elif not api_key or not OpenAI:
            st.info("No LLM key supplied. Rule-based agent recommendations:")
            for name,_,rec,_ in result["findings"]: st.markdown(f"**{name}:** {rec}")
        else:
            try:
                client=OpenAI(api_key=api_key)
                context={"question":question,"findings":result["findings"],"summary":result["summary"]}
                ans=client.chat.completions.create(model=model,temperature=.2,messages=[
                    {"role":"system","content":"Answer as a cautious supply-chain analyst using only the supplied context. Do not claim to execute actions."},
                    {"role":"user","content":json.dumps(context,default=str)}])
                st.write(ans.choices[0].message.content)
            except Exception as e: st.error(f"LLM request failed: {e}")
with tabs[6]:
    st.subheader("Scope, assumptions and safeguards")
    st.markdown("""
    **Agentic capabilities:** specialist agents analyze demand, inventory, supplier risk, procurement and resilience; an executive agent synthesizes their findings. Optional OpenAI reasoning provides natural-language interpretation.

    **Deterministic core:** numerical simulation and supplier allocation are performed by Python, not delegated to an LLM. Allocation uses a weighted score for cost (45%), lead time (20%) and reliability (35%), subject to supplier capacity.

    **Important simplifications:** monthly demand is user supplied; reliability is an expected fulfillment proportion; receipts are assumed available in the same planning period; lead time influences ranking but is not modelled as a time-phased pipeline; the allocation heuristic is not guaranteed globally optimal.

    **Not connected to live systems:** no ERP, WMS, TMS, supplier or carrier integration; no purchase order, payment or shipment execution. Approval records are session-level only.

    **Security:** do not commit API keys to GitHub. For production use, configure Streamlit secrets, authentication, role-based access, persistent audit storage, explicit tool permissions and approval gates.
    """)
st.divider()
st.caption("Agentic AI Supply Chain Control Tower | Decision-support prototype | Human approval required")
