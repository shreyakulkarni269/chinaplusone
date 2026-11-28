"""China+1 sourcing dashboard and reasoning chat."""

import calendar
from html import escape
import json
import os
from pathlib import Path
from textwrap import shorten

import pandas as pd
import streamlit as st

import dashboard_charts as charts
from market_analytics import dollars, market_history, model_outcomes, portfolio_markets
from serving_store import load_release
from sourcing_agent import MarketContext, build_workflow, gemini_planner
from sourcing_scenarios import reallocate


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "models" / "supplier-recommendations"
IMPORTERS = {"IND": "India", "USA": "United States"}
VIEWS = ("Market overview", "Portfolio", "Compare", "Scenario lab", "Model evidence", "Reasoning chat")
CHART_OPTIONS = {"displayModeBar": False, "responsive": True}


@st.cache_data(show_spinner=False)
def load_artifacts(predictions_modified, evaluation_modified):
    predictions = pd.read_parquet(ARTIFACTS / "predictions.parquet")
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text(encoding="utf-8"))
    return predictions, evaluation


@st.cache_data(ttl=60, show_spinner=False)
def load_published_release(dsn):
    return load_release(dsn)


def secret(name):
    if value := os.getenv(name):
        return value
    try:
        return st.secrets.get(name)
    except st.errors.StreamlitSecretNotFoundError:
        return None


def safe_percent(value):
    return f"{value:.1%}" if pd.notna(value) else "Unavailable"


def edition_name(edition):
    year, month = edition
    return f"{calendar.month_name[month]} {year} forecast"


def load_data():
    if dsn := secret("DATABASE_URL"):
        try:
            rows, evidence = load_published_release(dsn)
        except Exception:
            st.error("The published release is unavailable. Check the PostgreSQL connection and publication status.")
            st.stop()
        return rows, evidence, "Neon · published release"
    files = [ARTIFACTS / name for name in ("predictions.parquet", "evaluation.json")]
    if not all(path.is_file() for path in files):
        st.info("Set DATABASE_URL in Streamlit secrets to open the published sourcing release.")
        st.stop()
    return *load_artifacts(*(path.stat().st_mtime_ns for path in files)), "Local snapshot"


def filters(rows, evidence, source):
    editions = list(rows[["target_year", "cutoff_month"]].drop_duplicates().itertuples(index=False, name=None))
    editions.sort(key=lambda edition: (evidence["editions"][str(edition[1])]["passes_local_pilot_gate"], *edition), reverse=True)
    with st.sidebar:
        st.title("China+1")
        st.caption("Strategic sourcing intelligence")
        year, cutoff = st.selectbox("Forecast edition", editions, format_func=edition_name)
        edition = rows.loc[rows["target_year"].eq(year) & rows["cutoff_month"].eq(cutoff)]
        names = sorted(edition["importer_iso3"].unique(), key=IMPORTERS.get)
        importer = st.selectbox("Importing market", names, index=names.index("USA") if "USA" in names else 0,
                                format_func=IMPORTERS.get)
        frame = edition.loc[edition["importer_iso3"].eq(importer)]
        products = (frame.sort_values(["recommended", "world_usd", "hs6"], ascending=[False, False, True])
                    .drop_duplicates("hs6").set_index("hs6")["product"])
        options = products.index.tolist()
        product_key = f"product-{year}-{cutoff}-{importer}"
        hs6 = st.selectbox("Product", options, index=options.index("640391") if "640391" in options else 0,
                           format_func=lambda code: f"{code} · {shorten(str(products[code]), width=64, placeholder='…')}"
                           if pd.notna(products[code]) else code, key=product_key)
        st.divider()
        st.caption(source)
        st.caption(f"UN Comtrade · {len(options)} products in this market")
    market = frame.loc[frame["hs6"].eq(hs6)].sort_values(["probability", "country"], ascending=[False, True])
    product = str(products[hs6]) if pd.notna(products[hs6]) else hs6
    history = market_history(rows, importer, hs6).loc[lambda data: data["observation_year"].lt(year)]
    context = MarketContext(market, history, IMPORTERS[importer], product,
                            year, cutoff, evidence["target_gain_pp"], evidence["editions"][str(cutoff)])
    return context, frame, hs6, product_key


def hero(context, hs6):
    label = shorten(context.product.split(":", 1)[0], width=65, placeholder="…")
    month = calendar.month_name[context.cutoff]
    st.html(f'<section class="market-hero"><header>{escape(context.importer)} · HS6 {escape(hs6)}</header>'
            f'<h1>{escape(label)}</h1><p>Forecast through {month} {context.year} · Target {context.target_gain:g} pp '
            f'supplier share gain by December {context.year}</p></section>')
    baseline = context.market.iloc[0]
    market, china, shortlist, coverage = st.columns(4)
    market.metric(f"{context.year - 1} imports", dollars(baseline["world_usd"]), border=True)
    china.metric(f"{context.year - 1} China share", safe_percent(baseline["china_share"]), border=True)
    shortlist.metric("Qualified alternatives", int(context.market["recommended"].sum()), border=True)
    coverage.metric("Candidates scored", f"{context.market['probability'].count()} / {len(context.market)}", border=True)


def candidate_table(frame):
    display = frame.assign(probability=frame["probability"] * 100, annual_share=frame["annual_share"] * 100,
                           ytd_share=frame["ytd_share"] * 100)
    st.dataframe(display[["country", "probability", "annual_share", "ytd_share", "ytd_share_change_pp", "recommended"]],
                 hide_index=True, width="stretch",
                 column_config={"country": "Country", "recommended": "Qualified",
                                "probability": st.column_config.ProgressColumn("Forecast probability", min_value=0,
                                                                                max_value=100, format="%.1f%%"),
                                "annual_share": st.column_config.NumberColumn("Prior share", format="%.1f%%"),
                                "ytd_share": st.column_config.NumberColumn("YTD share", format="%.1f%%"),
                                "ytd_share_change_pp": st.column_config.NumberColumn("YTD change (pp)", format="%+.1f")})


def show_overview(context, hs6):
    market = context.market
    left, right = st.columns([1.65, 1], gap="medium")
    with left.container(border=True):
        st.subheader("Supplier opportunity")
        st.caption("Prior market share versus the probability of meeting the year-end growth target.")
        if market["probability"].notna().any():
            st.plotly_chart(charts.opportunity(market, context.report["threshold"]), config=CHART_OPTIONS)
        else:
            st.info("Monthly trade coverage is insufficient to score this market.")
    with right.container(border=True):
        st.subheader("Supplier shortlist")
        qualified = market.loc[market["recommended"]]
        if qualified.empty:
            st.info("No candidate clears the recommendation cutoff in this market.")
        else:
            summary = qualified.assign(probability=qualified["probability"] * 100)
            st.dataframe(summary[["country", "probability", "ytd_share_change_pp"]], hide_index=True, width="stretch",
                         column_config={"country": "Country", "probability": st.column_config.NumberColumn("Forecast", format="%.1f%%"),
                                        "ytd_share_change_pp": st.column_config.NumberColumn("YTD (pp)", format="%+.1f")})
        st.caption("Forecast probabilities estimate year-end share gains. Year-to-date movement is observed.")
    with right.container(border=True):
        st.subheader("China dependency")
        if context.history["china_share"].notna().any():
            st.plotly_chart(charts.dependency(context.history), config=CHART_OPTIONS)
        else:
            st.info("Annual China share is unavailable for this product.")
    with st.expander("Candidate data and export"):
        candidate_table(market)
        st.download_button("Export candidate CSV", market.to_csv(index=False), f"china-plus-one-{hs6}-{context.year}.csv",
                           "text/csv", icon=":material/download:")


def show_portfolio(frame, product_key):
    markets = portfolio_markets(frame)
    totals, coverage, opportunities = st.columns(3)
    totals.metric("Products in release", len(markets), border=True)
    coverage.metric("Products with a qualified supplier", int(markets["recommended"].gt(0).sum()), border=True)
    opportunities.metric("Estimated China imports in covered products", dollars(markets["china_imports"].sum(min_count=1)), border=True)
    with st.container(border=True):
        st.subheader("Concentration by product")
        st.caption("The ten largest exposures by prior-year imports from China. Hover for total imports and dependency.")
        if markets["china_imports"].notna().any():
            st.plotly_chart(charts.exposure(markets), config=CHART_OPTIONS)
        display = markets.assign(china_share=markets["china_share"] * 100)
        st.dataframe(display.drop(columns=["scored", "candidates"]), hide_index=True, height=315,
                     column_config={"hs6": "HS6", "product": "Product", "imports": st.column_config.NumberColumn("Imports (USD)", format="dollar"),
                                    "china_imports": st.column_config.NumberColumn("Est. China imports (USD)", format="dollar"),
                                    "china_share": st.column_config.NumberColumn("China share", format="%.1f%%"),
                                    "recommended": "Qualified suppliers"})
        labels = markets.set_index("hs6")["product"]
        destination = st.selectbox("Explore a product", list(labels.index),
                                   format_func=lambda key: f"{key} · {shorten(str(labels[key]), 75, placeholder='…')}")

        def open_market():
            st.session_state[product_key] = destination
            st.session_state["dashboard_view"] = VIEWS[0]

        st.button("Open market", on_click=open_market, icon=":material/arrow_forward:")


def show_comparison(context, market_key):
    market = context.market
    with st.container(border=True):
        st.subheader("Compare candidate countries")
        defaults = context.shortlist["country"].head(2).tolist() or market["country"].head(2).tolist()
        selected = st.multiselect("Countries to compare", market["country"].unique().tolist(), default=defaults,
                                  max_selections=5, key=f"compare-{market_key}")
        if not selected:
            st.info("Select at least one country to see its published metrics.")
            return
        rows = market.set_index("country", drop=False).loc[selected].reset_index(drop=True)
        candidate_table(rows)
        if rows["ytd_share_change_pp"].notna().any():
            st.plotly_chart(charts.compare(rows), config=CHART_OPTIONS)
            st.caption("Year-to-date movement compares each supplier’s share over the same months in consecutive years.")


def show_scenario(context, market_key):
    market = context.market
    china_share = market.iloc[0]["china_share"]
    if pd.isna(china_share) or china_share <= 0:
        st.info("A published China share above zero is needed to run this scenario.")
        return
    controls, analysis = st.columns([1, 1.8], gap="medium")
    options = market.set_index("country")["annual_share"]
    with controls.container(border=True):
        st.subheader("Reallocate China share")
        selected = st.multiselect("Receiving countries", options.index.unique().tolist(),
                                  default=context.shortlist["country"].head(2).tolist(), key=f"scenario-country-{market_key}")
        maximum = float(china_share * 100)
        shift = st.number_input("Share shifted (pp)", min_value=0.0, max_value=maximum, value=min(5.0, maximum),
                                step=0.5, format="%.2f", key=f"shift-{market_key}")
        split = st.radio("Allocation", ["Equal", "Custom weights"], horizontal=True, key=f"split-{market_key}")
        weights = [st.number_input(f"{name} weight", min_value=0.0, value=1.0, step=1.0,
                                   key=f"weight-{market_key}-{name}") for name in selected] if split == "Custom weights" else [1] * len(selected)
    with analysis.container(border=True):
        st.subheader("Scenario impact")
        if not selected:
            st.info("Select the countries that would receive the shifted share.")
            return
        prior = options.loc[selected].tolist()
        try:
            revised_china, revised, delta = reallocate(china_share, prior, shift / 100, weights)
        except ValueError as error:
            st.info(str(error))
            return
        left, right = st.columns(2)
        left.metric("Scenario China share", f"{revised_china:.1%}", delta=f"{-shift:.1f} pp", delta_color="off")
        right.metric("Change in HHI", f"{delta:+.4f}", help="Concentration change on a 0–1 scale.")
        comparison = pd.DataFrame({"Country": ["China", *selected], "Recorded share": [china_share, *prior],
                                   "Scenario share": [revised_china, *revised]})
        st.plotly_chart(charts.scenario(comparison), config=CHART_OPTIONS)
        st.caption(f"Hypothetical reallocation at {context.year - 1} import volumes with other supplier shares held constant.")


def show_evidence(context):
    report = context.report
    holdout = report["holdout"]
    precision, recall, coverage = st.columns(3)
    precision.metric("2025 holdout precision", safe_percent(holdout["precision"]), border=True)
    recall.metric("2025 holdout recall", safe_percent(holdout["recall"]), border=True)
    coverage.metric("New markets tested", holdout["markets"], border=True)
    with st.container(border=True):
        st.subheader("Outcomes behind the scores")
        outcomes = model_outcomes(holdout)
        columns = st.columns(len(outcomes))
        for column, (label, value) in zip(columns, outcomes.items(), strict=True):
            column.metric(label, value)
        table = pd.DataFrame([{"Evaluation": label, "Candidates": values["rows"], "Actual gains": values["positive"],
                              "Flags": values["flags"], "Precision": safe_percent(values["precision"]),
                              "Recall": safe_percent(values["recall"])} for label, values in
                             (("2024 validation", report["validation"]), ("2025 new-market holdout", holdout))])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"Recommendation cutoff {report['threshold']:.1%}, set on the 2024 validation data. "
                   f"The forecast target is an annual share gain of at least {context.target_gain:g} percentage points.")


def show_chat(context, market_key):
    title, action = st.columns([4, 1])
    title.subheader("Sourcing reasoning chat")
    chats = st.session_state.setdefault("sourcing_chats", {})
    history = chats.setdefault(market_key, [])
    if action.button("Clear chat", icon=":material/delete_outline:", disabled=not history):
        history.clear()
        st.rerun()
    key = secret("GEMINI_API_KEY")
    if not key:
        st.info("Set GEMINI_API_KEY in Streamlit secrets to enable the reasoning chat.")
        return
    st.caption("Compare suppliers, test a share shift, or ask how the model performed. The chat uses the selected market and remembers recent turns.")
    prompts = {"Compare top suppliers": "Compare the top two recommended suppliers.",
               "Test a five-point shift": "What if we move 5 percentage points from China to the top two recommended suppliers?",
               "Review model performance": "How reliable was this forecast on the 2025 holdout?"}
    selected = None
    for column, (label, question) in zip(st.columns(3), prompts.items(), strict=True):
        if column.button(label, width="stretch"):
            selected = question
    with st.container(height=355, border=True):
        if not history:
            st.caption(f"Conversation scope · {context.importer} · {context.product}")
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    st.caption("Evidence · " + " · ".join(message["sources"]))
    typed = st.chat_input("Ask a sourcing question or follow up", key=f"chat-{market_key}", max_chars=400)
    pending = typed or selected
    if not pending:
        return
    uses = st.session_state.get("market_assistant_requests", 0)
    if uses >= 10:
        st.info("This session has reached its ten-question limit.")
        return
    st.session_state["market_assistant_requests"] = uses + 1
    try:
        with st.spinner("Checking the selected market…"):
            graph = build_workflow(lambda: context, gemini_planner(key))
            result = graph.invoke({"question": pending, "history": history}, config={"recursion_limit": 4})
    except Exception:
        st.error("The reasoning chat could not reach Gemini. Check the key and model quota, then try again.")
        return
    history.extend([{"role": "user", "content": pending},
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}])
    st.rerun()


def main():
    st.set_page_config(page_title="China+1 | Sourcing intelligence", page_icon="↗", layout="wide")
    st.markdown(f"<style>{(ROOT / 'dashboard.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    rows, evidence, source = load_data()
    context, frame, hs6, product_key = filters(rows, evidence, source)
    market_key = f"{context.year}-{context.cutoff}-{context.importer}-{hs6}"
    hero(context, hs6)
    view = st.radio("Dashboard view", VIEWS, horizontal=True, key="dashboard_view", label_visibility="collapsed")
    if view == "Portfolio":
        show_portfolio(frame, product_key)
    elif view == "Compare":
        show_comparison(context, market_key)
    elif view == "Scenario lab":
        show_scenario(context, market_key)
    elif view == "Model evidence":
        show_evidence(context)
    elif view == "Reasoning chat":
        show_chat(context, market_key)
    else:
        show_overview(context, hs6)


if __name__ == "__main__":
    main()
