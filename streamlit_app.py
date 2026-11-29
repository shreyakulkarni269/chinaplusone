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
GDELT_SNAPSHOT = ROOT / "gdelt_country_snapshot.json"
IMPORTERS = {"IND": "India", "USA": "United States"}
VIEWS = ("Market overview", "Portfolio", "Compare", "Scenario lab", "Model evidence")
VIEW_HELP = {
    "Market overview": "See where this market relies on China and which suppliers clear the sourcing forecast cutoff.",
    "Portfolio": "Find products with the most dollars exposed to China across the selected importing market.",
    "Compare": "Compare observed supplier shares, recent movement and forecasts for the countries you select.",
    "Scenario lab": "Test a hypothetical sourcing shift while holding total imports constant.",
    "Model evidence": "See how often flagged suppliers gained share and how many actual gains the model found.",
}
CHART_OPTIONS = {"displayModeBar": False, "responsive": True}


@st.cache_data(show_spinner=False)
def load_artifacts(predictions_modified, evaluation_modified):
    predictions = pd.read_parquet(ARTIFACTS / "predictions.parquet")
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text(encoding="utf-8"))
    return predictions, evaluation


@st.cache_data(ttl=60, show_spinner=False)
def load_published_release(dsn):
    return load_release(dsn)


@st.cache_data(show_spinner=False)
def load_gdelt_snapshot(modified):
    return json.loads(GDELT_SNAPSHOT.read_text(encoding="utf-8"))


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


def section(title, description, tip):
    st.html(f'<div class="section-label"><h3>{escape(title)}</h3>'
            f'<span class="explain-tip" tabindex="0" aria-label="{escape(tip)}">?'
            f'<span role="tooltip">{escape(tip)}</span></span></div>'
            f'<p class="section-explanation">{escape(description)}</p>')


def metric_card(column, label, value, description, tip):
    with column.container(border=True):
        st.metric(label, value, help=tip)
        st.caption(description)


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
        st.html('<div class="brand"><span>+</span><div><strong>China+1</strong><small>Sourcing intelligence</small></div></div>')
        section("Market filters", "These choices update the dashboard and chat.",
                "Select a forecast edition, importing country, and six-digit product before comparing suppliers.")
        year, cutoff = st.selectbox("Forecast edition", editions, format_func=edition_name,
                                    help="The month is the trade-data cutoff. The model predicts the change through December of that year.")
        edition = rows.loc[rows["target_year"].eq(year) & rows["cutoff_month"].eq(cutoff)]
        names = sorted(edition["importer_iso3"].unique(), key=IMPORTERS.get)
        importer = st.selectbox("Importing market", names, index=names.index("USA") if "USA" in names else 0,
                                format_func=IMPORTERS.get, help="The destination country whose imports and suppliers you want to analyze.")
        frame = edition.loc[edition["importer_iso3"].eq(importer)]
        products = (frame.sort_values(["recommended", "world_usd", "hs6"], ascending=[False, False, True])
                    .drop_duplicates("hs6").set_index("hs6")["product"])
        options = products.index.tolist()
        product_key = f"product-{year}-{cutoff}-{importer}"
        hs6 = st.selectbox("Product", options, index=options.index("640391") if "640391" in options else 0,
                           format_func=lambda code: f"{code} · {shorten(str(products[code]), width=64, placeholder='…')}"
                           if pd.notna(products[code]) else code, key=product_key,
                           help="An HS6 code identifies a product category in international trade records.")
        st.divider()
        st.caption(source)
        st.caption(f"UN Comtrade · {len(options)} products in this market")
    market = frame.loc[frame["hs6"].eq(hs6)].sort_values(["probability", "country"], ascending=[False, True])
    product = str(products[hs6]) if pd.notna(products[hs6]) else hs6
    history = market_history(rows, importer, hs6).loc[lambda data: data["observation_year"].lt(year)]
    gdelt = load_gdelt_snapshot(GDELT_SNAPSHOT.stat().st_mtime_ns) if GDELT_SNAPSHOT.is_file() else {}
    context = MarketContext(market, history, IMPORTERS[importer], product,
                            year, cutoff, evidence["target_gain_pp"], evidence["editions"][str(cutoff)], gdelt)
    return context, frame, hs6, product_key


def hero(context, hs6):
    label = shorten(context.product.split(":", 1)[0], width=65, placeholder="…")
    month = calendar.month_name[context.cutoff]
    st.html(f'<section class="market-hero"><div class="hero-kicker">{escape(context.importer)} <span>·</span> HS6 {escape(hs6)}</div>'
            f'<h1>{escape(label)}</h1><p>See where this market depends on China and which suppliers could gain share.</p>'
            f'<div class="hero-meta"><span>Trade data through <b>{month} {context.year}</b></span>'
            f'<span>Forecast target <b>+{context.target_gain:g} pp by December {context.year}</b></span></div></section>')
    baseline = context.market.iloc[0]
    market, china, shortlist, coverage = st.columns(4)
    metric_card(market, f"{context.year - 1} imports", dollars(baseline["world_usd"]), "Size of the product market.",
                f"Total reported imports in {context.year - 1}, across all origin countries, in US dollars.")
    metric_card(china, f"{context.year - 1} China share", safe_percent(baseline["china_share"]), "Baseline dependency on China.",
                f"China’s imports divided by the market’s total reported imports in {context.year - 1}.")
    metric_card(shortlist, "Qualified alternatives", int(context.market["recommended"].sum()), "Suppliers that clear the cutoff.",
                f"Candidates above the {context.report['threshold']:.1%} recommendation cutoff in a validated forecast edition.")
    metric_card(coverage, "Candidates scored", f"{context.market['probability'].count()} / {len(context.market)}",
                "Coverage of the forecast.", "The numerator counts suppliers with enough monthly trade data to score.")


def candidate_table(frame):
    display = frame.assign(probability=frame["probability"] * 100, annual_share=frame["annual_share"] * 100,
                           ytd_share=frame["ytd_share"] * 100)
    st.dataframe(display[["country", "probability", "annual_share", "ytd_share", "ytd_share_change_pp", "recommended"]],
                 hide_index=True, width="stretch",
                 column_config={"country": st.column_config.TextColumn("Country", help="Reported origin of these imports."),
                                "recommended": st.column_config.CheckboxColumn("Qualified", help="The supplier passed the forecast cutoff."),
                                "probability": st.column_config.ProgressColumn("Forecast probability", min_value=0,
                                                                                max_value=100, format="%.1f%%",
                                                                                help="Estimated chance of meeting the year-end share-gain target."),
                                "annual_share": st.column_config.NumberColumn("Prior share", format="%.1f%%",
                                                                             help="Share of total imports in the prior full year."),
                                "ytd_share": st.column_config.NumberColumn("YTD share", format="%.1f%%",
                                                                          help="Observed import share through the selected cutoff month."),
                                "ytd_share_change_pp": st.column_config.NumberColumn("YTD change (pp)", format="%+.1f",
                                                                                    help="Change in share versus the same months one year earlier.")})


def show_overview(context, hs6):
    market = context.market
    left, right = st.columns([1.65, 1], gap="medium")
    with left.container(border=True):
        section("Supplier opportunity", "Compare a supplier’s established market share with its chance of gaining share this year.",
                "Each dot is a supplier. Its horizontal position is prior-year share, its height is forecast probability, and the dotted line is the recommendation cutoff.")
        if market["probability"].notna().any():
            st.plotly_chart(charts.opportunity(market, context.report["threshold"]), config=CHART_OPTIONS)
        else:
            st.info("Monthly trade coverage is insufficient to score this market.")
    with right.container(border=True):
        section("Supplier shortlist", "Start with the countries that cleared the selected edition’s cutoff.",
                "Forecast is an estimate of year-end share gain. YTD change is reported trade movement, in percentage points.")
        qualified = market.loc[market["recommended"]]
        if qualified.empty:
            st.info("No candidate clears the recommendation cutoff in this market.")
        else:
            summary = qualified.assign(probability=qualified["probability"] * 100)
            st.dataframe(summary[["country", "probability", "ytd_share_change_pp"]], hide_index=True, width="stretch",
                         column_config={"country": st.column_config.TextColumn("Country", help="Qualified supplier country."),
                                        "probability": st.column_config.NumberColumn("Forecast", format="%.1f%%",
                                                                                      help="Model-derived chance of meeting the year-end target."),
                                        "ytd_share_change_pp": st.column_config.NumberColumn("YTD (pp)", format="%+.1f",
                                                                                            help="Observed change over the same months one year earlier.")})
    with right.container(border=True):
        section("China dependency", "Track how much of the market China supplied in each reported year.",
                "Each point uses a full year of reported imports. Hover over a point for its exact share.")
        if context.history["china_share"].notna().any():
            st.plotly_chart(charts.dependency(context.history), config=CHART_OPTIONS)
        else:
            st.info("Annual China share is unavailable for this product.")
    with st.expander("Candidate data and export"):
        st.caption("The full candidate list includes suppliers that fell below the cutoff or lack enough data to score.")
        candidate_table(market)
        st.download_button("Export candidate CSV", market.to_csv(index=False), f"china-plus-one-{hs6}-{context.year}.csv",
                           "text/csv", icon=":material/download:", help="Download the published candidates for this market and forecast edition.")


def show_portfolio(frame, product_key):
    markets = portfolio_markets(frame)
    totals, coverage, opportunities = st.columns(3)
    metric_card(totals, "Products covered", len(markets), "Scope of this release.",
                "Distinct HS6 products for this importing market and forecast edition.")
    metric_card(coverage, "Products with alternatives", int(markets["recommended"].gt(0).sum()), "Markets where the model recommends a supplier.",
                "A product counts once when at least one candidate clears the recommendation cutoff.")
    metric_card(opportunities, "Estimated China imports", dollars(markets["china_imports"].sum(min_count=1)), "Dollar exposure across covered products.",
                "Sum of prior-year market imports multiplied by China’s share for products with both figures available.")
    with st.container(border=True):
        section("Concentration by product", "Find the ten products with the most import dollars exposed to China.",
                "Bar lengths estimate imports from China. Color shows the number of qualified alternatives. Hover for each product’s total imports and dependency.")
        if markets["china_imports"].notna().any():
            st.plotly_chart(charts.exposure(markets), config=CHART_OPTIONS)
        display = markets.assign(china_share=markets["china_share"] * 100)
        st.dataframe(display.drop(columns=["scored", "candidates"]), hide_index=True, height=315,
                     column_config={"hs6": st.column_config.TextColumn("HS6", help="Six-digit international product code."),
                                    "product": st.column_config.TextColumn("Product", help="UN Comtrade category description."),
                                    "imports": st.column_config.NumberColumn("Imports (USD)", format="dollar", help="Prior-year imports from all origins."),
                                    "china_imports": st.column_config.NumberColumn("Est. China imports", format="dollar", help="Total imports times China’s share."),
                                    "china_share": st.column_config.NumberColumn("China share", format="%.1f%%", help="Prior-year portion supplied by China."),
                                    "recommended": st.column_config.NumberColumn("Qualified suppliers", help="Suppliers above the forecast cutoff.")})
        labels = markets.set_index("hs6")["product"]
        destination = st.selectbox("Explore a product", list(labels.index),
                                   format_func=lambda key: f"{key} · {shorten(str(labels[key]), 75, placeholder='…')}",
                                   help="Choose the product to open in Market overview.")

        def open_market():
            st.session_state[product_key] = destination
            st.session_state["dashboard_view"] = VIEWS[0]

        st.button("Open market", on_click=open_market, icon=":material/arrow_forward:",
                  help="Switch to the selected product and retain the importing country and forecast edition.")


def show_comparison(context, market_key):
    market = context.market
    with st.container(border=True):
        section("Compare candidate countries", "Put forecasts and observed trade trends side by side for the suppliers you’re considering.",
                "Forecast probability and observed share change answer different questions. The bar chart uses observed movement only.")
        defaults = context.shortlist["country"].head(2).tolist() or market["country"].head(2).tolist()
        selected = st.multiselect("Countries to compare", market["country"].unique().tolist(), default=defaults,
                                  max_selections=5, key=f"compare-{market_key}",
                                  help="Choose up to five reported supplier countries for the comparison table and chart.")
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
        section("Reallocate China share", "Choose how much share to move and who would receive it.",
                "The available shift is capped at China’s observed baseline share.")
        selected = st.multiselect("Receiving countries", options.index.unique().tolist(),
                                  default=context.shortlist["country"].head(2).tolist(), key=f"scenario-country-{market_key}",
                                  help="Each chosen country receives part of the share removed from China.")
        maximum = float(china_share * 100)
        shift = st.number_input("Share shifted (pp)", min_value=0.0, max_value=maximum, value=min(5.0, maximum),
                                step=0.5, format="%.2f", key=f"shift-{market_key}",
                                help="Five percentage points would move a 20% share to 15%.")
        split = st.radio("Allocation", ["Equal", "Custom weights"], horizontal=True, key=f"split-{market_key}",
                         help="Equal divides the shift evenly. Custom weights assign each country a relative portion.")
        weights = [st.number_input(f"{name} weight", min_value=0.0, value=1.0, step=1.0,
                                   key=f"weight-{market_key}-{name}", help="For example, weights of 2 and 1 split the shift two-thirds and one-third.")
                   for name in selected] if split == "Custom weights" else [1] * len(selected)
    with analysis.container(border=True):
        section("Scenario impact", "Compare recorded and hypothetical shares, then check the change in supplier concentration.",
                "The bars show each selected country’s share before and after the shift. Total import volume and all other shares are fixed.")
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
        left.metric("Scenario China share", f"{revised_china:.1%}", delta=f"{-shift:.1f} pp", delta_color="off",
                    help="China’s recorded share minus the selected shift.")
        right.metric("Change in HHI", f"{delta:+.4f}", help="Change in concentration on a 0–1 scale. A negative change means imports become more dispersed.")
        comparison = pd.DataFrame({"Country": ["China", *selected], "Recorded share": [china_share, *prior],
                                   "Scenario share": [revised_china, *revised]})
        st.plotly_chart(charts.scenario(comparison), config=CHART_OPTIONS)
        st.caption(f"Hypothetical reallocation at {context.year - 1} import volumes with other supplier shares held constant.")


def show_evidence(context):
    report = context.report
    holdout = report["holdout"]
    precision, recall, coverage = st.columns(3)
    metric_card(precision, "2025 holdout precision", safe_percent(holdout["precision"]), "Accuracy of the flags.",
                "Correct recommendations divided by all recommendations issued in the holdout set.")
    metric_card(recall, "2025 holdout recall", safe_percent(holdout["recall"]), "Share of actual gains identified.",
                "Correct recommendations divided by all candidates that actually gained sufficient share.")
    metric_card(coverage, "New markets tested", holdout["markets"], "Breadth of the holdout test.",
                "Number of importing-country and product markets held out from the forecast’s prior training data.")
    with st.container(border=True):
        section("Outcomes behind the scores", "Read the counts behind precision and recall to understand both kinds of error.",
                "A false alarm is a flag that did not become a gain. A missed gain reached the target but was not flagged.")
        outcomes = model_outcomes(holdout)
        descriptions = {"Correct flags": "Flagged and reached the share-gain target.", "False alarms": "Flagged but fell short of the target.",
                        "Missed gains": "Reached the target without a flag.", "Correct exclusions": "Fell short of the target and was not flagged."}
        columns = st.columns(len(outcomes))
        for column, (label, value) in zip(columns, outcomes.items(), strict=True):
            column.metric(label, value, help=descriptions[label])
        table = pd.DataFrame([{"Evaluation": label, "Candidates": values["rows"], "Actual gains": values["positive"],
                              "Flags": values["flags"], "Precision": safe_percent(values["precision"]),
                              "Recall": safe_percent(values["recall"])} for label, values in
                             (("2024 validation", report["validation"]), ("2025 new-market holdout", holdout))])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Evaluation": st.column_config.TextColumn(help="Validation calibrates the cutoff. Holdout tests it on new markets."),
                                    "Candidates": st.column_config.NumberColumn(help="Suppliers included in the evaluation."),
                                    "Actual gains": st.column_config.NumberColumn(help="Suppliers that met the observed gain target."),
                                    "Flags": st.column_config.NumberColumn(help="Suppliers that cleared the recommendation cutoff."),
                                    "Precision": st.column_config.TextColumn(help="Correct flags divided by all flags."),
                                    "Recall": st.column_config.TextColumn(help="Correct flags divided by all actual gains.")})
        st.caption(f"Recommendation cutoff {report['threshold']:.1%}, set on the 2024 validation data. "
                   f"The forecast target is an annual share gain of at least {context.target_gain:g} percentage points.")


def show_chat(context, market_key):
    chats = st.session_state.setdefault("sourcing_chats", {})
    history = chats.setdefault(market_key, [])
    key = secret("GEMINI_API_KEY")
    if not key:
        st.info("Set GEMINI_API_KEY in Streamlit secrets to enable the reasoning chat.")
        return
    st.caption(f"{context.importer} · HS6 {context.market.iloc[0]['hs6']} · {edition_name((context.year, context.cutoff))}")
    if history and st.button("Clear chat", icon=":material/delete_outline:", type="tertiary",
                             help="Clear the conversation for this market. The dashboard filters stay selected."):
        history.clear()
        st.rerun()
    prompts = {"Compare suppliers": "Which of the two recommended suppliers should we assess first and why? Compare their observed trade and historical GDELT evidence.",
               "Test a shift": "What if we move 5 percentage points from China to the top two recommended suppliers?",
               "Check model accuracy": "How reliable was this forecast on the 2025 holdout?"}
    selected = None
    if not history:
        with st.container(horizontal=True, gap="small"):
            for label, question in prompts.items():
                if st.button(label, help=question):
                    selected = question

    def show_messages(messages):
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    st.caption("Evidence · " + " · ".join(message["sources"]))

    with st.container(height=320, border=True, key=f"chat_transcript_{len(history)}"):
        if not history:
            with st.chat_message("assistant"):
                st.write("Ask which supplier to assess first, how historical GDELT reports differ, or what happens if you move share away from China.")
        if len(history) > 2:
            with st.expander("Earlier in this conversation"):
                show_messages(history[:-2])
        show_messages(history[-2:])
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


def show_chat_dock(context, market_key):
    def toggle_chat():
        st.session_state["reasoning_chat_open"] = not st.session_state.get("reasoning_chat_open", False)

    opened = st.session_state.get("reasoning_chat_open", False)
    with st.container(key="chat_launcher"):
        st.button("Hide reasoning chat" if opened else "Open reasoning chat", key="toggle_reasoning_chat",
                  help="Close the panel" if opened else "Open a conversation about the selected product market.",
                  icon=":material/close:" if opened else ":material/chat_bubble:", type="primary", on_click=toggle_chat)
    if opened:
        with st.container(key="chat_panel", border=True):
            title, close = st.columns([5, 1], vertical_alignment="center")
            with title:
                section("Sourcing reasoning chat", "Ask a follow-up without losing your market context.",
                        "The chat uses trade and forecast data for the selected market and the dated GDELT snapshot for historical country context.")
            close.button("Close chat", key="close_reasoning_chat", icon=":material/close:", type="tertiary",
                         help="Hide the panel and keep your conversation.", on_click=toggle_chat)
            show_chat(context, market_key)


def main():
    st.set_page_config(page_title="China+1 | Sourcing intelligence", page_icon="↗", layout="wide")
    st.markdown(f"<style>{(ROOT / 'dashboard.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    rows, evidence, source = load_data()
    context, frame, hs6, product_key = filters(rows, evidence, source)
    market_key = f"{context.year}-{context.cutoff}-{context.importer}-{hs6}"
    hero(context, hs6)
    view = st.radio("Dashboard view", VIEWS, horizontal=True, key="dashboard_view", label_visibility="collapsed",
                    help="Switch analysis views without changing the selected market or forecast edition.")
    st.html(f'<p class="view-explanation">{escape(VIEW_HELP[view or VIEWS[0]])}</p>')
    if view == "Portfolio":
        show_portfolio(frame, product_key)
    elif view == "Compare":
        show_comparison(context, market_key)
    elif view == "Scenario lab":
        show_scenario(context, market_key)
    elif view == "Model evidence":
        show_evidence(context)
    else:
        show_overview(context, hs6)
    show_chat_dock(context, market_key)


if __name__ == "__main__":
    main()
