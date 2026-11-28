"""Charts for the sourcing dashboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


INK = "#241929"
TEAL = "#276A53"
BLUE = "#793CA0"
SLATE = "#AD9BAC"
AMBER = "#AD5436"
GRID = "#EDE0EB"


def style(figure, height=320):
    figure.update_layout(height=height, margin=dict(l=12, r=18, t=25, b=15), paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, family="sans-serif", size=12),
                         legend=dict(orientation="h", y=1.08, x=0, title=None), separators=".,")
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return figure


def opportunity(market, threshold):
    frame = market.dropna(subset=["probability", "annual_share"]).copy()
    frame["classification"] = frame["recommended"].map({True: "Recommended", False: "Other scored suppliers"})
    figure = px.scatter(frame, x="annual_share", y="probability", color="classification", hover_name="country",
                        color_discrete_map={"Recommended": BLUE, "Other scored suppliers": SLATE},
                        labels={"annual_share": "Prior-year market share", "probability": "Forecast probability"},
                        hover_data={"annual_share": ":.1%", "probability": ":.1%", "ytd_share_change_pp": ":+.1f"})
    figure.update_traces(marker=dict(size=9, opacity=0.90, line=dict(width=1, color="white")))
    figure.add_hline(y=threshold, line_color=AMBER, line_dash="dot", annotation_text="Recommendation cutoff",
                     annotation_position="bottom right", annotation_font_color=AMBER)
    figure.update_yaxes(range=[0, 1.065], tickformat=".0%")
    figure.update_xaxes(tickformat=".0%", rangemode="tozero")
    return style(figure, 320)


def dependency(history):
    points = history.dropna(subset=["china_share"]).copy()
    points["Year"] = points["observation_year"].astype(str)
    figure = px.line(points, x="Year", y="china_share", markers=True, text="china_share",
                     labels={"china_share": "Share supplied by China"}, color_discrete_sequence=[BLUE])
    figure.update_traces(line_width=3, marker_size=9, texttemplate="%{text:.1%}", textposition="top center",
                         hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    figure.update_xaxes(type="category", showgrid=False)
    figure.update_yaxes(tickformat=".0%", range=[0, min(1.12, max(0.30, float(points["china_share"].max()) * 1.23))])
    return style(figure, 210)


def exposure(markets):
    ranked = markets.dropna(subset=["china_imports"]).head(10).iloc[::-1]
    figure = px.bar(ranked, x="china_imports", y="hs6", orientation="h", color="recommended",
                    color_continuous_scale=["#E3CEE8", BLUE], hover_name="product",
                    labels={"china_imports": "Estimated imports from China (USD)", "hs6": "Product code",
                            "recommended": "Qualified suppliers"},
                    hover_data={"china_share": ":.1%", "china_imports": ":$,.0f", "imports": ":$,.0f"})
    figure.update_yaxes(type="category", showgrid=False)
    return style(figure, 390)


def compare(rows):
    frame = rows.loc[rows["ytd_share_change_pp"].notna()].copy()
    frame["movement"] = frame["ytd_share_change_pp"].ge(0).map({True: "Gained share", False: "Lost share"})
    figure = px.bar(frame, x="ytd_share_change_pp", y="country", color="movement", orientation="h",
                    color_discrete_map={"Gained share": TEAL, "Lost share": AMBER},
                    labels={"ytd_share_change_pp": "Year-to-date share change (percentage points)", "country": "Country"})
    figure.add_vline(x=0, line_color=SLATE)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return style(figure, 250)


def scenario(comparison):
    figure = go.Figure()
    for label, key, color in (("Recorded", "Recorded share", "#AC98B7"), ("Scenario", "Scenario share", BLUE)):
        figure.add_bar(x=comparison["Country"], y=comparison[key], name=label, marker_color=color,
                       hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    figure.update_layout(barmode="group")
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(tickformat=".0%", title="Share of market imports")
    return style(figure, 310)
