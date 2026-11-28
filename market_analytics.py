"""Read-only analytics shared by the dashboard and sourcing chat."""

import pandas as pd


def market_history(rows, importer, hs6):
    return (rows.loc[rows["importer_iso3"].eq(importer) & rows["hs6"].eq(hs6),
                     ["observation_year", "china_share", "world_usd"]]
            .drop_duplicates("observation_year").sort_values("observation_year"))


def portfolio_markets(rows):
    markets = (rows.groupby(["hs6", "product"], dropna=False, as_index=False)
               .agg(imports=("world_usd", "first"), china_share=("china_share", "first"),
                    recommended=("recommended", "sum"), scored=("probability", "count"),
                    candidates=("country", "size")))
    markets["china_imports"] = markets["imports"] * markets["china_share"]
    return markets.sort_values("china_imports", ascending=False)


def model_outcomes(metrics):
    return {"Correct flags": metrics["hits"], "False alarms": metrics["flags"] - metrics["hits"],
            "Missed gains": metrics["positive"] - metrics["hits"],
            "Correct exclusions": metrics["rows"] - metrics["positive"] - metrics["flags"] + metrics["hits"]}


def dollars(value):
    if pd.isna(value):
        return "Unavailable"
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    return f"${value / 1_000_000:,.1f}M"
