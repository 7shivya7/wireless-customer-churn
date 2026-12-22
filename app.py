"""Retention planner: change the offer and see who is worth contacting."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn import campaign, pipeline
from churn.charts import CORAL, INK, SAND, SOFT, TEAL

st.set_page_config(page_title="Retention planner", page_icon="📱", layout="wide")


@st.cache_data(show_spinner="Training the model, about a minute the first time")
def load() -> tuple[pd.DataFrame, dict]:
    if not pipeline.SCORES.exists():
        pipeline.run()
    return pd.read_csv(pipeline.SCORES), json.loads(pipeline.METRICS.read_text())


def dollars(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


def profile(everyone: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """How the customers on the list differ from the typical customer."""
    columns = {
        "revenue": "Monthly bill, $",
        "eqpdays": "Phone age, days",
        "months": "Months with us",
    }
    return pd.DataFrame(
        {"On the list": chosen[[*columns]].median(), "Everyone": everyone[[*columns]].median()}
    ).rename(columns)


def profit_chart(result: campaign.Plan) -> go.Figure:
    # Stop drawing once losses outgrow the best profit, so the peak stays readable.
    curve = result.profit_curve.iloc[::25]
    curve = curve[curve["profit"] > -1.5 * max(result.expected_profit, 1000)]
    fig = go.Figure()
    fig.add_scatter(
        x=curve["contacts"], y=curve["profit"], mode="lines", line={"color": TEAL, "width": 3},
        hovertemplate="%{x:,} contacts<br>$%{y:,.0f}<extra></extra>",
    )  # fmt: skip
    fig.add_hline(y=0, line={"color": SAND, "width": 1})
    if result.contacts:
        peak = {"x": result.contacts, "y": result.expected_profit}
        fig.add_scatter(
            x=[peak["x"]], y=[peak["y"]], mode="markers", hoverinfo="skip",
            marker={"size": 15, "color": CORAL},
        )  # fmt: skip
        fig.add_annotation(
            **peak, text=f"<b>Stop at {result.contacts:,}</b>", showarrow=False,
            yshift=26, font={"size": 15, "color": INK},
        )  # fmt: skip
    fig.update_layout(
        height=360, margin={"l": 0, "r": 20, "t": 44, "b": 0}, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": SOFT},
        xaxis={"title": "Customers contacted, best first", "showgrid": False, "tickformat": ","},
        yaxis={"title": None, "gridcolor": SAND, "tickformat": "$,"},
    )  # fmt: skip
    return fig


scores, metrics = load()

with st.sidebar:
    st.header("The offer")
    cost = st.slider("Cost per customer contacted", 0.5, 15.0, 3.0, 0.5, format="$%.2f")
    save_rate = st.slider("Would-be leavers it keeps", 5, 50, 20, 5, format="%d%%") / 100
    st.header("The business")
    margin = st.slider("Profit share of the bill", 10, 100, 40, 5, format="%d%%") / 100
    months = st.slider("Months a saved customer stays", 3, 24, 12)
    st.caption("These four are assumptions. The data has no past offers to learn them from.")

offer = campaign.Offer(cost=cost, save_rate=save_rate, margin=margin, months_kept=months)
result = campaign.plan(scores, offer)

everyone = campaign.outcome(campaign.with_bill(scores), offer).sum()
ranking = campaign.compare_rankings(scores, offer, rounds=200)

st.title(f"Call {result.contacts:,} customers, not all {len(scores):,}")
st.write(
    "Customers are ranked by churn risk and monthly bill together. "
    "The list stops where a call stops paying for itself."
)

tiles = st.columns(3)
tiles[0].metric("This list earns", dollars(ranking.by_value), border=True)
tiles[1].metric("Same calls, by risk alone", dollars(ranking.by_risk), border=True)
tiles[2].metric("Calling everyone", dollars(everyone), border=True)
st.caption("Earnings use who really left, not the model's own predictions.")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Expected profit by campaign size")
    st.plotly_chart(profit_chart(result), width="stretch", config={"displayModeBar": False})
with right:
    st.subheader("Who is on the list")
    if result.contacts:
        st.table(profile(scores, result.customers).style.format("{:.0f}"))
        st.caption("Medians, so half the customers are above each number and half below.")

st.subheader("Contact list")
if result.contacts == 0:
    st.info("At this cost nobody is worth contacting. Try a cheaper offer.")
else:
    shown = result.customers.drop(columns=["churn", "retcalls"])
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        height=320,
        column_config={
            "customer": st.column_config.NumberColumn("Customer", format="%d"),
            "months": "Months with us",
            "eqpdays": st.column_config.NumberColumn("Phone age, days", format="%d"),
            "mou": st.column_config.NumberColumn("Minutes a month", format="%d"),
            "revenue": st.column_config.NumberColumn("Monthly bill", format="$%.0f"),
            "risk": st.column_config.ProgressColumn(
                "Churn risk", format="percent", max_value=float(scores["risk"].max())
            ),
            "expected_profit": st.column_config.NumberColumn("Expected profit", format="$%.2f"),
        },
    )
    st.download_button("Download the list", shown.to_csv(index=False), "contact_list.csv")
