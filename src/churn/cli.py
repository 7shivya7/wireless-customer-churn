"""Command line entry points: `churn train` and `churn plan`."""

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from churn import campaign, pipeline

app = typer.Typer(help=__doc__, no_args_is_help=True)


@app.command()
def train() -> None:
    """Train the model, score the holdout customers and redraw the charts."""
    typer.echo(json.dumps(pipeline.run(), indent=2))


@app.command()
def plan(
    cost: Annotated[float, typer.Option(help="Cost per customer contacted")] = 3.0,
    save_rate: Annotated[float, typer.Option(min=0, max=1)] = 0.2,
    margin: Annotated[float, typer.Option(min=0, max=1)] = 0.4,
    out: Annotated[Path, typer.Option(help="Where to save the contact list")] = Path(
        "output/contact_list.csv"
    ),
) -> None:
    """Pick the customers worth contacting under one set of assumptions."""
    if not pipeline.SCORES.exists():
        raise typer.BadParameter("No scores yet. Run `churn train` first.")
    offer = campaign.Offer(cost=cost, save_rate=save_rate, margin=margin)
    result = campaign.plan(pd.read_csv(pipeline.SCORES), offer)
    result.customers.drop(columns="churn").round(4).to_csv(out, index=False)
    typer.echo(f"Contact {result.contacts:,} customers")
    typer.echo(f"Expected profit  ${result.expected_profit:,.0f}")
    profits = campaign.outcome(result.customers, offer)
    low, high = campaign.interval(profits) if result.contacts else (0, 0)
    typer.echo(f"Using who left   ${profits.sum():,.0f} (95% range ${low:,.0f} to ${high:,.0f})")
    typer.echo(f"Saved {out}")


if __name__ == "__main__":
    app()
