# Who is worth a retention call?

**The obvious plan is to call the customers most likely to leave. In my test that would earn about $450. Weighing risk by each customer's bill would earn about $2,550 from the same number of calls, if the offer keeps one in five leavers.**

I scored 31,047 phone customers the model had never seen, then checked each calling plan against who really left.

![The interactive page](docs/page.png)

## Built with

| | |
|---|---|
| Type of project | Predictive modeling (classification) and campaign profit analysis |
| Languages | Python, with HTML, CSS and JavaScript for the web page |
| Libraries | pandas, NumPy, scikit-learn, Plotly, Jinja2 |
| App and command line | Streamlit, Typer |
| Checks and platform | pytest, Ruff, Git, GitHub, GitHub Actions |

## What I found

Open [docs/index.html](docs/index.html) after cloning to change the offer and watch the plan move. No setup needed.

| Plan | Calls | Would earn |
|---|---:|---:|
| **Risk times bill, stop when a call stops paying** | 1,598 | **$2,558** |
| Highest risk first, same number of calls | 1,598 | $455 |
| Call everyone | 31,047 | -$60,796 |

No calls were really made. The table uses who really left, plus four assumptions: a $3 offer that keeps one in five leavers, a 40% margin, and saved customers staying 12 months. Only about 2% of customers leave, so luck plays a big part. The 95% range is about $300 to $5,000, and the gain over ranking by risk is $200 to $4,500. If the offer keeps only one in ten, that gain is no longer certain.

## How good is the model?

| | |
|---|---|
| Churn in the riskiest 10%, compared with average | **2.7 times** (95% range 2.3 to 3.0) |
| The same, calling the oldest phones first | 1.1 times |
| Share of all leavers found in that 10% | 27% |
| Predicted churn against actual churn | 1.94% against 1.96% |
| AUC on customers the model never saw | 0.68 |

**The riskiest moment is month 11.** Churn reaches 4.1%, twice the average. It looks like contracts ending, but the file has no contract dates, so that's my guess.

**The risk scores can be used as real probabilities.** That matters here, because the profit math multiplies them by dollars.

![Churn by month, and predicted against actual churn](docs/checks.png)

## Try it

```bash
pip install -r requirements.txt -e ".[dev]"
churn train                          # download, train, score, about a minute
streamlit run app.py                 # the planner, with a contact list to download
churn plan --cost 3 --save-rate 0.2  # the same plan as a CSV
pytest
```

## The planner app

The Streamlit app is for whoever runs the campaign. It shows who is on the list and exports it.

![The planner app](docs/app.png)

## How it works

```mermaid
flowchart LR
    A[data.py<br>download and clean] --> B[model.py<br>compare and train]
    B --> C[evaluate.py<br>lift and calibration]
    B --> D[campaign.py<br>profit per customer]
    D --> E[page.py<br>web page]
    D --> F[app.py<br>planner]
```

- **Training on a skewed sample.** Half the training customers left, against 2% in real life. I rescale the scores afterwards, so 0.05 means a 5% chance of leaving.
- **Choosing the model.** Five fold cross validation, on the training sample only. Adding ratios like minutes change and phone age against tenure moved boosting from 0.679 to 0.687. Logistic regression got 0.633.
- **Choosing who to contact.** A customer is worth contacting when `risk × save rate × value of a save` is more than the offer costs. A customer with a big bill can be worth a call at a lower risk.

## Before using this for real

- The save rate, margin and offer cost are assumptions. I'd hold back a random group from the first campaign to measure the save rate.
- The model says who is likely to leave. It doesn't say who an offer would change, and a call can even remind someone to cancel.
- The data is from around 2002.

## Check the numbers

| Claim | Where it comes from |
|---|---|
| What each plan would earn, and the ranges | [`campaign.py`](src/churn/campaign.py), saved in [`docs/results.json`](docs/results.json) |
| Lift, AUC, predicted and actual churn | [`evaluate.py`](src/churn/evaluate.py) and [`pipeline.py`](src/churn/pipeline.py), same file |
| Churn by month | [`page.py`](src/churn/page.py) |

`churn train` downloads the data, checks it is the same file I used, and rebuilds all of it. A [test](tests/test_readme.py) fails if the main tables here stop matching the results.

## Data

Cell2Cell, a teaching case from the Teradata Center for Customer Relationship Management at Duke University. `churn train` downloads it from a [public copy](https://github.com/carlconste/cell2cell).

## Rebuild it on your own machine

You need Python 3.12 or newer and nothing from me. [`requirements.txt`](requirements.txt) has the exact versions I used. GitHub rebuilds the results from scratch on Linux and Windows after every change, then [checks them](.github/workflows/tests.yml) against this README. The same rebuild also passed on macOS in December 2026.

The data is public. It downloads on its own, with no account, form or approval. If the link ever stops working, get the Cell2Cell file elsewhere and save it as `data/cell2cell.csv`.

## Can this be reused?

**The data and the dollar results can't be.**

- I found no license for the data, so it isn't in this repo. Check with the owner before using it.
- The case uses a made-up company name and doesn't say how the data was prepared. Don't quote these results as facts about a real carrier.
- The dollar figures depend on my assumptions about the offer. They show the method, not what a real campaign would earn.
- The code has no license either, so please ask me before reusing it.

## Credit and citation

If you use this code or refer to this work, please credit me and link to this repo:

> Shivya Kalra (2026). *Who is worth a retention call?* https://github.com/7shivya7/wireless-customer-churn

This covers my code, charts and writing. The source data belongs to its owners and keeps their terms.
