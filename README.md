# Who is worth a retention call?

**Calling the customers most likely to leave is the obvious plan. It earns about $450. Weighing that risk by each customer's bill earns about $2,550 from the same number of calls.**

I scored 31,047 phone customers the model had never seen, then checked each calling plan against who really left.

![The interactive page](docs/page.png)

Open [docs/index.html](docs/index.html) after cloning to change the offer and watch the plan move. No setup needed.

| Plan | Calls | Earned |
|---|---:|---:|
| **Risk times bill, stop when a call stops paying** | 1,598 | **$2,558** |
| Highest risk first, same number of calls | 1,598 | $455 |
| Call everyone | 31,047 | -$60,796 |

This assumes a $3 offer that keeps one in five leavers, a 40% margin, and saved customers staying 12 months. Only about 2% of customers leave, so luck plays a big part. The 95% range is about $300 to $5,000, and the gain over ranking by risk is $200 to $4,500. If the offer keeps only one in ten, that gain is no longer certain.

## How good is the model?

| | |
|---|---|
| Churn in the riskiest 10%, compared with average | **2.7 times** (95% range 2.3 to 3.0) |
| The same, calling the oldest phones first | 1.1 times |
| Share of all leavers found in that 10% | 27% |
| Predicted churn against actual churn | 1.94% against 1.96% |
| AUC on customers the model never saw | 0.68 |

**The riskiest moment is month 11.** Churn reaches 4.1%, twice the average. It looks like contracts ending, but the file has no contract dates, so that's my guess.

![Churn by month](docs/anniversary.png)

**The risk scores can be used as real probabilities.** That matters here, because the profit math multiplies them by dollars.

![Predicted and actual churn](docs/predicted_vs_actual.png)

## Try it

```bash
pip install -e ".[dev]"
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

## Data

Cell2Cell, a teaching case from the Teradata Center for Customer Relationship Management at Duke University. The case uses a made-up company name and doesn't say how the data was prepared. I found no license, so the file stays out of this repo and `churn train` downloads it from a [public copy](https://github.com/carlconste/cell2cell).
