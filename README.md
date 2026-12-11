# instant-ai

Read the Contributing information carefully before committing

## Table of Contents

- [Contributing](#contributing)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Automatic analysis](#automatic-analysis-appanalytics)
- [Architecture Diagram](#architecture-diagram)
- [License](#license)

## Contributing

Follow the following instructions for Contributing to the repository.

1. **Fork** the repository.

2. **Create a new branch**:  

   ```bash
   git checkout -b [your-branch-name]
   ```

   ***To delete this local branch, use:***:

   ```bash
   git branch -d [your-branch-name]
   ```

   ***If the branch hasn’t been merged and you still want to delete it, you can force delete it with***:

   ```bash
   git branch -D [your-branch-name]
   ```

   ***To switch back to the main branch, use the following command:***

   ```bash
   git checkout main
   ```

3. **Commit your changes**:  
    follow the commit message format

    ```bash
    git commit -m 'commit-00006: commit message'
    ```

    ***To check the last commit message***

    ```bash
    git log -1
    ```

4. **Push to the branch**:  

   ```bash
   git push origin [your-branch-name]
   ```

## Installation

Install Redis

``` bash
sudo apt-get install redis-server
```

Follow these steps to set up the project:

```bash
git clone https://github.com/neonsodium/instant-ai.git

cd instant-ai

python3 -m venv venv

source venv/bin/activate

pip3 install -r requirements.txt
```

## Usage

To run the flask server, execute the following command:

```bash
python3 run.py
```

To run the celery worker, execute the following command:

```bash
celery -A celery_worker.celery worker --loglevel=info
```

To run the redis, execute the following command:

```bash
redis-server
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m pytest --cov=app    # with coverage
```

Every backend function has at least two passing cases and one bad-input case.
`tests/unit` holds the pure functions and needs nothing else. `tests/api` holds the HTTP
routes, Celery tasks, decorators and Mongo/Redis code; it needs MongoDB and Redis running
locally and is skipped otherwise; no Celery worker is needed, because tasks run inline under test.
Tests use their own storage (a temporary projects folder, the `instant-ai-test` database
and Redis database 15), so real projects are never touched.

`evals/` measures whether the ML is *right*, not just whether it runs, on data with a
known answer. Rerun the relevant eval before and after any model change and quote both
numbers in the commit message:

```bash
python -m evals.ranking_eval          # driver ranking (about 20 s)
python -m evals.segmentation_eval     # segments, definitions, cost at 10k/20k rows (about 15 s)
python -m evals.forecast_eval         # backtest vs a 28-day mean, what-if direction (about 10 s)
python -m evals.forecast_eval --csv sales.csv   # the backtest on your own order data
```

Tests marked `xfail` pin known bugs, each with its cause in the `reason`. When a fix
lands, the test starts passing and pytest fails it as `XPASS(strict)`: remove the
marker in the same change.

## Automatic analysis (`app/analytics`)

One typed package answers the questions a dataset is usually uploaded for. Every
analysis is one entry in `app/analytics/catalog.py::ANALYSES`; the routes, the Celery
task, the command line and the automatic run are all built from that table.

| Analysis | Answers |
|---|---|
| `profile` | What is each column (date, amount, rate, category, identifier) and what is wrong with the data |
| `drivers` | What moves the KPI, how strongly, in which direction, and how much the columns explain |
| `forecast` | Where the KPI is heading, with a range sized from backtest error |
| `anomalies` | Which periods were unusual, and which category values were behind them |
| `changes` | How the latest period compares with the one before, and what moved out of line |
| `segments` | Which groups of rows exist, described in words and sized by KPI |
| `auto` | All of the above in one run, as findings ranked by importance |

```bash
python -m app.analytics sales.csv                       # ranked findings as text
python -m app.analytics sales.csv --analysis forecast --kpi Revenue --months 6
python -m app.analytics sales.csv --format json > result.json
```

Over HTTP (see `docs/API_Documentation.md`): `GET /projects/analyses`,
`GET /projects/<id>/dataset/profile`, `POST /projects/<id>/analysis/<name>` to start a
task and `POST /projects/<id>/analysis/<name>/result` to read it. The KPI and the date
column are inferred when left out. The frontend shows the `auto` result on the
Insights page.

`python -m evals.analytics_eval` scores the package on data with planted answers, and
with `--real` on public datasets it downloads (retail orders, bike sharing, NYC taxi
demand and others). Current numbers: forecast error on held-out monthly totals 5.5%
synthetic / 12.5% mean and 5.2% median public, against 22.5% / 19.0% / 12.5% for a
flat recent average; anomalies 0.98 precision and 0.93 recall at 5% noise; 4 of 5
documented NYC taxi incidents flagged. Known limit: on a series with under two years
of history and a strong season (bike sharing) the backtest cannot see the turn of the
season, and the forecast stays close to the recent level.

Lint and types for this package: `ruff check app/analytics` and `mypy` (configured in
`pyproject.toml`).

## Architecture Diagram

![Architecture Diagram](./assets/architecture-diagram.jpeg)

## Cluster Level and Path

```text
            Root           
          /  |  \
         0   1   2         level: 0, path: []
       /|\    
      0 1 2                level: 1, path: [0]
```

## License

This is proprietary code belonging to PESU Venture Labs. All rights reserved. Unauthorized use, distribution, or modification of this code is strictly prohibited.
