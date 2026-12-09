import json
import os
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pendulum
from airflow.decorators import dag, task


def call(step, run_id):
    endpoint = os.environ.get("FLATS_URL", "http://api:8000")
    url = f"{endpoint}/internal/{step}?" + urlencode({"run": run_id})
    with urlopen(Request(url, method="POST"), timeout=600) as response:
        return json.load(response)


@dag(dag_id="flat_nightly", schedule="0 2 * * *", start_date=pendulum.datetime(2026,1,1,tz="Europe/Moscow"),
     catchup=False, max_active_runs=1, default_args={"retries": 2})
def nightly():
    @task
    def load(run_id=None):
        return call("load", run_id)

    @task
    def score(run_id=None):
        return call("score", run_id)

    @task
    def publish(run_id=None):
        return call("publish", run_id)

    @task.sensor(poke_interval=3, timeout=300, mode="reschedule")
    def finish(run_id=None):
        return call("finish", run_id)["complete"]

    load() >> score() >> publish() >> finish()


@dag(dag_id="flat_weekly_train", schedule="0 5 * * 1", start_date=pendulum.datetime(2026,1,1,tz="Europe/Moscow"),
     catchup=False, max_active_runs=1, default_args={"retries": 1})
def weekly():
    @task
    def train(run_id=None):
        return call("train", run_id)

    train()


nightly()
weekly()