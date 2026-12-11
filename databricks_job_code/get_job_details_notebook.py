# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Setup: config, SDK client, target table
import importlib
from datetime import datetime, timezone

import config_files.config_files
importlib.reload(config_files.config_files)
from config_files.config_files import CONFIG

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.jobs import RunResultState
from pyspark.sql import Row
from pyspark.sql import functions as F
from pyspark.sql.types import (
    LongType, StringType, StructField, StructType, TimestampType,
)

# Pre-authenticated SDK client: replaces raw REST calls, the notebook API token
# and the hardcoded workspace URLs previously kept in config_files.py.
w = WorkspaceClient()

# Fully-qualified target table (the incident agent reads this table as well).
TABLE = (
    f"{CONFIG['target_table']['catalog']}."
    f"{CONFIG['target_table']['schema']}."
    f"{CONFIG['target_table']['name']}"
)

# Explicit schema shared by all rows this pipeline writes, so that columns
# which are NULL for every row (e.g. notebook_path) still get the right type.
ROW_SCHEMA = StructType([
    StructField("job_id", LongType()),
    StructField("job_name", StringType()),
    StructField("run_id", LongType()),
    StructField("job_run_id", LongType()),
    StructField("task_key", StringType()),
    StructField("error_message", StringType()),
    StructField("error_trace", StringType()),
    StructField("state_message", StringType()),
    StructField("start_time", LongType()),
    StructField("end_time", LongType()),
    StructField("notebook_path", StringType()),
    StructField("git_url", StringType()),
    StructField("git_branch", StringType()),
    StructField("ingested_at", TimestampType()),
    StructField("status", StringType()),
    StructField("job_url", StringType()),
    StructField("run_status", StringType()),
])


def job_url(job_id, run_id):
    """Deep link to a job run page in this workspace."""
    return f"{w.config.host.rstrip('/')}/#job/{job_id}/run/{run_id}"

# COMMAND ----------

# DBTITLE 1,Ensure / evolve target table (job_url backfill)
def ensure_table():
    """Create the target table on the first run and evolve older versions in place."""
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            job_id BIGINT, job_name STRING, run_id BIGINT, job_run_id BIGINT,
            task_key STRING, error_message STRING, error_trace STRING,
            state_message STRING, start_time BIGINT, end_time BIGINT,
            notebook_path STRING, git_url STRING, git_branch STRING,
            ingested_at TIMESTAMP, status STRING,
            job_url STRING, run_status STRING,
            incident_no STRING, actioned_at TIMESTAMP
        )
    """)
    # Evolve tables created by the old overwrite-based version (idempotent).
    existing_cols = {
        r["column_name"]
        for r in spark.sql(f"""
            SELECT column_name FROM system.information_schema.columns
            WHERE table_catalog = '{CONFIG['target_table']['catalog']}'
              AND table_schema = '{CONFIG['target_table']['schema']}'
              AND table_name = '{CONFIG['target_table']['name']}'
        """).collect()
    }
    for col, ddl in (
        ("job_url", "STRING"), ("run_status", "STRING"),
        ("incident_no", "STRING"), ("actioned_at", "TIMESTAMP"),
    ):
        if col not in existing_cols:
            spark.sql(f"ALTER TABLE {TABLE} ADD COLUMN {col} {ddl}")
    # Backfill job_url for rows written before the column existed.
    spark.sql(f"""
        UPDATE {TABLE}
        SET job_url = concat('{w.config.host.rstrip('/')}', '/#job/',
                             cast(job_id AS STRING), '/run/', cast(job_run_id AS STRING))
        WHERE job_url IS NULL AND job_id IS NOT NULL AND job_run_id IS NOT NULL
    """)
    print(f"target table ready: {TABLE}")

# COMMAND ----------

# DBTITLE 1,Incremental failure discovery from system tables
def get_watermark_ms():
    """Epoch-millis watermark: the latest failed-run end already ingested.
    Falls back to 'now' on a fresh table, so only failures that occur after
    the first ingest run are captured (no historical backfill)."""
    row = spark.sql(f"""
        SELECT max(end_time) AS max_end
        FROM {TABLE}
        WHERE run_status IS NULL OR run_status = 'FAILED'
    """).first()
    if row["max_end"] is not None:
        return row["max_end"]
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def discover_new_failures():
    """Newly failed parent runs from the job_run_timeline system table.

    - Incremental: only runs ending after the ingest watermark (minus a small
      overlap, because system tables can lag; the MERGE dedupes anyway).
    - Recovered jobs are excluded: a failed run only qualifies while the job's
      LATEST terminal run is still a failure - a job that failed earlier and
      has since succeeded is skipped.
    - One run can span several timeline slices (a RUNNING slice + a terminal
      slice); run_latest_rn keeps only the terminal slice per run.
    """
    watermark_ms = get_watermark_ms() - 60 * 60 * 1000  # 1h overlap
    failures = spark.sql(f"""
        WITH runs AS (
            SELECT job_id, run_id,
                   period_start_time AS start_ts, period_end_time AS end_ts,
                   result_state,
                   row_number() OVER (PARTITION BY run_id ORDER BY period_end_time DESC) AS run_latest_rn
            FROM system.lakeflow.job_run_timeline
            WHERE run_type = 'JOB_RUN'
              AND period_end_time > timestamp_millis({watermark_ms})
        ),
        terminal AS (
            SELECT * FROM runs WHERE result_state IS NOT NULL
        ),
        failed_runs AS (
            SELECT * FROM terminal
            WHERE result_state IN ('ERROR', 'TIMEDOUT') AND run_latest_rn = 1
        ),
        job_latest AS (
            SELECT job_id, result_state AS latest_state
            FROM (
                SELECT job_id, result_state,
                       row_number() OVER (PARTITION BY job_id ORDER BY end_ts DESC) AS rn
                FROM terminal
            ) WHERE rn = 1
        )
        SELECT cast(f.job_id AS BIGINT) AS job_id,
               cast(f.run_id AS BIGINT) AS run_id,
               unix_millis(f.start_ts) AS start_time,
               unix_millis(f.end_ts) AS end_time
        FROM failed_runs f
        JOIN job_latest l ON f.job_id = l.job_id
        WHERE l.latest_state IN ('ERROR', 'TIMEDOUT')
    """)
    return failures

# COMMAND ----------

# DBTITLE 1,Enrich new failures with error details (once per run)
def enrich_new_failures(failures_df):
    """Fetch error details only for runs that are new to the table.

    Every task-level run_id already present is skipped, so a failure is
    enriched and written exactly once, no matter how often this notebook runs.
    Multi-task jobs: all FAILED/TIMEDOUT tasks are captured, not just tasks[0].
    """
    if failures_df is None or failures_df.count() == 0:
        return []
    seen = {
        r["run_id"]
        for r in spark.sql(f"SELECT run_id FROM {TABLE} WHERE run_status IS NULL OR run_status = 'FAILED'").collect()
    }
    rows = []
    for rec in failures_df.collect():
        parent_run_id = rec["run_id"]
        try:
            run = w.jobs.get_run(run_id=parent_run_id)
            job_settings = w.jobs.get(job_id=rec["job_id"]).settings
            git = job_settings.git_source if job_settings else None
            failed_tasks = [
                t for t in (run.tasks or [])
                if t.state and t.state.result_state in (RunResultState.FAILED, RunResultState.TIMEDOUT)
            ]
            for task in failed_tasks:
                if task.run_id in seen:
                    continue  # already ingested - never process twice
                out = w.jobs.get_run_output(run_id=task.run_id)
                meta = out.metadata if out else None
                rows.append({
                    "job_id": rec["job_id"],
                    "job_name": job_settings.name if job_settings else None,
                    "run_id": task.run_id,              # task-level run id (dedup key with task_key)
                    "job_run_id": parent_run_id,         # parent job run id
                    "task_key": task.task_key,
                    "error_message": out.error if out else None,
                    "error_trace": out.error_trace if out else None,
                    "state_message": meta.state.state_message if meta and meta.state else None,
                    "start_time": meta.start_time if meta else rec["start_time"],
                    "end_time": meta.end_time if meta else rec["end_time"],
                    "notebook_path": (
                        task.notebook_task.notebook_path if task.notebook_task else None
                    ),
                    "git_url": git.git_url if git else None,
                    "git_branch": git.git_branch if git else None,
                    "ingested_at": datetime.now(timezone.utc),
                    "status": "N",
                    "job_url": job_url(rec["job_id"], parent_run_id),
                    "run_status": "FAILED",
                })
                seen.add(task.run_id)
        except Exception as e:
            print(f"run {parent_run_id}: {e!r}")  # keep processing the other runs
    return rows

# COMMAND ----------

# DBTITLE 1,Long-running detection + idempotent MERGE
def find_long_running_runs():
    """Flag runs still executing past the configured threshold.
    Reported once per run; when the run later terminates, its terminal row is
    inserted separately under the real task_key."""
    threshold_minutes = CONFIG["long_running"]["threshold_minutes"]
    seen = {
    (r["run_id"], r["task_key"])
    for r in spark.sql(f"""
        SELECT run_id, task_key
        FROM {TABLE}
        WHERE task_key = 'long_running'
    """).collect()
    }
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    rows = []
    for run in w.jobs.list_runs(active_only=True):
        if not run.start_time or run.job_id is None:
            continue
        duration_minutes = (now_ms - run.start_time) / 60_000
        if duration_minutes <= threshold_minutes:
            continue
        if (run.run_id, "long_running") in seen:
            continue  # already flagged for this run
        try:
            name = w.jobs.get(job_id=run.job_id).settings.name
        except Exception:
            name = None
        rows.append({
            "job_id": run.job_id,
            "job_name": name,
            "run_id": run.run_id,
            "job_run_id": run.run_id,
            "task_key": "long_running",
            "error_message": None,
            "error_trace": None,
            "state_message": f"run still executing after {int(duration_minutes)} minutes",
            "start_time": run.start_time,
            "end_time": None,
            "notebook_path": None,
            "git_url": None,
            "git_branch": None,
            "ingested_at": datetime.now(timezone.utc),
            "status": "N",
            "job_url": job_url(run.job_id, run.run_id),
            "run_status": "LONG_RUNNING",
        })
    return rows

def reconcile_long_running_jobs():
    """Update long-running records after their runs reach a terminal state."""

    long_running_df = spark.table(TABLE).filter(
        (F.col("run_status") == "LONG_RUNNING") &
        (F.col("status") == "N")
    )

    run_ids = [
        row["run_id"]
        for row in long_running_df
            .select("run_id")
            .distinct()
            .collect()
    ]

    for run_id in run_ids:

        try:
            run = w.jobs.get_run(run_id=run_id)

            if not run.state:
                continue

            lifecycle = run.state.life_cycle_state

            if lifecycle is None:
                continue

            lifecycle_value = lifecycle.value

            if lifecycle_value not in (
                "TERMINATED",
                "SKIPPED",
                "INTERNAL_ERROR"
            ):
                continue

            result_state = run.state.result_state

            if result_state is not None:
                final_status = result_state.value
            else:
                final_status = lifecycle_value

            end_time = run.end_time

            spark.sql(f"""
                UPDATE {TABLE}
                SET run_status = '{final_status}',
                    end_time = {int(end_time) if end_time else 'NULL'}
                WHERE run_id = {int(run_id)}
                  AND run_status = 'LONG_RUNNING'
            """)

            print(
                f"Run {run_id} reconciled with status {final_status}"
            )

        except Exception as e:
            print(f"Could not reconcile run {run_id}: {e}")

def merge_rows(rows):
    """Append-only upsert on (run_id, task_key): inserts new rows and never
    modifies existing ones, so rows the incident agent already processed
    (status='Y') are never reset and never reprocessed."""
    if not rows:
        print("nothing new to merge")
        return 0
    updates = spark.createDataFrame([Row(**r) for r in rows], ROW_SCHEMA)
    updates.createOrReplaceTempView("job_error_updates")
    spark.sql(f"""
        MERGE INTO {TABLE} AS t
        USING job_error_updates AS s
          ON t.run_id = s.run_id AND t.task_key = s.task_key
        WHEN NOT MATCHED THEN INSERT (
            job_id, job_name, run_id, job_run_id, task_key, error_message,
            error_trace, state_message, start_time, end_time, notebook_path,
            git_url, git_branch, ingested_at, status, job_url, run_status
        ) VALUES (
            s.job_id, s.job_name, s.run_id, s.job_run_id, s.task_key, s.error_message,
            s.error_trace, s.state_message, s.start_time, s.end_time, s.notebook_path,
            s.git_url, s.git_branch, s.ingested_at, s.status, s.job_url, s.run_status
        )
    """)
    return len(rows)

# COMMAND ----------

# DBTITLE 1,Run the ingest
if __name__ == "__main__":

    # Step 1: Ensure Delta table exists
    ensure_table()

    # Step 2: Reconcile previously detected long-running jobs
    reconcile_long_running_jobs()

    # Step 3: Discover newly failed jobs
    failures = discover_new_failures()

    print(
        f"New failed parent runs discovered: {failures.count()}"
    )

    # Step 4: Retrieve failed-task details
    rows = enrich_new_failures(failures)

    print(
        f"Failed rows to merge: {len(rows)}"
    )

    # Step 5: Detect currently long-running jobs
    long_rows = find_long_running_runs()

    print(
        f"Long-running rows to merge: {len(long_rows)}"
    )

    # Step 6: Merge new records
    merge_rows(rows + long_rows)

    # Step 7: Display tracking table
    display(
        spark.table(TABLE)
        .orderBy(F.col("ingested_at").desc())
        .select(
            "job_id",
            "job_name",
            "run_id",
            "task_key",
            "run_status",
            "status",
            "job_url",
            "ingested_at"
        )
    )

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from job_error_details