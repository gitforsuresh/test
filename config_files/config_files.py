CONFIG = {
    "target_table": {
        # Fully-qualified target table (the incident agent reads it as well)
        "catalog": "workspace",
        "schema": "default",
        "name": "job_error_details",
    },
    "long_running": {
        # Runs still executing longer than this are flagged with run_status='LONG_RUNNING'.
        "threshold_minutes": 60,
    },
}