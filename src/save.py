import time


def insert_and_wait(group, df, tries=3):
    try:
        group.insert(df, write_options={"wait_for_job": True})
        return True
    except Exception as e:
        print(f"::warning::save failed (try 1): {type(e).__name__}")

    for attempt in range(2, tries + 1):
        time.sleep(90)
        try:
            group.materialization_job.run(await_termination=True)
            return True
        except Exception as e:
            print(f"::warning::save failed (try {attempt}): {type(e).__name__}")
    return False