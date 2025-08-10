from core.db.application import ProcessedEntry, RawEntry


def extract_infos(raw_entry: RawEntry) -> ProcessedEntry:
    if (
        raw_entry.label == "job application"
        or raw_entry.label == "potential job application"
    ):
        return ProcessedEntry(
            message_id=raw_entry.message_id,
            job_title="dummy",
            job_company="dummy",
            job_location="dummy",
            application_status="dummy",
            received_at=raw_entry.received_at,
        )
    else:
        return None
