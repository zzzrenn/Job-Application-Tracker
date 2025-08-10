import os
import sys

from dotenv import load_dotenv

# load environment variables
load_dotenv()

# Add the project root to path to resolve module imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import bytewax.operators as op
from bytewax.dataflow import Dataflow
from data_flow.stream_input import RabbitMQSource
from data_flow.stream_output import MyMongoSink
from utils import extract_infos

from core.db.application import RawEntry
from core.logger_utils import get_logger

logger = get_logger(__name__)


def process_entry(data: dict) -> dict:
    """
    Process raw entry data and extract relevant information.
    Returns the processed entry or None if not relevant.
    """
    try:
        # Convert dict to RawEntry
        raw_entry = RawEntry(**data)

        # Extract information using utils
        processed_entry = extract_infos(raw_entry)

        if processed_entry:
            logger.info(f"Processed relevant entry: {raw_entry.message_id}")
            return processed_entry.model_dump()
        else:
            logger.debug(
                f"Skipped non-relevant entry: {raw_entry.message_id} (label: {raw_entry.label})"
            )
            return None

    except Exception as e:
        logger.error(f"Error processing entry: {e}")
        return None


def filter_relevant_entries(entry: dict) -> bool:
    """Filter out None entries (non-relevant labels)."""
    return entry is not None


# Create the dataflow
flow = Dataflow("Email Processing Pipeline")

# Input stream from RabbitMQ
stream = op.input("input", flow, RabbitMQSource())

# Process entries to extract relevant information
processed_stream = op.map("process", stream, process_entry)

# Filter out non-relevant entries (None values)
relevant_stream = op.filter("filter", processed_stream, filter_relevant_entries)

# Output to MongoDB using proper output operation
op.output("output", relevant_stream, MyMongoSink())
