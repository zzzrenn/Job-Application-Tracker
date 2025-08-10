from typing import List

from bytewax.outputs import DynamicSink, StatelessSinkPartition

from core.db.application import ProcessedEntry
from core.logger_utils import get_logger

logger = get_logger(__name__)


class MyMongoSink(DynamicSink):
    """
    A Bytewax sink for saving data to MongoDB using a model's .save() method.
    """

    def build(
        self, step_id: str, worker_index: int, worker_count: int
    ) -> StatelessSinkPartition:
        """
        Creates and returns a MyMongoSinkPartition for a worker.
        """
        return MyMongoSinkPartition()


class MyMongoSinkPartition(StatelessSinkPartition):
    """
    The partition for saving items to MongoDB.

    This class handles the actual connection and write logic.
    """

    def write_batch(self, items: List[any]):
        """
        Receives a batch of items and saves each one.
        """
        for item in items:
            try:
                # Convert dictionary to ProcessedEntry instance if it's a dict
                if isinstance(item, dict):
                    processed_entry = ProcessedEntry(**item)
                    processed_entry.save()
                    logger.info(f"Successfully saved item: {item}")
                else:
                    # If it's already a ProcessedEntry instance, save directly
                    item.save()
                    logger.info(f"Successfully saved item: {item}")
            except Exception as e:
                logger.error(f"Error saving item: {item}. Error: {e}")
