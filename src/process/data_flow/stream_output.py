from typing import List

from bytewax.outputs import DynamicSink, StatelessSinkPartition

from core.db.application import OrganizedEntry, ProcessedEntry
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


class OrganizedMongoSink(DynamicSink):
    """
    A Bytewax sink for saving organized entries to MongoDB.
    """

    def build(
        self, step_id: str, worker_index: int, worker_count: int
    ) -> StatelessSinkPartition:
        """
        Creates and returns an OrganizedMongoSinkPartition for a worker.
        """
        return OrganizedMongoSinkPartition()


class OrganizedMongoSinkPartition(StatelessSinkPartition):
    """
    The partition for saving organized items to MongoDB.

    This class handles the actual connection and write logic for organized entries.
    """

    def write_batch(self, items: List[any]):
        """
        Receives a batch of organized items and saves each one.
        """
        for item in items:
            try:
                # If it's already an OrganizedEntry instance, save directly
                if hasattr(item, "save") and callable(item.save):
                    # Check if entry exists and decide insert/update
                    existing_entry = OrganizedEntry.find(_id=str(item.id))
                    if existing_entry:
                        # Update existing entry
                        item.save(existing_doc=True)
                        logger.info(
                            f"Updated existing organized item: {item.job_company} - {item.job_title}"
                        )
                    else:
                        # Insert new entry
                        item.save()
                        logger.info(
                            f"Successfully saved new organized item: {item.job_company} - {item.job_title}"
                        )

                elif isinstance(item, dict):
                    # Convert dictionary to OrganizedEntry instance if it's a dict
                    organized_entry = OrganizedEntry(**item)
                    existing_entry = OrganizedEntry.find(_id=str(organized_entry.id))
                    if existing_entry:
                        # Update existing entry
                        organized_entry.save(existing_doc=True)
                        logger.info(f"Updated existing organized item: {item}")
                    else:
                        # Insert new entry
                        organized_entry.save()
                        logger.info(f"Successfully saved new organized item: {item}")
                else:
                    logger.warning(f"Unexpected item type: {type(item)}")
            except Exception as e:
                logger.error(f"Error saving organized item: {item}. Error: {e}")
