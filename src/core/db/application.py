import uuid
from typing import List, Optional

from pydantic import UUID4, BaseModel, ConfigDict, Field
from pymongo import errors

import core.logger_utils as logger_utils
from core.config import settings
from core.db.mongo import connection
from core.errors import ImproperlyConfiguredError

_database = connection.get_database(settings.MONGO_DATABASE_NAME)

logger = logger_utils.get_logger(__name__)


class BaseEntry(BaseModel):
    id: UUID4 = Field(default_factory=uuid.uuid4)

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    @classmethod
    def from_mongo(cls, data: dict):
        """Convert "_id" (str object) into "id" (UUID object)."""
        if not data:
            return data

        id = data.pop("_id", None)
        return cls(**dict(data, id=id))

    def to_mongo(self, **kwargs) -> dict:
        """Convert "id" (UUID object) into "_id" (str object)."""
        exclude_unset = kwargs.pop("exclude_unset", False)
        by_alias = kwargs.pop("by_alias", True)

        parsed = self.model_dump(
            exclude_unset=exclude_unset, by_alias=by_alias, **kwargs
        )

        if "_id" not in parsed and "id" in parsed:
            parsed["_id"] = str(parsed.pop("id"))

        return parsed

    def save(self, existing_doc=False, **kwargs):
        collection = _database[self._get_collection_name()]

        try:
            if existing_doc:
                result = collection.update_one(
                    {"_id": str(self.id)},
                    {"$set": self.to_mongo(**kwargs)},
                    upsert=False,
                )
                return result.upserted_id
            else:
                result = collection.insert_one(self.to_mongo(**kwargs))
            return result.inserted_id
        except errors.WriteError:
            logger.exception("Failed to insert document.")

            return None

    @classmethod
    def get_or_create(cls, **filter_options) -> Optional[str]:
        collection = _database[cls._get_collection_name()]
        try:
            instance = collection.find_one(filter_options)
            if instance:
                return str(cls.from_mongo(instance).id)
            new_instance = cls(**filter_options)
            new_instance = new_instance.save()
            return new_instance
        except errors.OperationFailure:
            logger.exception("Failed to retrieve or create document.")

            return None

    @classmethod
    def find(cls, **filter_options):
        collection = _database[cls._get_collection_name()]
        try:
            instance = collection.find_one(filter_options)
            if instance:
                return cls.from_mongo(instance)

            return None
        except errors.OperationFailure:
            logger.error("Failed to retrieve document")

            return None

    @classmethod
    def bulk_insert(cls, documents: List, **kwargs) -> Optional[List[str]]:
        collection = _database[cls._get_collection_name()]
        try:
            result = collection.insert_many(
                [doc.to_mongo(**kwargs) for doc in documents]
            )
            return result.inserted_ids
        except errors.WriteError:
            logger.exception("Failed to insert documents.")

            return None

    @classmethod
    def _get_collection_name(cls):
        if not hasattr(cls, "Settings") or not hasattr(cls.Settings, "name"):
            raise ImproperlyConfiguredError(
                "Document should define an Settings configuration class with the name of the collection."
            )

        return cls.Settings.name


class RawEntry(BaseEntry):
    message_id: str
    subject: str
    snippet: str
    message: str
    sender: str
    received_at: str
    label: str

    class Settings:
        name = "raw_entry"


class ProcessedEntry(BaseEntry):
    message_id: str
    job_title: str
    job_company: str
    job_location: str
    application_status: str
    received_at: str

    class Settings:
        name = "processed_entry"


class OrganizedEntry(BaseEntry):
    job_company: str
    job_title: str
    application_status: str
    applied_at: str  # The date when the application was first applied
    message_ids: List[str]  # List of message_ids in chronological order
    job_location: str
    last_updated_at: str  # The date when the application was last updated
    total_applications: int = (
        1  # Count of applications for this company+title combination
    )

    class Settings:
        name = "organized_entry"
