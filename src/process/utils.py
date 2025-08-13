from datetime import timedelta
from typing import List, Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from core.db.application import OrganizedEntry, ProcessedEntry, RawEntry
from core.logger_utils import get_logger
from process.config import settings

logger = get_logger(__name__)


class EmailInformationExtractor:
    """
    A class to extract relevant information from email entries using OpenAI.
    """

    def __init__(self):
        """
        Initialize the extractor with OpenAI configuration.

        Args:
            api_key: OpenAI API key (defaults to settings.OPENAI_API_KEY)
            model: OpenAI model to use (defaults to settings.OPENAI_MODEL)
        """
        self.api_key = settings.OPENAI_API_KEY
        self.model = settings.OPENAI_MODEL_ID

        # Initialize OpenAI client
        self.llm = ChatOpenAI(api_key=self.api_key, model=self.model, temperature=0)

        # Create prompt template for information extraction
        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert at analyzing job-related emails and extracting key information.

        Please analyze the following email and extract relevant job information in JSON format.

        Email Subject: {subject}
        Email Sender: {sender}
        Email Content: {message}

        Extract the following information and return it as a valid JSON object:
        - job_title: The job title or position being applied for (if mentioned)
        - job_company: The company name (if mentioned)
        - job_location: The job location (city, state, country, or remote if mentioned)
        - application_status: The current status of the application (e.g., "applied", "interviewing", "rejected", "offered")

        If any information is not available in the email, use "Not specified" as the value.
        Be specific and accurate in your extraction. For job titles, use the exact title mentioned.
        For companies, use the full company name if available.
        For locations, include city and state/country if both are mentioned.

        Return only the JSON object, no additional text or explanation.
        """)

        # Create output parser for JSON
        self.parser = JsonOutputParser()

        # Chain the components together
        self.chain = self.prompt | self.llm | self.parser

    def extract_infos(self, raw_entry: RawEntry) -> Optional[ProcessedEntry]:
        """
        Extract relevant information from raw email entry using OpenAI.

        Args:
            raw_entry: Raw email entry containing message content

        Returns:
            ProcessedEntry with extracted information or None if not a job application
        """
        # Check if this is a job-related email
        if not (
            raw_entry.label == "job application"
            or raw_entry.label == "potential job application"
        ):
            return None

        try:
            # Extract information using the chain
            extracted_info = self.chain.invoke(
                {
                    "subject": raw_entry.subject,
                    "sender": raw_entry.sender,
                    "message": raw_entry.message,
                }
            )

            # Create ProcessedEntry with extracted information
            return ProcessedEntry(
                message_id=raw_entry.message_id,
                job_title=extracted_info.get("job_title", "Not specified"),
                job_company=extracted_info.get("job_company", "Not specified"),
                job_location=extracted_info.get("job_location", "Not specified"),
                application_status=extracted_info.get(
                    "application_status", "Not specified"
                ),
                received_at=raw_entry.received_at,
            )

        except Exception as e:
            # Fallback to dummy values if OpenAI extraction fails
            print(f"Error extracting information with OpenAI: {e}")
            return ProcessedEntry(
                message_id=raw_entry.message_id,
                job_title="dummy",
                job_company="dummy",
                job_location="dummy",
                application_status="dummy",
                received_at=raw_entry.received_at,
            )


extract_infos = EmailInformationExtractor().extract_infos


class TableOrganizer:
    """
    A class to organize processed email entries into a structured table format.
    Groups applications by company and job title, maintaining chronological order.
    """

    def __init__(self):
        """
        Initialize the table organizer.
        """
        pass

    def organize_table(
        self, processed_entries: List[ProcessedEntry]
    ) -> List[OrganizedEntry]:
        """
        Organize processed entries into a structured table format.

        Args:
            processed_entries: List of ProcessedEntry objects

        Returns:
            List of OrganizedEntry objects representing the organized table
        """
        if not processed_entries:
            return []

        # Create a dictionary to group entries by company and job title
        organized_dict = {}

        for entry in processed_entries:
            # Create a unique key for company + job title combination
            key = (entry.job_company.lower().strip(), entry.job_title.lower().strip())

            if key not in organized_dict:
                # First time seeing this company + job title combination
                organized_dict[key] = {
                    "job_company": entry.job_company,
                    "job_title": entry.job_title,
                    "application_status": entry.application_status,
                    "applied_at": entry.received_at,
                    "message_ids": [entry.message_id],
                    "job_location": entry.job_location,
                    "last_updated_at": entry.received_at,
                    "total_applications": 1,
                }
            else:
                # Update existing entry
                existing = organized_dict[key]
                existing["message_ids"].append(entry.message_id)
                existing["total_applications"] += 1

                # Update status if this entry has a more recent status
                if self._is_status_more_recent(
                    entry.application_status, existing["application_status"]
                ):
                    existing["application_status"] = entry.application_status

                # Update last updated date
                if entry.received_at > existing["last_updated_at"]:
                    existing["last_updated_at"] = entry.received_at

                # Update location if more specific
                if (
                    entry.job_location != "Not specified"
                    and existing["job_location"] == "Not specified"
                ):
                    existing["job_location"] = entry.job_location

        # Convert dictionary to OrganizedEntry objects
        organized_entries = []
        for key, data in organized_dict.items():
            # Sort message_ids chronologically (assuming received_at order)
            data["message_ids"].sort(key=lambda x: data["applied_at"])

            # Determine applied_at based on status
            if data["application_status"].lower() == "applied":
                applied_at = data["applied_at"]
            else:
                # For non-applied statuses, use last_updated_at as a fallback
                # but this should ideally be updated when an "applied" status email arrives
                applied_at = data["last_updated_at"]

            organized_entry = OrganizedEntry(
                job_company=data["job_company"],
                job_title=data["job_title"],
                application_status=data["application_status"],
                applied_at=applied_at,
                message_ids=data["message_ids"],
                job_location=data["job_location"],
                last_updated_at=data["last_updated_at"],
                total_applications=data["total_applications"],
            )
            organized_entries.append(organized_entry)

        # Sort by company name, then by job title
        organized_entries.sort(
            key=lambda x: (x.job_company.lower(), x.job_title.lower())
        )

        return organized_entries

    def _is_status_more_recent(self, new_status: str, current_status: str) -> bool:
        """
        Determine if a new status is more recent/advanced than the current status.

        Args:
            new_status: The new application status
            current_status: The current application status

        Returns:
            True if new_status is more recent/advanced
        """
        # Define status hierarchy (from earliest to latest)
        status_hierarchy = [
            "Not specified",
            "applied",
            "interviewing",
            "offered",
            "rejected",
        ]

        try:
            new_index = status_hierarchy.index(new_status.lower())
            current_index = status_hierarchy.index(current_status.lower())
            return new_index > current_index
        except ValueError:
            # If status not in hierarchy, assume new is more recent
            return True

    def merge_with_existing_organized(
        self,
        new_organized: List[OrganizedEntry],
        existing_organized: List[OrganizedEntry],
    ) -> List[OrganizedEntry]:
        """
        Merge new organized entries with existing organized entries.

        Args:
            new_organized: New organized entries
            existing_organized: Existing organized entries from database

        Returns:
            Merged list of organized entries
        """
        if not existing_organized:
            return new_organized

        # Create lookup for existing entries
        existing_lookup = {}
        for entry in existing_organized:
            key = (entry.job_company.lower().strip(), entry.job_title.lower().strip())
            existing_lookup[key] = entry

        merged_entries = []

        for new_entry in new_organized:
            key = (
                new_entry.job_company.lower().strip(),
                new_entry.job_title.lower().strip(),
            )

            if key in existing_lookup:
                # Merge with existing entry
                existing = existing_lookup[key]
                merged_entry = self._merge_organized_entries(existing, new_entry)
                merged_entries.append(merged_entry)
                # Remove from lookup to avoid duplicates
                del existing_lookup[key]
            else:
                # New entry, add as is
                merged_entries.append(new_entry)

        # Add remaining existing entries that weren't merged
        merged_entries.extend(existing_lookup.values())

        # Sort by company name, then by job title
        merged_entries.sort(key=lambda x: (x.job_company.lower(), x.job_title.lower()))

        return merged_entries

    def _merge_organized_entries(
        self, existing: OrganizedEntry, new: OrganizedEntry
    ) -> OrganizedEntry:
        """
        Merge two organized entries for the same company + job title.

        Args:
            existing: Existing organized entry
            new: New organized entry

        Returns:
            Merged organized entry
        """
        # Combine message IDs (remove duplicates and maintain chronological order)
        all_message_ids = list(set(existing.message_ids + new.message_ids))
        all_message_ids.sort(key=lambda x: existing.applied_at)  # Sort by applied_at

        # Determine the most recent status
        if self._is_status_more_recent(
            new.application_status, existing.application_status
        ):
            final_status = new.application_status
        else:
            final_status = existing.application_status

        # Determine the earliest applied date
        applied_at = min(existing.applied_at, new.applied_at)

        # Determine the latest updated date
        last_updated_at = max(existing.last_updated_at, new.last_updated_at)

        # Update location if more specific
        final_location = existing.job_location
        if (
            new.job_location != "Not specified"
            and existing.job_location == "Not specified"
        ):
            final_location = new.job_location

        return OrganizedEntry(
            job_company=existing.job_company,
            job_title=existing.job_title,
            application_status=final_status,
            applied_at=applied_at,
            message_ids=all_message_ids,
            job_location=final_location,
            last_updated_at=last_updated_at,
            total_applications=len(all_message_ids),
        )


# Create instance of TableOrganizer
table_organizer = TableOrganizer()


# Function to organize the processed table
def organize_table(processed_entries: List[ProcessedEntry]) -> List[OrganizedEntry]:
    """
    Organize processed entries into a structured table format.

    Args:
        processed_entries: List of ProcessedEntry objects

    Returns:
        List of OrganizedEntry objects representing the organized table
    """
    return table_organizer.organize_table(processed_entries)


def organize_single_entry(processed_entry: ProcessedEntry) -> List[OrganizedEntry]:
    """
    Organize a single processed entry using sophisticated matching algorithm.

    Matching priority:
    1. Company name (case-insensitive)
    2. Job title (case-insensitive)
    3. Date within 6 months
    4. Create new entry if no match found

    Args:
        processed_entry: Single ProcessedEntry object

    Returns:
        List of OrganizedEntry objects (usually just one, but could be more if merging)
    """
    try:
        from core.config import settings
        from core.db.application import OrganizedEntry
        from core.db.mongo import connection

        database = connection.get_database(settings.MONGO_DATABASE_NAME)
        collection = database["organized_entry"]

        # Step 1: Find all entries with matching company name (case-insensitive)
        company_matches = collection.find(
            {
                "job_company": {
                    "$regex": f"^{processed_entry.job_company}$",
                    "$options": "i",
                }
            }
        )

        company_candidates = []
        for doc in company_matches:
            try:
                existing_entry = OrganizedEntry.from_mongo(doc)
                company_candidates.append(existing_entry)
            except Exception as e:
                logger.warning(f"Could not convert existing organized entry: {e}")
                continue

        if not company_candidates:
            # No company match - create new entry
            logger.info(
                f"No company match found for '{processed_entry.job_company}', creating new entry"
            )
            return organize_table([processed_entry])

        # Step 2: Filter by job title if multiple company matches
        title_candidates = []
        for entry in company_candidates:
            if (
                entry.job_title.lower().strip()
                == processed_entry.job_title.lower().strip()
            ):
                title_candidates.append(entry)

        if not title_candidates:
            # No title match - create new entry
            logger.info(
                f"No title match found for '{processed_entry.job_title}' at '{processed_entry.job_company}', creating new entry"
            )
            return organize_table([processed_entry])

        if len(title_candidates) == 1:
            # Single match - update existing entry
            existing_entry = title_candidates[0]
            logger.info(
                f"Single match found for '{processed_entry.job_company}' - '{processed_entry.job_title}', updating existing entry"
            )
            return _update_existing_entry(existing_entry, processed_entry)

        # Step 3: Multiple title matches - find best date match within 6 months
        best_match = _find_best_date_match(title_candidates, processed_entry)

        if best_match:
            # Found suitable match - update existing entry
            logger.info(
                f"Best date match found for '{processed_entry.job_company}' - '{processed_entry.job_title}', updating existing entry"
            )
            return _update_existing_entry(best_match, processed_entry)
        else:
            # No suitable date match - create new entry
            logger.info(
                f"No suitable date match found for '{processed_entry.job_company}' - '{processed_entry.job_title}', creating new entry"
            )
            return organize_table([processed_entry])

    except Exception as e:
        logger.error(f"Error organizing single entry: {e}")
        # Fallback to simple organization
        return organize_table([processed_entry])


def _find_best_date_match(
    existing_entries: List[OrganizedEntry],
    new_entry: ProcessedEntry,
    max_date_diff: int = 180,
) -> Optional[OrganizedEntry]:
    """
    Find the best date match among existing entries within max_date_diff.

    Args:
        existing_entries: List of existing OrganizedEntry objects
        new_entry: New ProcessedEntry object
        max_date_diff: Maximum date difference in days, default is 180 days (6 months)

    Returns:
        Best matching OrganizedEntry or None if no suitable match
    """
    try:
        from datetime import datetime

        # Parse the new entry's date
        new_date = datetime.fromisoformat(new_entry.received_at.replace("Z", "+00:00"))

        # Calculate max date diff ago from new entry date
        max_date_diff_ago = new_date - timedelta(days=max_date_diff)

        best_match = None
        smallest_date_diff = float("inf")

        for existing_entry in existing_entries:
            try:
                # Parse existing entry's last updated date
                existing_date = datetime.fromisoformat(
                    existing_entry.last_updated_at.replace("Z", "+00:00")
                )

                # Check if date is within 6 months
                if existing_date >= max_date_diff_ago:
                    # Calculate date difference (absolute value)
                    date_diff = abs((existing_date - new_date).days)

                    # Update best match if this is closer
                    if date_diff < smallest_date_diff:
                        smallest_date_diff = date_diff
                        best_match = existing_entry

            except Exception as e:
                logger.warning(f"Could not parse date for existing entry: {e}")
                continue

        if best_match:
            logger.info(
                f"Found best date match: {best_match.job_company} - {best_match.job_title} "
                f"(date diff: {smallest_date_diff} days)"
            )

        return best_match

    except Exception as e:
        logger.error(f"Error finding best date match: {e}")
        return None


def _update_existing_entry(
    existing_entry: OrganizedEntry, new_entry: ProcessedEntry
) -> List[OrganizedEntry]:
    """
    Update an existing organized entry with new information.

    Args:
        existing_entry: Existing OrganizedEntry to update
        new_entry: New ProcessedEntry with updated information

    Returns:
        List containing the updated OrganizedEntry
    """
    try:
        # Add new message ID if not already present
        if new_entry.message_id not in existing_entry.message_ids:
            existing_entry.message_ids.append(new_entry.message_id)

        # Update status if new entry has more recent status
        if _is_status_more_recent(
            new_entry.application_status, existing_entry.application_status
        ):
            existing_entry.application_status = new_entry.application_status
            logger.info(f"Updated status to: {new_entry.application_status}")

        # Update last updated date
        if new_entry.received_at > existing_entry.last_updated_at:
            existing_entry.last_updated_at = new_entry.received_at

        # Update missing or less specific information with more specific data
        # Job Title: Update if existing is not specified and new is specified
        if (
            existing_entry.job_title.lower() == "not specified"
            and new_entry.job_title.lower() != "not specified"
        ):
            existing_entry.job_title = new_entry.job_title
            logger.info(f"Updated job title to: {new_entry.job_title}")

        # Job Location: Update if existing is not specified and new is specified
        if (
            existing_entry.job_location.lower() == "not specified"
            and new_entry.job_location.lower() != "not specified"
        ):
            existing_entry.job_location = new_entry.job_location
            logger.info(f"Updated job location to: {new_entry.job_location}")

        # Applied Date: Only update when status is "applied"
        if new_entry.application_status.lower() == "applied":
            # If existing entry doesn't have an applied date, set it
            if existing_entry.applied_at.lower() == "not specified":
                existing_entry.applied_at = new_entry.received_at
                logger.info(f"Set applied date to: {new_entry.received_at}")
            # If new entry is earlier than existing applied date, update it
            elif new_entry.received_at < existing_entry.applied_at:
                existing_entry.applied_at = new_entry.received_at
                logger.warning(
                    f"Updated applied date to earlier date: {new_entry.received_at}"
                )

        # Update total applications count
        existing_entry.total_applications = len(existing_entry.message_ids)

        logger.info(
            f"Updated existing entry: {existing_entry.job_company} - {existing_entry.job_title}"
        )
        return [existing_entry]

    except Exception as e:
        logger.error(f"Error updating existing entry: {e}")
        # Fallback to creating new entry
        return organize_table([new_entry])


def _is_status_more_recent(new_status: str, current_status: str) -> bool:
    """
    Determine if a new status is more recent/advanced than the current status.

    Args:
        new_status: The new application status
        current_status: The current application status

    Returns:
        True if new_status is more recent/advanced
    """
    # Define status hierarchy (from earliest to latest)
    status_hierarchy = [
        "Not specified",
        "applied",
        "interviewing",
        "offered",
        "rejected",
    ]

    try:
        new_index = status_hierarchy.index(new_status.lower())
        current_index = status_hierarchy.index(current_status.lower())
        return new_index > current_index
    except ValueError:
        # If status not in hierarchy, assume new is more recent
        return True


# Function to merge with existing organized entries
def merge_organized_entries(
    new_organized: List[OrganizedEntry], existing_organized: List[OrganizedEntry]
) -> List[OrganizedEntry]:
    """
    Merge new organized entries with existing organized entries.

    Args:
        new_organized: New organized entries
        existing_organized: Existing organized entries from database

    Returns:
        Merged list of organized entries
    """
    return table_organizer.merge_with_existing_organized(
        new_organized, existing_organized
    )
