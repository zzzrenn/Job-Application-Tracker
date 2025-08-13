import base64
import os
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from classifier.inference import EmailClassifier
from core.db.application import RawEntry
from core.logger_utils import get_logger

# Configure logging
logger = get_logger(__name__)


class EmailMonitor:
    """
    Monitors incoming emails, classifies them, and stores them in MongoDB.
    Can process emails from an arbitrary number of days and any new incoming emails.
    Processes emails chronologically starting from the oldest.
    """

    def __init__(
        self,
        model_path: str = "models/email_classifier/best_model",
        credentials_path: str = "config/gmail_credentials.json",
        token_path: str = "config/gmail_token.json",
    ):
        """
        Initialize the email monitor.

        Args:
            model_path: Path to the trained model
            credentials_path: Path to Gmail credentials file
            token_path: Path to Gmail token file
        """
        self.model_path = model_path
        self.credentials_path = credentials_path
        self.token_path = token_path

        # Initialize classifier
        self.classifier = EmailClassifier(model_path)

        # Initialize Gmail service
        self.service = self._initialize_gmail_service()

        # Initialize MongoDB connection using RawEntry model
        self.raw_entry_collection = RawEntry

        logger.info(f"EmailMonitor initialized with model: {model_path}")

    def _initialize_gmail_service(self):
        """Initialize Gmail API service with proper scopes."""
        # Scopes for reading and modifying emails
        scopes = [
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.modify",
        ]

        creds = None
        if os.path.exists(self.token_path):
            creds = Credentials.from_authorized_user_file(self.token_path, scopes)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_path, scopes
                )
                creds = flow.run_local_server(port=0)

            # Save the credentials for the next run
            os.makedirs(os.path.dirname(self.token_path), exist_ok=True)
            with open(self.token_path, "w") as token:
                token.write(creds.to_json())

        return build("gmail", "v1", credentials=creds)

    def _get_email_content(self, message_id: str) -> Optional[Dict]:
        """Get email content including subject, snippet, and body."""
        try:
            message = (
                self.service.users()
                .messages()
                .get(userId="me", id=message_id, format="full")
                .execute()
            )

            # Extract headers
            headers = message["payload"]["headers"]
            subject = next(
                (h["value"] for h in headers if h["name"] == "Subject"), "No Subject"
            )
            sender = next(
                (h["value"] for h in headers if h["name"] == "From"), "Unknown Sender"
            )
            date = next(
                (h["value"] for h in headers if h["name"].lower() == "date"),
                "Unknown Date",
            )
            to = next(
                (h["value"] for h in headers if h["name"] == "To"), "Unknown Recipient"
            )

            # Extract body
            body = ""
            if "parts" in message["payload"]:
                for part in message["payload"]["parts"]:
                    if part["mimeType"] == "text/plain":
                        if "data" in part["body"]:
                            body = base64.urlsafe_b64decode(
                                part["body"]["data"]
                            ).decode("utf-8")
                        break
            elif "body" in message["payload"] and "data" in message["payload"]["body"]:
                body = base64.urlsafe_b64decode(
                    message["payload"]["body"]["data"]
                ).decode("utf-8")

            # Parse date
            # the timezone is in two formats:
            # Thu, 31 Jul 2025 15:04:40 +0000 (UTC)
            # Sat, 09 Aug 2025 21:51:53 GMT
            # where the timezone can be any
            # Remove any timezone name in parentheses
            if "(" in date:
                date = date.split("(")[0].strip()

            # Try parsing with timezone abbreviation (e.g. GMT)
            try:
                parsed_date = datetime.strptime(date, "%a, %d %b %Y %H:%M:%S %Z")
            except ValueError:
                # Try parsing with offset format (e.g. +0000)
                parsed_date = datetime.strptime(date, "%a, %d %b %Y %H:%M:%S %z")

            return {
                "gmail_id": message_id,
                "subject": subject,
                "sender": sender,
                "recipient": to,
                "date": parsed_date.isoformat(),
                "body": body,
                "snippet": message.get("snippet", ""),
                "thread_id": message.get("threadId", ""),
                "internal_date": message.get("internalDate", ""),
                "size_estimate": message.get("sizeEstimate", 0),
            }

        except Exception as e:
            logger.error(f"Error getting email content for {message_id}: {e}")
            return None

    def _classify_email(self, email_content: Dict) -> Tuple[bool, float]:
        """
        Classify email using the trained model.

        Returns:
            Tuple of (is_job_application, confidence_score)
        """
        try:
            # Preprocess the email content
            text = self.classifier.preprocess_text(
                email_content["subject"], email_content["snippet"]
            )

            # Make prediction with probabilities
            prediction_result = self.classifier.predict(text, return_probabilities=True)

            is_job_application = prediction_result["prediction"] == 1
            confidence = prediction_result["probabilities"]["job_application"]

            logger.debug(
                f"Classification result: {is_job_application} (confidence: {confidence:.3f})"
            )

            return is_job_application, confidence

        except Exception as e:
            logger.error(f"Error classifying email: {e}")
            return False, 0.0

    def _ensure_label_exists(self, label_name: str) -> Optional[str]:
        """Ensure a Gmail label exists, create if it doesn't."""
        try:
            # First, try to find existing label (case-insensitive)
            labels = self.service.users().labels().list(userId="me").execute()
            existing_label = next(
                (
                    label
                    for label in labels.get("labels", [])
                    if label.get("name", "").lower() == label_name.lower()
                ),
                None,
            )

            if existing_label:
                logger.info(
                    f"Found existing Gmail label: {existing_label['name']} with ID: {existing_label['id']}"
                )
                return existing_label["id"]

            # Create new label if it doesn't exist
            label_object = {
                "name": label_name,
                "labelListVisibility": "labelShow",
                "messageListVisibility": "show",
            }

            try:
                created_label = (
                    self.service.users()
                    .labels()
                    .create(userId="me", body=label_object)
                    .execute()
                )
                logger.info(
                    f"Created Gmail label: {label_name} with ID: {created_label['id']}"
                )
                return created_label["id"]
            except HttpError as e:
                if e.resp.status == 409:  # Label already exists
                    logger.info(
                        f"Label '{label_name}' already exists (409 error), retrieving ID"
                    )
                    # Add a small delay to ensure the label is fully available
                    time.sleep(1)

                    # Try to get the label ID again after creation attempt
                    try:
                        labels = (
                            self.service.users().labels().list(userId="me").execute()
                        )
                        logger.debug(
                            f"Retrieved {len(labels.get('labels', []))} labels after 409 error"
                        )

                        # Use case-insensitive matching again
                        existing_label = next(
                            (
                                label
                                for label in labels.get("labels", [])
                                if label.get("name", "").lower() == label_name.lower()
                            ),
                            None,
                        )
                        if existing_label:
                            logger.info(
                                f"Successfully retrieved label ID for '{existing_label['name']}': {existing_label['id']}"
                            )
                            return existing_label["id"]
                        else:
                            # Log all label names for debugging
                            label_names = [
                                label.get("name", "NO_NAME")
                                for label in labels.get("labels", [])
                            ]
                            logger.error(
                                f"Label '{label_name}' not found after 409 error. Available labels: {label_names}"
                            )
                            return None
                    except Exception as retry_error:
                        logger.error(
                            f"Error retrieving labels after 409: {retry_error}"
                        )
                        return None
                else:
                    raise  # Re-raise if it's not a 409 error

        except Exception as e:
            logger.error(f"Error ensuring label exists: {e}")
            return None

    def _apply_gmail_label(self, message_id: str, label_name: str) -> bool:
        """Apply a Gmail label to a specific email."""
        try:
            logger.info(
                f"Attempting to apply Gmail label '{label_name}' to email {message_id}"
            )
            label_id = self._ensure_label_exists(label_name)
            if not label_id:
                logger.error(f"Could not ensure label exists: {label_name}")
                return False

            logger.info(f"Label ID obtained: {label_id}, applying to email...")

            # Apply label to the email
            self.service.users().messages().modify(
                userId="me", id=message_id, body={"addLabelIds": [label_id]}
            ).execute()

            logger.info(
                f"Successfully applied Gmail label '{label_name}' (ID: {label_id}) to email {message_id}"
            )
            return True

        except Exception as e:
            logger.error(
                f"Error applying Gmail label '{label_name}' to email {message_id}: {e}"
            )
            return False

    def _store_email_in_mongodb(
        self, email_data: Dict, classification_result: Dict
    ) -> bool:
        """Store email data and classification result in MongoDB using RawEntry model."""
        try:
            # Create RawEntry instance with validated data
            # If classifier predicts class 0, use "potential negative", otherwise "potential job application"
            label_prefix = (
                "potential negative"
                if not classification_result["is_job_application"]
                else "potential job application"
            )

            raw_entry = RawEntry(
                message_id=email_data["gmail_id"],
                subject=email_data["subject"],
                snippet=email_data["snippet"]
                if classification_result["is_job_application"]
                else "",
                message=email_data["body"]
                if classification_result["is_job_application"]
                else "",
                sender=email_data["sender"],
                received_at=email_data["date"],
                label=f"{label_prefix}",
            )

            # Save to MongoDB using the model's save method
            result = raw_entry.save()

            if result:
                logger.info(f"Stored email in MongoDB with ID: {result}")

                # Apply Gmail label if it's a job application
                if classification_result["is_job_application"]:
                    logger.info(
                        "Email classified as job application, applying Gmail label..."
                    )
                    label_success = self._apply_gmail_label(
                        email_data["gmail_id"], "Potential Job Application"
                    )
                    if label_success:
                        logger.info(
                            f"Gmail labeling completed successfully for email {email_data['gmail_id']}"
                        )
                    else:
                        logger.warning(
                            f"Gmail labeling failed for email {email_data['gmail_id']}"
                        )
                else:
                    logger.info(
                        "Email classified as negative (not a job application), skipping Gmail labeling"
                    )

                return True
            else:
                logger.error("Failed to store email in MongoDB")
                return False

        except Exception as e:
            logger.error(f"Error storing email in MongoDB: {e}")
            return False

    def _check_email_processed(self, message_id: str) -> bool:
        """Check if an email has already been processed by looking in MongoDB."""
        try:
            # Check if email already exists in MongoDB
            existing_email = RawEntry.find(message_id=message_id)
            return existing_email is not None
        except Exception as e:
            logger.error(f"Error checking if email {message_id} is processed: {e}")
            return False

    def _get_emails_from_days(self, days: int) -> List[Dict]:
        """Get emails from the last N days."""
        try:
            # Calculate timestamp for N days ago
            days_ago = datetime.now() - timedelta(days=days)
            days_ago_timestamp = int(days_ago.timestamp() * 1000)

            # Query Gmail for messages from the last N days
            query = f"after:{days_ago_timestamp // 1000}"

            results = (
                self.service.users()
                .messages()
                .list(
                    userId="me",
                    labelIds=["INBOX"],
                    q=query,
                    maxResults=10000,  # Get more emails for initial processing
                )
                .execute()
            )

            messages = results.get("messages", [])
            logger.info(f"Found {len(messages)} emails from the last {days} days")

            # Sort messages by internal date (oldest first)
            if messages:
                # Get full message details to sort by internal date
                sorted_messages = []
                for msg in messages:
                    # skip if already processed
                    if self._check_email_processed(msg["id"]):
                        continue

                    try:
                        msg_detail = (
                            self.service.users()
                            .messages()
                            .get(
                                userId="me",
                                id=msg["id"],
                                format="metadata",
                                metadataHeaders=["Date"],
                            )
                            .execute()
                        )
                        # Extract internal date for sorting
                        internal_date = msg_detail.get("internalDate", "0")
                        sorted_messages.append(
                            {"id": msg["id"], "internal_date": internal_date}
                        )
                    except Exception as e:
                        logger.warning(
                            f"Could not get metadata for message {msg['id']}: {e}"
                        )
                        # Fallback to original message
                        sorted_messages.append(msg)

                # Sort by internal date (oldest first)
                sorted_messages.sort(key=lambda x: x.get("internal_date", "0"))
                logger.info(
                    f"Sorted {len(sorted_messages)} messages chronologically (oldest first)"
                )
                return sorted_messages

            return messages

        except HttpError as error:
            logger.error(f"Error getting emails from last {days} days: {error}")
            return []

    def _get_new_emails(self) -> List[Dict]:
        """Get new emails that haven't been processed yet."""
        try:
            # Get recent emails from inbox
            results = (
                self.service.users()
                .messages()
                .list(userId="me", labelIds=["INBOX"], maxResults=100)
                .execute()
            )

            messages = results.get("messages", [])
            if not messages:
                return []

            # Filter out already processed emails by checking MongoDB
            new_messages = []
            for message in messages:
                if not self._check_email_processed(message["id"]):
                    new_messages.append(message)

            logger.info(f"Found {len(new_messages)} new unprocessed emails")
            return new_messages

        except HttpError as error:
            logger.error(f"Error getting new emails: {error}")
            return []

    def process_emails_from_days(
        self, days: int = 1, confidence_threshold: float = 0.5
    ) -> Dict:
        """
        Process emails from the last N days and store them in MongoDB.
        Starts from the oldest email and processes all emails in chronological order.

        Args:
            days: Number of days to look back for emails (default: 1)
            confidence_threshold: Minimum confidence score to classify as job application

        Returns:
            Dictionary with processing statistics
        """
        logger.info(f"Processing emails from the last {days} days...")

        messages = self._get_emails_from_days(days)
        if not messages:
            return {"processed": 0, "stored": 0, "errors": 0}

        stats = {"processed": 0, "stored": 0, "errors": 0}
        total_messages = len(messages)

        logger.info(
            f"Starting to process {total_messages} emails chronologically (oldest first)"
        )

        for i, message in enumerate(messages, 1):
            message_id = message["id"]

            # Progress logging
            if i % 10 == 0 or i == total_messages:
                logger.info(
                    f"Processing email {i}/{total_messages} ({(i / total_messages) * 100:.1f}%)"
                )

            # Skip if already processed (check MongoDB)
            if self._check_email_processed(message_id):
                logger.debug(f"Skipping already processed email {message_id}")
                continue

            try:
                # Get email content
                email_content = self._get_email_content(message_id)
                if not email_content:
                    stats["errors"] += 1
                    logger.warning(f"Could not get content for email {message_id}")
                    continue

                # Classify the email
                is_job_application, confidence = self._classify_email(email_content)

                # Prepare classification result
                classification_result = {
                    "is_job_application": is_job_application,
                    "confidence_score": confidence,
                    "classification_threshold": confidence_threshold,
                    "classified_at": datetime.now().isoformat(),
                }

                # Store in MongoDB
                if self._store_email_in_mongodb(email_content, classification_result):
                    stats["stored"] += 1
                    logger.info(
                        f"Stored email {i}/{total_messages}: Subject: '{email_content['subject'][:50]}...' "
                        f"Classification: {is_job_application} (confidence: {confidence:.3f})"
                    )
                else:
                    stats["errors"] += 1
                    logger.error(f"Failed to store email {message_id} in MongoDB")

                stats["processed"] += 1

            except Exception as e:
                logger.error(f"Error processing email {message_id}: {e}")
                stats["errors"] += 1

        logger.info(f"Processing complete for last {days} days. Stats: {stats}")
        return stats

    def process_new_emails(self, confidence_threshold: float = 0.5) -> Dict:
        """
        Process new incoming emails and store them in MongoDB.

        Args:
            confidence_threshold: Minimum confidence score to classify as job application

        Returns:
            Dictionary with processing statistics
        """
        logger.info("Processing new incoming emails...")

        messages = self._get_new_emails()
        if not messages:
            return {"processed": 0, "stored": 0, "errors": 0}

        stats = {"processed": 0, "stored": 0, "errors": 0}

        for message in messages:
            message_id = message["id"]

            try:
                # Get email content
                email_content = self._get_email_content(message_id)
                if not email_content:
                    stats["errors"] += 1
                    continue

                # Classify the email
                is_job_application, confidence = self._classify_email(email_content)

                # Prepare classification result
                classification_result = {
                    "is_job_application": is_job_application,
                    "confidence_score": confidence,
                    "classification_threshold": confidence_threshold,
                    "classified_at": datetime.now().isoformat(),
                }

                # Store in MongoDB
                if self._store_email_in_mongodb(email_content, classification_result):
                    stats["stored"] += 1
                    logger.info(
                        f"Stored new email: Subject: '{email_content['subject'][:50]}...' "
                        f"Classification: {is_job_application} (confidence: {confidence:.3f})"
                    )
                else:
                    stats["errors"] += 1

                stats["processed"] += 1

            except Exception as e:
                logger.error(f"Error processing email {message_id}: {e}")
                stats["errors"] += 1

        logger.info(f"New email processing complete. Stats: {stats}")
        return stats

    def start_monitoring(
        self,
        interval_seconds: int = 300,
        confidence_threshold: float = 0.5,
        initial_days: int = 1,
    ):
        """
        Start continuous monitoring of new emails.

        Args:
            interval_seconds: Interval between monitoring cycles (default: 5 minutes)
            confidence_threshold: Minimum confidence score to classify as job application
            initial_days: Number of days to process initially (default: 1 day)
        """
        logger.info(
            f"Starting email monitoring (interval: {interval_seconds}s, initial days: {initial_days})"
        )

        try:
            # First, process emails from the specified number of days
            logger.info(
                f"Starting initial processing of emails from last {initial_days} days..."
            )
            initial_stats = self.process_emails_from_days(
                initial_days, confidence_threshold
            )
            logger.info(f"Initial processing complete: {initial_stats}")

            # Then start continuous monitoring
            while True:
                logger.info("Starting monitoring cycle...")

                stats = self.process_new_emails(confidence_threshold)

                if stats["processed"] > 0:
                    logger.info(
                        f"Cycle complete: {stats['processed']} processed, "
                        f"{stats['stored']} stored, {stats['errors']} errors"
                    )
                else:
                    logger.info("No new emails to process")

                # Wait before next cycle
                logger.info(f"Waiting {interval_seconds} seconds before next cycle...")
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("Monitoring stopped by user")
        except Exception as e:
            logger.error(f"Error in monitoring loop: {e}")
            raise

    def get_processing_stats(self) -> Dict:
        """Get current processing statistics from MongoDB."""
        base_stats = {"model_path": self.model_path, "mongodb_collection": "raw_entry"}

        # Add MongoDB collection stats
        try:
            # Get stats from the raw_entry collection
            from core.db.mongo import connection

            db = connection.get_database()
            raw_entry_collection = db.raw_entry

            collection_stats = {
                "total_emails_stored": raw_entry_collection.count_documents({}),
                "potential_job_applications_count": raw_entry_collection.count_documents(
                    {"label": {"$regex": "^potential job application"}}
                ),
                "potential_negative_count": raw_entry_collection.count_documents(
                    {"label": {"$regex": "^potential negative"}}
                ),
            }
            base_stats.update(collection_stats)
        except Exception as e:
            logger.error(f"Error getting MongoDB stats: {e}")
            base_stats["mongodb_stats_error"] = str(e)

        return base_stats

    def get_email_by_id(self, email_id: str) -> Optional[Dict]:
        """Retrieve a specific email from MongoDB by Gmail ID."""
        try:
            email = RawEntry.find(message_id=email_id)
            if email:
                return email.model_dump()
            return None
        except Exception as e:
            logger.error(f"Error retrieving email {email_id}: {e}")
            return None

    def search_emails(self, query: Dict, limit: int = 100) -> List[Dict]:
        """Search emails in MongoDB with custom query."""
        try:
            from core.db.mongo import connection

            db = connection.get_database()
            raw_entry_collection = db.raw_entry

            cursor = raw_entry_collection.find(query).limit(limit)
            emails = list(cursor)
            return emails
        except Exception as e:
            logger.error(f"Error searching emails: {e}")
            return []
