from typing import Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from core.db.application import ProcessedEntry, RawEntry
from process.config import settings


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
