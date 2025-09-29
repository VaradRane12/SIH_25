import os
import base64
import re
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama

# --- Configuration and Setup ---

# Initialize FastAPI app
app = FastAPI(
    title="Local Gmail Event Analyzer API",
    description="An API to analyze emails for placement event details using a local Ollama model."
)

# --- Pydantic Models for a structured API response ---

class EventDetails(BaseModel):
    subject: str = Field(..., description="The subject of the email.")
    event_time: str = Field(..., description="The extracted time and date of the event.")
    event_location: str = Field(..., description="The extracted location (e.g., Online/Virtual or a physical address).")

# --- LangChain Prompt for Specific Extraction ---

email_analysis_template = PromptTemplate(
    input_variables=["email_content"],
    template="""
    Analyze the following email content to find the specific time and location of a scheduled event (like a webinar, test, or talk).

    Your response MUST be a single, valid JSON object.
    - If you find the event details, respond with a JSON object containing two keys: "event_time" and "event_location".
    - If the email is not an event announcement or if the details are missing, respond with a JSON object where both keys have the value "Not specified".

    Example of a valid response:
    {{"event_time": "27th September 2025 at 11:15 AM", "event_location": "Online/Virtual"}}

    Do not add any text before or after the JSON object.

    Here is the email content:
    ---
    {email_content}
    ---
    """
)

# --- Helper Functions (Gmail Auth & Parsing) ---

def get_gmail_service():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', ['https://www.googleapis.com/auth/gmail.readonly'])
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', ['https://www.googleapis.com/auth/gmail.readonly'])
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)

def get_full_email_body(msg_payload):
    body = ""
    def decode_part(part):
        data = part['body'].get('data', '')
        return base64.urlsafe_b64decode(data.encode('ASCII')).decode('utf-8')

    if 'parts' in msg_payload:
        for part in msg_payload['parts']:
            if part['mimeType'] == 'text/plain': body += decode_part(part)
        if not body:
            for part in msg_payload['parts']:
                if part['mimeType'] == 'text/html': body += re.sub('<[^<]+?>', '', decode_part(part))
    elif 'body' in msg_payload and msg_payload['body'].get('size', 0) > 0:
         body = decode_part(msg_payload)
    return body.strip()

# --- API Endpoint ---

@app.get("/analyze-emails/", response_model=list[EventDetails])
async def analyze_emails_endpoint(sender_email: str, model_name: str = "mistral"):
    """
    Analyzes the 5 most recent emails from a specific sender to extract event details
    using a locally running Ollama model.
    """
    try:
        # Initialize the local Ollama model
        llm = Ollama(model=model_name)
        service = get_gmail_service()
        
        query = f'from:{sender_email}'
        result = service.users().messages().list(userId='me', q=query, maxResults=5).execute()
        messages = result.get('messages', [])

        if not messages:
            return []

        analysis_results = []
        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
            subject = next((h['value'] for h in msg_data['payload']['headers'] if h['name'] == 'Subject'), 'No Subject')
            email_body = get_full_email_body(msg_data['payload'])

            if email_body:
                formatted_prompt = email_analysis_template.format(email_content=email_body)
                response_text = llm.invoke(formatted_prompt)
                
                try:
                    details = json.loads(response_text)
                    if details.get("event_time") != "Not specified":
                        analysis_results.append(EventDetails(
                            subject=subject,
                            event_time=details.get("event_time", "Not specified"),
                            event_location=details.get("event_location", "Not specified")
                        ))
                except json.JSONDecodeError:
                    # Skip this email if the LLM response isn't valid JSON
                    continue

        return analysis_results

    except Exception as e:
        # Raise a proper HTTP exception if anything goes wrong
        raise HTTPException(status_code=500, detail=str(e))