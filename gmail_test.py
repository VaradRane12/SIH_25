import os
import base64
import re
import json

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama  # <-- NEW IMPORT

# --- LangChain Prompt (No changes needed) ---
email_analysis_template = PromptTemplate(
    input_variables=["email_content"],
    template="""
    Analyze the following email content to find the specific time and location of a scheduled event (like a webinar, test, or talk).

    Your response MUST be a single, valid JSON object.
    - If you find the event details, respond with a JSON object containing two keys: "event_time" and "event_location".
    - If the email is not an event announcement or if details are missing, respond with a JSON object where both keys have the value "Not specified".

    Example of a valid response:
    {{"event_time": "27th September 2025 at 11:15 AM", "event_location": "Online/Virtual"}}

    Do not add any text before or after the JSON object.

    Here is the email content:
    ---
    {email_content}
    ---
    """
)

# --- Helper Functions (No changes needed) ---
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

# --- Main Execution Logic ---
def main():
    sender_to_search = "srawandale@gmail.com"

    try:
        # --- NEW: Initialize the local Ollama model ---
        # Make sure you have run 'ollama run mistral' in your terminal first.
        # You can change "mistral" to "llama2" if you have that model.
        llm = Ollama(model="mistral")
        print("✅ Connected to local Ollama model.")

        service = get_gmail_service()
        print(f"✅ Authenticated with Gmail. Searching for emails from: {sender_to_search}")

        query = f'from:{sender_to_search}'
        result = service.users().messages().list(userId='me', q=query, maxResults=5).execute()
        messages = result.get('messages', [])

        if not messages:
            print("\nNo messages found from this sender.")
            return

        print(f"\nFound {len(messages)} emails. Analyzing now...")
        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
            subject = next((h['value'] for h in msg_data['payload']['headers'] if h['name'] == 'Subject'), 'No Subject')
            email_body = get_full_email_body(msg_data['payload'])
            
            print("\n" + "="*50)
            print(f"📧 Subject: {subject}")
            print("-" * 20)

            if email_body:
                formatted_prompt = email_analysis_template.format(email_content=email_body)
                # The response from Ollama is a direct string
                response_text = llm.invoke(formatted_prompt)
                
                try:
                    # Attempt to parse the JSON response from the model
                    details = json.loads(response_text)
                    event_time = details.get("event_time", "Not specified")
                    event_location = details.get("event_location", "Not specified")
                    if event_time != "Not specified":
                        print(f"🕒 Event Time: {event_time}")
                        print(f"📍 Event Location: {event_location}")
                    else:
                        print("ℹ️ Local LLM Analysis: This email does not seem to contain a specific event.")
                except json.JSONDecodeError:
                    # If the model doesn't return perfect JSON, just print its raw response
                    print("ℹ️ Local LLM Analysis (Raw):")
                    print(response_text)
            else:
                print("⚠️ Could not extract a readable body from this email.")
        
        print("\n" + "="*50)
        print("\n✅ Analysis complete.")

    except HttpError as error:
        print(f'An error occurred with Gmail API: {error}')
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == '__main__':
    main()