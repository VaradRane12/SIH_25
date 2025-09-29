import os
import base64
import google.generativeai as genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import re # Import the regular expression library

# --- CONFIGURATION ---
# 1. Add your Gemini API Key here
GEMINI_API_KEY = "AIzaSyAZ0IWwAPJJQAZ9z4_lsHzDU39DRdTOJtw"

# 2. Gmail API scopes (should not be changed)
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

# 3. Configure the generative model --- THIS LINE IS NOW CORRECTED ---
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-1.0-pro') # Using a stable, versioned model


def get_gmail_service():
    """Authenticates with Google and returns the Gmail API service object."""
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)

def get_full_email_body(msg_payload):
    """
    A more robust function to extract the text body from an email.
    It prefers plain text but will fall back to stripping HTML.
    """
    body = ""
    
    def decode_part(part):
        """Decodes a single email part."""
        data = part['body'].get('data', '')
        return base64.urlsafe_b64decode(data.encode('ASCII')).decode('utf-8')

    if 'parts' in msg_payload:
        # First, try to find a 'text/plain' part
        for part in msg_payload['parts']:
            if part['mimeType'] == 'text/plain':
                body += decode_part(part)
        # If no plain text found, fall back to 'text/html'
        if not body:
            for part in msg_payload['parts']:
                if part['mimeType'] == 'text/html':
                    html_content = decode_part(part)
                    # Strip HTML tags with regex
                    body += re.sub('<[^<]+?>', '', html_content)
    elif 'body' in msg_payload and msg_payload['body'].get('size', 0) > 0:
         body = decode_part(msg_payload)

    return body.strip()

def analyze_email_with_gemini(content):
    """
    Sends email content to Gemini for analysis and extracts structured data.
    """
    if not content:
        return "Not an event or announcement (Email body was empty)."

    prompt = f"""
    Analyze the following email content and determine if it is a recruitment drive, pre-placement talk, or something else.
    If it is a recruitment or pre-placement event, extract the following information:
    1. Event Type: (e.g., "Recruitment Drive", "Pre-placement Talk", "Webinar")
    2. Company Name: (The company conducting the event)
    3. Session Date & Time: (The full date and time of the event)
    4. Application/Registration Deadline: (The last date to apply or register)

    If any information is not found, state "Not specified". If the email is not an event announcement, respond with "Not an event or announcement."

    Here is the email content:
    ---
    {content}
    ---
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Could not analyze with Gemini: {e}"

def main():
    """Main function to fetch, process, and analyze emails."""
    if GEMINI_API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        print("🛑 ERROR: Please paste your Gemini API Key into the script on line 16.")
        return

    try:
        service = get_gmail_service()
        print("✅ Successfully connected to Gmail API.")

        query = 'from:srawandale@gmail.com'
        print(f"\n🔍 Searching for emails with query: '{query}'...")
        
        result = service.users().messages().list(userId='me', q=query, maxResults=5).execute()
        messages = result.get('messages', [])

        if not messages:
            print("No messages found from this sender.")
            return

        print(f"Found {len(messages)} matching emails. Analyzing content...")
        
        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
            
            headers = msg_data['payload']['headers']
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
            
            email_body = get_full_email_body(msg_data['payload'])

            print("\n" + "="*50)
            print(f"Subject: {subject}")
            print("-" * 20)

            analysis_result = analyze_email_with_gemini(email_body)
            print("Gemini Analysis:")
            print(analysis_result)
            print("="*50 + "\n")

    except HttpError as error:
        print(f'An error occurred with Gmail API: {error}')
    except FileNotFoundError:
        print("ERROR: credentials.json not found. Please follow setup instructions.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == '__main__':
    main()