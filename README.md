AI-Powered Gmail Event Extractor API
====================================

This project provides a FastAPI endpoint that scans a user's Gmail account for emails from a specific sender. It uses a locally-running LLM via Ollama to analyze the content of these emails and extract details about scheduled events, such as the time and location.

Features
--------

*   Securely authenticates with your Gmail account using OAuth2.
    
*   Connects to a local LLM (like Mistral or Llama2) via Ollama for private, free analysis.
    
*   Provides a simple API endpoint to trigger the scan.
    
*   Returns a structured JSON response with extracted event details.
    

Prerequisites
-------------

Before you begin, ensure you have the following installed:

*   **Python 3.8+**
    
*   **Ollama**: Download and install from the [official Ollama website](https://ollama.com/).
    

Setup Instructions
------------------

Follow these steps to configure and run the application.

### Step 1: Configure the Google Cloud & Gmail API

You need to get a credentials.json file from Google to allow the script to access your emails securely.

1.  **Go to the Google Cloud Console**: [console.cloud.google.com](https://console.cloud.google.com/).
    
2.  **Create a New Project**: If you don't have one already, create a new project (e.g., "Gmail API Project").
    
3.  **Enable the Gmail API**: In the search bar at the top, search for "Gmail API" and enable it for your project.
    
4.  **Configure Consent Screen**:
    
    *   Go to "APIs & Services" -> "OAuth consent screen".
        
    *   Choose **External** for the User Type and click **Create**.
        
    *   Fill in the required fields: App name (e.g., "Gmail Analyzer"), User support email (your email), and Developer contact information (your email). Click **Save and Continue** through the rest of the steps.
        
    *   Finally, click **Publish App** to put it in production mode to avoid session timeouts (this is fine for personal use).
        
5.  **Create Credentials**:
    
    *   Go to "APIs & Services" -> "Credentials".
        
    *   Click **\+ CREATE CREDENTIALS** and select **OAuth client ID**.
        
    *   For the **Application type**, select **Desktop app**.
        
    *   Give it a name (e.g., "Gmail Script Credentials") and click **Create**.
        
6.  **Download Credentials File**: A window will pop up. Click **DOWNLOAD JSON**. Rename the downloaded file to **credentials.json** and place it in your project folder.
    

### Step 2: Set Up Ollama

The script needs a local language model to be running in the background.

1.  Bashollama run mistralThe first time you run this, it will download the model (this may take some time).
    
2.  **Keep it Running**: Once the model is running, you can leave that terminal window open. The API server will connect to it.
    

### Step 3: Configure the Python Project

1.  **Create Project Folder**: Create a folder for your project and place the credentials.json file inside it.
    
2.  Bash# Create the environmentpython -m venv venv# Activate the environment# On Windows:.\\venv\\Scripts\\activate# On macOS/Linux:source venv/bin/activate
    
3.  fastapiuvicorn\[standard\]google-api-python-clientgoogle-auth-oauthliblangchain-communityNow, install these libraries by running:Bashpip install -r requirements.txt
    

Running the API
---------------

1.  **Start Ollama**: Make sure your ollama run mistral command is active in a separate terminal.
    
2.  Bashuvicorn main\_api:app --reload
    
3.  **First-Time Authentication**: The very first time you run this, the script will print a URL in your terminal. You must copy this URL, paste it into your browser, and complete the Google sign-in flow to grant permission. This will create a token.json file in your folder, so you won't have to do this again.
    

API Usage
---------

Once the server is running, you can call the API from your browser or any API client.

*   **Endpoint**: GET /analyze-emails/
    

#### Example Request:

Open your browser and navigate to the following URL to analyze emails from the specified sender.

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   http://127.0.0.1:8000/analyze-emails/?sender_email=srawandale@gmail.com   `

You can also change the model by adding the model\_name parameter:

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   http://127.0.0.1:8000/analyze-emails/?sender_email=srawandale@gmail.com&model_name=llama2   `

#### Example Success Response:

The API will return a JSON array containing the details of any events it found.

JSON

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   [    {      "subject": "REMINDER: Webinar Link : Great Opportunity for the internship...",      "event_time": "27th September 2025 (Today) at 11.15 AM",      "event_location": "Online/Virtual"    }  ]   `