import os
import io
import subprocess
import base64
import magic
from flask import jsonify
from datetime import datetime
from functools import wraps
from flask import session, redirect, url_for, current_app
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from google.cloud import speech
from sarvamai import SarvamAI

import re 



# --- Setup GCP Credentials and Environment ---
# Load environment variables from .env file
load_dotenv()

# Set Google Cloud credentials from the environment variable
gcp_credentials_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
if gcp_credentials_path and os.path.exists(gcp_credentials_path):
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = gcp_credentials_path
    print(f"INFO: GCP Credentials loaded from: {gcp_credentials_path}")
else:
    print("WARNING: GOOGLE_APPLICATION_CREDENTIALS path not found or not set in .env file.")
# ---------------------------------------------

def _chunk_text(text: str, max_length: int = 1000) -> list[str]:
    """
    Splits a given text into chunks of a specified maximum length,
    attempting to break at word boundaries if possible.

    Args:
        text: The input string to be chunked.
        max_length: The maximum length of each chunk.

    Returns:
        A list of text chunks.
    """
    chunks = []
    current_text = text
    while len(current_text) > max_length:
        # Find the last space within the max_length to avoid breaking words
        split_index = current_text.rfind(' ', 0, max_length)
        if split_index == -1: # No space found, force split at max_length
            split_index = max_length
        
        chunk = current_text[:split_index].strip()
        if chunk: # Add chunk if not empty after stripping
            chunks.append(chunk)
        current_text = current_text[split_index:].lstrip() # Remove leading spaces from next chunk

    if current_text.strip(): # Add any remaining text as the last chunk
        chunks.append(current_text.strip())
    
    return chunks

# --- Placeholder functions from original context ---
# (These are required for the API blueprint to work)

def require_login(f):
    """Decorator to ensure a user is logged in."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            # For an API, returning a 401 is standard
            return jsonify({'error': 'Authentication required'}), 401
        return f(*args, **kwargs)
    return decorated_function

ALLOWED_EXTENSIONS = {'mp3', 'wav', 'm4a', 'ogg', 'flac', 'webm'}

def allowed_file(filename):
    """Checks if a file has an allowed audio extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_secure_filename(session_id, extension):
    """Generates a secure, unique filename for an uploaded file."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    safe_extension = secure_filename(extension)
    return f"{session_id}_{timestamp}.{safe_extension}"

def save_uploaded_file(file_data, filename):
    """Saves file data to the configured upload folder."""
    upload_folder = current_app.config.get('UPLOAD_FOLDER', 'uploads')
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)
    file_path = os.path.join(upload_folder, filename)
    with open(file_path, 'wb') as f:
        f.write(file_data)
    return file_path

def translate_to_english(text, source_language='ml'):
    """
    Translate text to English using Google Translate API.
    """
    try:
        from google.cloud import translate_v2 as translate
        translate_client = translate.Client()
        result = translate_client.translate(text, target_language='en', source_language=source_language)
        print(f"[TRANSLATE] {source_language} to English: {result['translatedText']}")
        return result['translatedText']
    except Exception as e:
        print(f"[TRANSLATE ERROR]: {e}")
        return text

def get_response_message(user_message, language):
    """Generate a chat response. If user_message is Malayalam, translate to English first."""
    # Detect Malayalam (simple check: Unicode range)
    def is_malayalam(text):
        return any('\u0d00' <= c <= '\u0d7f' for c in text)

    if language == 'malayalam' or is_malayalam(user_message):
        user_message_en = translate_to_english(user_message, source_language='ml')
        print(f"[USER TEXT] Malayalam detected. Translated to English: {user_message_en}")
        user_message = user_message_en
        language = 'english'
    return f"This is a placeholder response in {language} to: '{user_message}'"

def format_timestamp():
    """Returns the current time as an ISO-formatted string."""
    return datetime.now().isoformat()

def process_base64_audio(base64_string):
    """Decodes a base64 audio string and determines its file extension."""
    if ',' in base64_string:
        header, encoded = base64_string.split(',', 1)
    else:
        encoded = base64_string

    audio_bytes = base64.b64decode(encoded)
    
    # Use python-magic to detect the MIME type and get an extension
    mime_type = magic.from_buffer(audio_bytes, mime=True)
    ext = 'bin' # default extension
    if mime_type == 'audio/mpeg': ext = 'mp3'
    elif mime_type in ['audio/wav', 'audio/x-wav']: ext = 'wav'
    elif mime_type == 'audio/ogg': ext = 'ogg'
    elif mime_type == 'audio/mp4': ext = 'm4a'
    elif mime_type == 'audio/webm': ext = 'webm'
    
    return audio_bytes, ext

def validate_audio_data(audio_data):
    """(Unused in API) Validates if a string is valid base64."""
    try:
        if ',' in audio_data:
            audio_data = audio_data.split(',')[1]
        base64.b64decode(audio_data)
        return True
    except (TypeError, ValueError):
        return False

# --- NEW GCP TRANSCRIPTION FUNCTION ---
# In utils.py, update the transcribe_audio function:

def transcribe_audio(file_path, language='ml-IN'):
    """
    Enhanced transcription with improved English accuracy for domain terms
    """
    if not os.path.exists(file_path):
        print(f"[TRANSCRIBE ERROR]: File not found: {file_path}")
        return ""
    
    flac_path = None
    
    try:
        # Get credentials
        creds_env = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'speech-creds.json')
        creds_path = os.path.abspath(creds_env) if os.path.isabs(creds_env) else os.path.join(os.getcwd(), creds_env)
        
        if not os.path.exists(creds_path):
            print(f"[TRANSCRIBE ERROR]: Credentials not found at {creds_path}")
            return ""
        
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = creds_path
        print(f"[TRANSCRIBE] Using credentials: {creds_path}")
        
        # Convert to FLAC with optimal settings
        flac_path = file_path.rsplit('.', 1)[0] + '.flac'
        
        command = [
            'ffmpeg', '-y', '-i', file_path,
            '-ac', '1',  # Mono
            '-ar', '16000',  # 16kHz
            '-af', 'highpass=f=200,lowpass=f=3000,loudnorm',  # Enhanced filters
            flac_path
        ]
        
        subprocess.run(command, capture_output=True, text=True, check=True)
        
        if not os.path.exists(flac_path) or os.path.getsize(flac_path) < 1000:
            print(f"[TRANSCRIBE ERROR]: Invalid FLAC file")
            return ""
        
        print(f"[TRANSCRIBE] FLAC created: {os.path.getsize(flac_path)} bytes")
        
        # Initialize Speech client
        from google.oauth2 import service_account
        credentials = service_account.Credentials.from_service_account_file(creds_path)
        client = speech.SpeechClient(credentials=credentials)
        
        # Read audio
        with io.open(flac_path, "rb") as audio_file:
            content = audio_file.read()
        
        # ENHANCED: Better phrase hints for both languages
        # Phrases are case-sensitive and should match expected pronunciation
        enhanced_phrases = [
            # ===== PANCHAYAT TERMS (HIGH PRIORITY) =====
            # Primary spellings
            "Panchayat", "panchayat", "Panchayath", "panchayath",
            "Gram Panchayat", "gram panchayat", "Grama Panchayat",
            "Block Panchayat", "block panchayat",
            "District Panchayat", "district panchayat",
            "Panchayat Raj", "panchayat raj",
            "Panchayat Secretary", "panchayat secretary",
            "Panchayat President", "panchayat president",
            "Panchayat member", "panchayat member",
            "Panchayat office", "panchayat office",
            "Panchayat meeting", "panchayat meeting",
            
            # Common variations/misspellings to correct
            "Panchayet", "Panchayat",  # Map common mishearing
            "Punchayt", "Panchayat",
            "Panchayath", "Panchayat",
            
            # ===== GOVERNMENT SERVICES =====
            "birth certificate", "death certificate", "caste certificate",
            "income certificate", "domicile certificate", "residence certificate",
            "certificate", "certificates", "apply certificate",
            "ration card", "Aadhar card", "Aadhaar card",
            "voter ID", "voter identification",
            
            # ===== GOVERNMENT TERMS =====
            "government", "Government of Kerala", "Kerala government",
            "local self government", "local government",
            "municipality", "municipal council", "municipal corporation",
            "district", "tehsil", "taluk", "village",
            "ward", "ward member", "ward councillor",
            
            # ===== APPLICATION TERMS =====
            "application", "apply", "apply for", "how to apply",
            "application form", "application process",
            "submit", "submission", "documents required",
            "eligibility", "eligible", "requirements",
            
            # ===== COMMON ACTIONS =====
            "register", "registration", "enroll", "enrollment",
            "verify", "verification", "approve", "approval",
            "renew", "renewal", "update", "correction",
            "complaint", "grievance", "petition",
            
            # ===== KERALA-SPECIFIC =====
            "Kerala", "Kerala government", "Kerala Panchayat",
            "Kochi", "Thiruvananthapuram", "Kozhikode",
            
            # ===== MALAYALAM TERMS (for mixed speech) =====
            "à´ªÃ ÂµÃ Â´Å¡Ã Â´Â¾Ã Â´Â¯Ã Â´Â¤Ã ÂµÃ Â´Â¤Ã Âµ", "Ã Â´â€","Ã ÂµÃ Â´Â°Ã Â´Â¾Ã Â´Â®Ã Â´ÂªÃ Â´Å¾Ã ÂµÃ Â´Å¡Ã Â´Â¾Ã Â´Â¯Ã Â´Â¤Ã ÂµÃ Â´Â¤Ã Âµ", "Ã Â´Â¸Ã ÂµÂ¼Ã Â´â€¢Ã ÂµÃ Â´â€¢Ã Â´Â¾Ã ÂµÂ¼",
            "Ã Â´â€¦Ã Â´Â¨Ã ÂµÃ Â´Â®Ã Â´Â¤Ã Â´Â¿", "Ã Â´ÂªÃ ÂµÃ Â´Â°Ã Â´Â®Ã Â´Â¾Ã Â´Â£Ã Â´â€š", "Ã Â´Â¸Ã Âµâ€¡Ã Â´ÂµÃ Â´Â¨Ã Â´â€š",
            "à´¨à´®à´¸Ã ÂµÃ Â´â€¢Ã Â´Â¾Ã Â´Â°Ã Â´â€š", "Ã Â´Å½Ã Â´â„¢Ã ÂµÃ Â´â„¢Ã Â´Â¨Ã Âµâ€ ", "Ã Â´Å½Ã Â´Â¨Ã ÂµÃ Â´Â¤Ã Â´Â¾Ã Â´Â£Ã Âµ",
        ]
        
        # Try both languages with appropriate weights
        configs_to_try = [
            {
                'primary': 'en-US',
                'alternatives': ['en-IN', 'ml-IN'],
                'name': 'English-primary',
                'weight': 1.0 if language.startswith('en') else 0.7,
                'boost': 25.0  # Higher boost for English domain terms
            },
            {
                'primary': 'ml-IN',
                'alternatives': ['en-IN', 'en-US'],
                'name': 'Malayalam-primary',
                'weight': 1.0 if language == 'ml-IN' else 0.7,
                'boost': 20.0
            },
            {
                'primary': 'en-IN',
                'alternatives': ['en-US', 'ml-IN'],
                'name': 'English-India',
                'weight': 0.9 if language.startswith('en') else 0.6,
                'boost': 25.0  # High boost for Indian English
            }
        ]
        
        # Sort by weight (preferred language first)
        configs_to_try.sort(key=lambda x: x['weight'], reverse=True)
        
        best_transcript = ""
        best_confidence = 0.0
        best_lang = language
        
        for config_set in configs_to_try:
            try:
                print(f"[TRANSCRIBE] Trying {config_set['name']} (weight: {config_set['weight']})...")
                
                audio_obj = speech.RecognitionAudio(content=content)
                
                # Create speech context with enhanced phrases
                speech_context = speech.SpeechContext(
                    phrases=enhanced_phrases,
                    boost=config_set['boost']  # Use config-specific boost
                )
                
                config = speech.RecognitionConfig(
                    encoding=speech.RecognitionConfig.AudioEncoding.FLAC,
                    sample_rate_hertz=16000,
                    language_code=config_set['primary'],
                    alternative_language_codes=config_set['alternatives'],
                    enable_automatic_punctuation=True,
                    enable_word_confidence=True,
                    model='default',
                    use_enhanced=True,
                    speech_contexts=[speech_context],
                    # NEW: Enable word-level timestamps for better accuracy
                    enable_word_time_offsets=True,
                    # NEW: Get multiple alternatives
                    max_alternatives=3
                )
                
                response = client.recognize(config=config, audio=audio_obj)
                
                if response.results:
                    for result in response.results:
                        # Check all alternatives
                        for alternative in result.alternatives:
                            transcript = alternative.transcript.strip()
                            confidence = alternative.confidence
                            
                            # Apply corrections for common mishearings
                            transcript = apply_domain_corrections(transcript)
                            
                            # Apply weight bonus
                            weighted_confidence = confidence * config_set['weight']
                            
                            # Bonus for containing domain terms
                            domain_bonus = calculate_domain_term_bonus(transcript)
                            final_confidence = weighted_confidence + domain_bonus
                            
                            print(f"[TRANSCRIBE] Got: '{transcript[:50]}...'")
                            print(f"[TRANSCRIBE] Raw: {confidence:.3f}, Weighted: {weighted_confidence:.3f}, Final: {final_confidence:.3f}")
                            
                            if final_confidence > best_confidence and len(transcript) > 2:
                                best_confidence = final_confidence
                                best_transcript = transcript
                                best_lang = config_set['primary']
                                print(f"[TRANSCRIBE] ✅ New best result!")
                
                # If we got very high confidence (>0.9), stop trying
                if best_confidence > 0.9:
                    print(f"[TRANSCRIBE] Very high confidence achieved, stopping")
                    break
                    
            except Exception as e:
                print(f"[TRANSCRIBE] {config_set['name']} failed: {e}")
                continue
        
        if best_transcript:
            print(f"[TRANSCRIBE SUCCESS] Final: '{best_transcript}'")
            print(f"[TRANSCRIBE SUCCESS] Confidence: {best_confidence:.3f}")
            print(f"[TRANSCRIBE SUCCESS] Language: {best_lang}")
            return best_transcript
        else:
            print(f"[TRANSCRIBE WARNING]: No valid transcript found")
            return ""
        
    except subprocess.CalledProcessError as e:
        print(f"[TRANSCRIBE ERROR]: FFMPEG failed: {e}")
        return ""
    except Exception as e:
        print(f"[TRANSCRIBE ERROR]: {e}")
        import traceback
        traceback.print_exc()
        return ""
    finally:
        if flac_path and os.path.exists(flac_path):
            try:
                os.remove(flac_path)
                print(f"[TRANSCRIBE] Cleaned up FLAC")
            except Exception as e:
                print(f"[TRANSCRIBE WARNING]: Cleanup failed: {e}")


def apply_domain_corrections(transcript):
    """
    Apply corrections for commonly misheard domain-specific terms
    """
    corrections = {
        # Common mishearings of "Panchayat"
        r'\bPunjab\b': 'Panchayat',
        r'\bPunjabi\b': 'Panchayat',
        r'\bPanchayet\b': 'Panchayat',
        r'\bPunchayt\b': 'Panchayat',
        r'\bPunchayat\b': 'Panchayat',
        r'\bPanchayath\b': 'Panchayat',
        r'\bPanchait\b': 'Panchayat',
        r'\bPunchaath\b': 'Panchayat',
        
        # Common mishearings of "certificate"
        r'\bcertificate\s+from\b': 'certificate from',
        r'\bcertificate\s+for\b': 'certificate for',
        
        # Fix common government terms
        r'\bGovt\b': 'Government',
        r'\bgram\s+punchayat\b': 'gram panchayat',
        r'\bblock\s+punchayat\b': 'block panchayat',
        
        # Fix "Aadhar" variations
        r'\bAdhar\b': 'Aadhar',
        r'\bAdhaar\b': 'Aadhar',
        r'\bAadhaar\b': 'Aadhar',
    }
    
    corrected = transcript
    for pattern, replacement in corrections.items():
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    
    return corrected


def calculate_domain_term_bonus(transcript):
    """
    Calculate confidence bonus based on presence of domain-specific terms
    """
    domain_terms = [
        'panchayat', 'certificate', 'government', 'application',
        'apply', 'gram', 'block', 'district', 'municipality',
        'birth', 'death', 'caste', 'income', 'domicile', 'residence',
        'ration', 'aadhar', 'voter', 'kerala'
    ]
    
    transcript_lower = transcript.lower()
    matches = sum(1 for term in domain_terms if term in transcript_lower)
    
    # Give 0.05 bonus per domain term, max 0.15
    bonus = min(matches * 0.05, 0.15)
    
    if bonus > 0:
        print(f"[DOMAIN BONUS] +{bonus:.3f} for {matches} domain terms")
    
    return bonus


import re

def detect_input_language(text: str) -> str:
    """
    Detect if input text is Malayalam or English
    
    Returns:
        'malayalam' if Malayalam detected, 'english' otherwise
    """
    # Malayalam Unicode range: U+0D00 to U+0D7F
    malayalam_pattern = r'[\u0D00-\u0D7F]'
    
    # Count Malayalam and English characters
    malayalam_chars = len(re.findall(malayalam_pattern, text))
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    
    # If more than 20% of characters are Malayalam, consider it Malayalam
    total_chars = malayalam_chars + english_chars
    if total_chars > 0:
        malayalam_ratio = malayalam_chars / total_chars
        if malayalam_ratio > 0.2:
            return 'malayalam'
    
    return 'english'



def translate_malayalam_to_english(malayalam_text: str) -> str | None:
    """
    Translates Malayalam text to English using the Sarvam AI Text Translation API.

    The Sarvam AI API key is loaded from a .env file (SARVAM_API_KEY).

    Args:
        malayalam_text: The input text in Malayalam to be translated.

    Returns:
        The translated text in English as a string, or None if an error occurs.
    """
    # Load environment variables from .env file
    load_dotenv()

    # Get the Sarvam AI API key from environment variables
    sarvam_api_key = os.getenv("SARVAM_API_KEY")

    if not sarvam_api_key:
        print("Error: SARVAM_API_KEY not found in .env file or environment variables.")
        return None

    if not malayalam_text.strip():
        print("Warning: Input Malayalam text is empty. Returning empty string.")
        return ""

    try:
        # Initialize the SarvamAI client with your API key
        client = SarvamAI(api_subscription_key=sarvam_api_key)

        # Call the text translation API
        # source_language_code="ml-IN" for Malayalam (India)
        # target_language_code="en-IN" for English (India)
        # You can specify a 'model' here if you have a preference, e.g., model="sarvam-translate:v1"
        response = client.text.translate(
            input=malayalam_text,
            source_language_code="ml-IN",
            target_language_code="en-IN",
            # model="sarvam-translate:v1" # Uncomment if you want to specify a model
        )
        # The translated text is typically in a 'translatedText' attribute of the response object.
        # Refer to Sarvam AI's documentation for the exact response structure if this doesn't work.
        if hasattr(response, 'translated_text'):
            return response.translated_text
        else:
            print(f"Error: Unexpected response structure from Sarvam AI API. Response: {response}")
            return None

    except Exception as e:
        print(f"An error occurred during translation: {e}")
        return None

def translate_english_to_malayalam(english_text: str) -> str | None:
    """
    Translates English text to Malayalam using the Sarvam AI Text Translation API.

    The Sarvam AI API key is loaded from a .env file (SARVAM_API_KEY).
    This function handles input texts longer than the API's character limit
    by chunking them and reassembling the translation.

    Args:
        english_text: The input text in English to be translated.

    Returns:
        The translated text in Malayalam as a string, or None if an error occurs.
    """
    # Load environment variables from .env file
    load_dotenv()

    # Get the Sarvam AI API key from environment variables
    sarvam_api_key = os.getenv("SARVAM_API_KEY")

    if not sarvam_api_key:
        print("Error: SARVAM_API_KEY not found in .env file or environment variables.")
        return None

    if not english_text.strip():
        print("Warning: Input English text is empty. Returning empty string.")
        return ""

    try:
        # Initialize the SarvamAI client with your API key
        client = SarvamAI(api_subscription_key=sarvam_api_key)

        # The Sarvam AI 'mayura:v1' model has a 1000 character limit.
        # 'sarvam-translate:v1' supports up to 2000 characters.
        # We'll use 1000 as a safe default for chunking.
        MAX_CHAR_LIMIT = 1000
        text_chunks = _chunk_text(english_text, MAX_CHAR_LIMIT)
        
        translated_chunks = []
        for i, chunk in enumerate(text_chunks):
            print(f"Translating English chunk {i+1}/{len(text_chunks)} (length: {len(chunk)})...")
            response = client.text.translate(
                input=chunk,
                source_language_code="en-IN",
                target_language_code="ml-IN",
                # model="mayura:v1" # This model has a 1000 char limit.
                # model="sarvam-translate:v1" # This model supports up to 2000 chars and all 22 Indic languages.
                # If no model is specified, a default might be used, which could be mayura:v1.
                # Consider explicitly setting 'model' if you have specific requirements or encounter issues.
            )

            if hasattr(response, 'translated_text'):
                translated_chunks.append(response.translated_text)
            else:
                print(f"Error: Unexpected response structure from Sarvam AI API for chunk {i+1}. Response: {response}")
                return None
        
        return " ".join(translated_chunks) # Join translated chunks with a space

    except Exception as e:
        print(f"An error occurred during translation: {e}")
        return None
