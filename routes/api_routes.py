from flask import Blueprint, request, jsonify, session, current_app
from utils import (require_login, allowed_file, generate_secure_filename, 
                   save_uploaded_file, get_response_message, format_timestamp,
                   validate_audio_data, process_base64_audio, transcribe_audio,
                   translate_malayalam_to_english, translate_english_to_malayalam)
from RAG_engine import ask_kerala_panchayat
from models import SessionModel, ChatModel, AudioModel
import re
import base64
import os

api_bp = Blueprint('api', __name__)

def _apply_malayalam_formatting(english_response):
    """
    Parses a formatted English response and ensures all steps are
    formatted as a consistent numbered list in Malayalam without bolding.
    """
    malayalam_response_lines = []
    lines = english_response.split('\n')

    for line in lines:
        line = line.strip()
        if not line:
            malayalam_response_lines.append("")
            continue

        # Check for bolded step headings like **Step 1: Get an application**
        bold_step_match = re.search(r'^\*\*([Ss]tep)\s*(\d+):(.*)\*\*', line)
        if bold_step_match:
            number = bold_step_match.group(2)
            text_to_translate = bold_step_match.group(3).strip()
            translated_text = translate_english_to_malayalam(text_to_translate)
            malayalam_response_lines.append(f"{number}. {translated_text}")
            continue

        # Check for non-bolded numbered lists like 1. Get an application
        numbered_match = re.search(r'^(\d+)\.\s*(.*)', line)
        if numbered_match:
            number = numbered_match.group(1)
            text_to_translate = numbered_match.group(2).strip()
            translated_text = translate_english_to_malayalam(text_to_translate)
            malayalam_response_lines.append(f"{number}. {translated_text}")
            continue

        # Check for bullet points
        bullet_match = re.search(r'^-+\s*(.*)', line)
        if bullet_match:
            text_to_translate = bullet_match.group(1).strip()
            translated_text = translate_english_to_malayalam(text_to_translate)
            malayalam_response_lines.append(f"- {translated_text}")
            continue

        # If no specific formatting is found, just translate the line.
        translated_line = translate_english_to_malayalam(line)
        malayalam_response_lines.append(translated_line)

    return "\n".join(malayalam_response_lines)

# Replace the /api/chat endpoint in api_routes.py with this updated version

# Update the /api/chat endpoint in api_routes.py

@api_bp.route('/chat', methods=['POST'])
@require_login
def chat_api():
    """
    Enhanced chat API with auto-language detection
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    user_message = data.get('message', '').strip()
    
    # Get user's UI language preference from frontend
    ui_language = data.get('ui_language', 'english')
    
    if not user_message:
        return jsonify({'error': 'Message cannot be empty'}), 400

    print(f"[CHAT API] User message: {user_message}")
    print(f"[CHAT API] UI language preference: {ui_language}")

    session_id = session.get('session_id')
    user_id = session.get('user_id')

    # Update session activity
    SessionModel.update_session_activity(session_id)

    # ✅ NEW: Auto-detect language from query text
    # Check if message contains Malayalam characters
    malayalam_pattern = r'[\u0D00-\u0D7F]'
    has_malayalam = bool(re.search(malayalam_pattern, user_message))
    
    # If user is typing in Malayalam, override UI language
    if has_malayalam:
        detected_language = 'malayalam'
        print(f"[CHAT API] 🔍 Malayalam detected in query, using Malayalam for response")
    else:
        detected_language = ui_language
        print(f"[CHAT API] Using UI language: {ui_language}")
    
    # Use detected language for response
    response_language = detected_language
    
    print(f"[CHAT API] Final response language: {response_language}")

    # ✅ Pass the detected/preferred language to RAG engine
    rag_response = ask_kerala_panchayat(
        user_message, 
        num_sources=3,
        preferred_language=response_language
    )
    
    if rag_response is None or not rag_response.get('success'):
        error_msg = (
            'Please try rephrasing your question.' 
            if response_language == 'english' 
            else 'ദയവായി നിങ്ങളുടെ ചോദ്യം പുനഃക്രമീകരിക്കുക.'
        )
        return jsonify({
            'error': 'Failed to generate response',
            'message': error_msg
        }), 500

    response_message = rag_response['answer']
    detected_language = rag_response.get('language', 'unknown')
    num_sources = rag_response.get('num_sources', 0)

    print(f"[CHAT API] Response language: {detected_language}")
    print(f"[CHAT API] Response preview: {response_message[:100]}...")
    print(f"[CHAT API] Number of sources: {num_sources}")

    # CRITICAL: Validate response language purity
    if detected_language == 'ml':
        english_words = re.findall(r'\b[a-zA-Z]{3,}\b', response_message)
        allowed_terms = ['Act', 'Section', 'Rs']
        contamination = [w for w in english_words if w not in allowed_terms]
        
        if len(contamination) > 3:
            print(f"[CHAT API] ⚠️ Malayalam response contaminated with English: {contamination[:5]}")
    
    elif detected_language == 'en':
        malayalam_chars = re.findall(r'[\u0d00-\u0d7f]+', response_message)
        if malayalam_chars:
            print(f"[CHAT API] ⚠️ English response contaminated with Malayalam: {malayalam_chars[:3]}")

    # Build response
    response = {
        'message': response_message,
        'timestamp': format_timestamp(),
        'language': detected_language,
        'num_sources': num_sources,
        'ui_language': ui_language,
        'detected_query_language': 'malayalam' if has_malayalam else 'english'
    }
    
    if num_sources > 0 and rag_response.get('sources'):
        response['source_reference'] = ', '.join(rag_response['sources'][:3])
    else:
        response['source_reference'] = None

    # Save with detected language
    lang_for_db = 'malayalam' if detected_language == 'ml' else 'english'
    ChatModel.save_message(session_id, user_id, user_message, 'user', language=lang_for_db)
    ChatModel.save_message(session_id, user_id, response_message, 'assistant', language=lang_for_db)

    return jsonify(response)




# Update the upload_audio endpoint to use detected language more intelligently
@api_bp.route('/upload_audio', methods=['POST'])
@require_login
def upload_audio():
    """Enhanced audio upload with language preference"""
    session_id = session.get('session_id')
    user_id = session.get('user_id')
    
    SessionModel.update_session_activity(session_id)
    
    if request.is_json and 'audio_data' in request.json:
        audio_data = request.json.get('audio_data')
        browser_transcript = request.json.get('transcript', '')
        ui_language = request.json.get('ui_language', 'english')  # NEW
        
        print(f"[UPLOAD AUDIO] UI language: {ui_language}")
        print(f"[UPLOAD AUDIO] Browser transcript: '{browser_transcript[:100]}...'")
        
        try:
            # Decode and save audio
            if ',' in audio_data:
                header, encoded = audio_data.split(',', 1)
            else:
                encoded = audio_data
            
            audio_bytes = base64.b64decode(encoded)
            
            # Detect MIME and save
            import magic
            mime = magic.Magic(mime=True)
            mime_type = mime.from_buffer(audio_bytes)
            
            mime_to_ext = {
                'audio/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mpeg': 'mp3',
                'audio/mp4': 'm4a', 'audio/wav': 'wav', 'video/webm': 'webm'
            }
            ext = mime_to_ext.get(mime_type, 'webm')
            
            from datetime import datetime
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"audio_{session_id}_{timestamp}.{ext}"
            
            upload_folder = current_app.config.get('UPLOAD_FOLDER', 'uploads/audio')
            os.makedirs(upload_folder, exist_ok=True)
            file_path = os.path.join(upload_folder, filename)
            
            with open(file_path, 'wb') as f:
                f.write(audio_bytes)
            
            print(f"[UPLOAD AUDIO] Saved: {file_path}")
            
            # ENHANCED: Smart language detection
            detected_lang = detect_language_from_browser_transcript(browser_transcript)
            
            # Fallback to UI language if detection unclear
            if detected_lang == 'unknown':
                detected_lang = 'ml-IN' if ui_language == 'malayalam' else 'en-US'
            
            print(f"[UPLOAD AUDIO] Final detected language: {detected_lang}")
            
            # Server transcription if needed
            server_transcription = None
            final_transcript = browser_transcript
            
            if not browser_transcript:
                try:
                    server_transcription = transcribe_audio(file_path, language=detected_lang)
                    if server_transcription:
                        final_transcript = server_transcription
                        print(f"[UPLOAD AUDIO] ✅ Server transcription used")
                except Exception as e:
                    print(f"[UPLOAD AUDIO] Server transcription failed: {e}")
            
            # Log interaction
            audio_log_id = AudioModel.log_audio_interaction(
                session_id=session_id,
                user_id=user_id,
                audio_file_path=file_path,
                transcript=final_transcript,
                language=detected_lang
            )
            
            return jsonify({
                'success': True,
                'message': 'Audio uploaded successfully',
                'audio_log_id': audio_log_id,
                'transcription': final_transcript,
                'detected_language': detected_lang,
                'ui_language': ui_language
            })
            
        except Exception as e:
            print(f"[UPLOAD AUDIO] Error: {e}")
            return jsonify({
                'success': False,
                'message': f'Error: {str(e)}'
            }), 500
    
    return jsonify({'success': False, 'message': 'No audio data'}), 400


def detect_language_from_browser_transcript(transcript):
    """Detect language from browser transcript"""
    import re
    
    if not transcript:
        return 'unknown'
    
    # Check for Malayalam Unicode
    malayalam_pattern = r'[\u0D00-\u0D7F]'
    if re.search(malayalam_pattern, transcript):
        return 'ml-IN'
    
    # Check for Malayalam keywords
    malayalam_keywords = [
        'namaskaram', 'entha', 'engane', 'panchayat', 'panchayath',
        'namaskāram', 'enth', 'engane'
    ]
    
    transcript_lower = transcript.lower()
    for keyword in malayalam_keywords:
        if keyword in transcript_lower:
            return 'ml-IN'
    
    # Check for English keywords
    english_keywords = [
        'hello', 'hi', 'what', 'how', 'where', 'when', 'who', 'why',
        'the', 'is', 'are', 'can', 'panchayat', 'government'
    ]
    
    english_count = sum(1 for keyword in english_keywords if keyword in transcript_lower)
    if english_count >= 2:
        return 'en-US'
    
    # Character ratio check
    english_chars = len(re.findall(r'[a-zA-Z]', transcript))
    if english_chars / max(len(transcript), 1) > 0.7:
        return 'en-US'
    
    return 'ml-IN'  # Default to Malayalam


from flask import Response, stream_with_context
import json

@api_bp.route('/chat_stream', methods=['POST'])
@require_login
def chat_api_stream():
    """Streaming endpoint for faster perceived response"""
    data = request.get_json()
    user_message = data.get('message', '')
    
    def generate():
        session_id = session.get('session_id')
        user_id = session.get('user_id')
        
        SessionModel.update_session_activity(session_id)
        
        # Start response
        yield f"data: {json.dumps({'type': 'start'})}\n\n"
        
        # Get response
        rag_response = ask_kerala_panchayat(user_message)
        
        if rag_response and rag_response.get('success'):
            # Stream response in chunks
            answer = rag_response['answer']
            chunk_size = 50  # characters per chunk
            
            for i in range(0, len(answer), chunk_size):
                chunk = answer[i:i+chunk_size]
                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"
            
            # Send completion
            yield f"data: {json.dumps({'type': 'complete', 'sources': rag_response.get('sources', [])})}\n\n"
            
            # Save to database
            ChatModel.save_message(session_id, user_id, user_message, 'user')
            ChatModel.save_message(session_id, user_id, answer, 'assistant')
        else:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Failed to generate response'})}\n\n"
    
    return Response(stream_with_context(generate()), mimetype='text/event-stream')

@api_bp.route('/session_info', methods=['GET'])
@require_login
def session_info():
    """API endpoint to get session information"""
    session_id = session.get('session_id')
    
    if not session_id:
        return jsonify({
            'success': False,
            'message': 'No active session'
        }), 404
    
    session_data = SessionModel.get_session_info(session_id)
    
    if session_data:
        return jsonify({
            'success': True,
            'session': session_data
        })
    else:
        return jsonify({
            'success': False,
            'message': 'Session not found'
        }), 404
    
@api_bp.route('/audio_logs', methods=['GET'])
@require_login
def get_audio_logs():
    """Get audio logs for current session"""
    session_id = session.get('session_id')
    
    if not session_id:
        return jsonify({
            'success': False,
            'message': 'No active session'
        }), 404
    
    logs = AudioModel.get_audio_logs(session_id)
    
    return jsonify({
        'success': True,
        'audio_logs': logs,
        'count': len(logs)
    })