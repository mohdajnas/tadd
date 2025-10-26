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

    # CRITICAL: Validate response language purity and auto-correct for Malayalam
    contamination = []
    if has_malayalam or detected_language == 'ml':
        english_words = re.findall(r'\b[a-zA-Z]{3,}\b', response_message)
        allowed_terms = ['Act', 'Section', 'Rs']
        contamination = [w for w in english_words if w not in allowed_terms]
        if len(contamination) > 3:
            print(f"[CHAT API] ⚠️ Malayalam response contaminated with English: {contamination[:5]}")
        if len(contamination) > 0:
            print("[CHAT API] Re-translating contaminated Malayalam response...")
            response_message = _apply_malayalam_formatting(response_message)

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
        ui_language = request.json.get('ui_language', 'english')
        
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
            
            # ✅ ENHANCED: Smart language detection from transcript
            detected_lang = detect_language_from_browser_transcript(browser_transcript)
            
            print(f"[UPLOAD AUDIO] Detected language from transcript: {detected_lang}")
            
            # ✅ CRITICAL: Set preferred response language based on detected audio language
            if detected_lang.startswith('ml') or detected_lang == 'malayalam':
                preferred_language = 'malayalam'
                server_transcribe_lang = 'ml-IN'
                print(f"[UPLOAD AUDIO] 🎤 Malayalam audio detected → Will respond in Malayalam")
            else:
                preferred_language = 'english'
                server_transcribe_lang = 'en-US'
                print(f"[UPLOAD AUDIO] 🎤 English audio detected → Will respond in English")
            
            # Server transcription if needed
            server_transcription = None
            final_transcript = browser_transcript
            
            if not browser_transcript:
                try:
                    server_transcription = transcribe_audio(file_path, language=server_transcribe_lang)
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
            
            # ✅ DEBUG: Show what we're sending to RAG
            print("=" * 80)
            print("[DEBUG] BEFORE RAG CALL:")
            print(f"  - Transcript: {final_transcript}")
            print(f"  - Detected audio language: {detected_lang}")
            print(f"  - Preferred response language: {preferred_language}")  # Should be 'malayalam'
            print(f"  - UI language: {ui_language}")
            print("=" * 80)
            
            # ✅ Call RAG with correct language preference
            rag_response = ask_kerala_panchayat(
                final_transcript,
                num_sources=3,
                preferred_language=preferred_language  # 'malayalam' for Malayalam audio
            )
            
            print("=" * 80)
            print("[DEBUG] AFTER RAG CALL:")
            print(f"  - Response language: {rag_response.get('language', 'unknown')}")
            print(f"  - Response preview: {rag_response['answer'][:100]}...")
            print("=" * 80)

            if rag_response is None or not rag_response.get('success'):
                error_msg = (
                    'Please try rephrasing your question.'
                    if preferred_language == 'english'  # ✅ Use preferred_language
                    else 'ദയവായി നിങ്ങളുടെ ചോദ്യം പുനഃക്രമീകരിക്കുക.'
                )
                return jsonify({
                    'error': 'Failed to generate response',
                    'message': error_msg
                }), 500

            response_message = rag_response['answer']
            detected_response_language = rag_response.get('language', 'unknown')
            num_sources = rag_response.get('num_sources', 0)

            # ✅ ONLY apply Malayalam formatting if response is in English but should be Malayalam
            if (preferred_language == 'malayalam' and 
                detected_response_language != 'malayalam'):
                print("[UPLOAD AUDIO] ⚠️ Got English response for Malayalam query, translating...")
                response_message = _apply_malayalam_formatting(response_message)
                detected_response_language = 'malayalam'

            response = {
                "success": True,
                "message": response_message,          # Bot reply
                "timestamp": format_timestamp(),      # Add this for UI consistency
                "language": detected_response_language,
                "num_sources": num_sources,
                "ui_language": ui_language,
                "audio_log_id": audio_log_id,
                "transcription": final_transcript,
                "detected_query_language": 'malayalam' if detected_lang.startswith('ml') else 'english',
            }

            if num_sources > 0 and rag_response.get('sources'):
                response['source_reference'] = ', '.join(rag_response['sources'][:3])
            else:
                response['source_reference'] = None

            return jsonify(response)
            
        except Exception as e:
            print(f"[UPLOAD AUDIO] Error: {e}")
            return jsonify({
                'success': False,
                'message': f'Error: {str(e)}'
            }), 500
    
    return jsonify({'success': False, 'message': 'No audio data'}), 400


def detect_language_from_browser_transcript(transcript):
    """
    Enhanced language detection from browser transcript
    """
    import re
    
    if not transcript or not transcript.strip():
        print("[LANG DETECT] Empty transcript, defaulting to ml-IN")
        return 'ml-IN'
    
    transcript = transcript.strip()
    print(f"[LANG DETECT] Analyzing: '{transcript[:50]}...'")
    
    # 1. PRIORITY: Check for Malayalam Unicode characters (U+0D00 to U+0D7F)
    malayalam_pattern = r'[\u0D00-\u0D7F]'
    malayalam_chars = len(re.findall(malayalam_pattern, transcript))
    
    if malayalam_chars > 0:
        print(f"[LANG DETECT] ✅ Malayalam detected ({malayalam_chars} Malayalam characters)")
        return 'ml-IN'
    
    # 2. Check for English characters
    english_pattern = r'[a-zA-Z]'
    english_chars = len(re.findall(english_pattern, transcript))
    
    print(f"[LANG DETECT] Malayalam chars: {malayalam_chars}, English chars: {english_chars}")
    
    # 3. Check for common Malayalam words (transliterated or Unicode)
    malayalam_keywords = [
        'namaskaram', 'entha', 'engane', 'panchayat', 'panchayath',
        'sarkar', 'sarkkar', 'anumathi', 'anumati', 'venam', 'vendath',
        'നമസ്കാരം', 'എന്താണ്', 'എങ്ങനെ', 'പഞ്ചായത്ത്', 
        'സർക്കാർ', 'അനുമതി', 'വേണം', 'വേണത്'
    ]
    
    transcript_lower = transcript.lower()
    found_malayalam = [kw for kw in malayalam_keywords if kw in transcript_lower]
    
    if found_malayalam:
        print(f"[LANG DETECT] ✅ Malayalam keywords found: {found_malayalam[:3]}")
        return 'ml-IN'
    
    # 4. Check for common English words
    english_keywords = [
        'hello', 'hi', 'what', 'how', 'where', 'when', 'who', 'why',
        'the', 'is', 'are', 'can', 'could', 'would', 'should',
        'panchayat', 'government', 'permit', 'certificate'
    ]
    
    found_english = [kw for kw in english_keywords if kw in transcript_lower]
    
    if len(found_english) >= 2:
        print(f"[LANG DETECT] ✅ English detected (keywords: {found_english[:3]})")
        return 'en-US'
    
    # 5. Character ratio check
    total_chars = len(transcript)
    if total_chars > 0:
        english_ratio = english_chars / total_chars
        
        if english_ratio > 0.7:
            print(f"[LANG DETECT] ✅ English detected (ratio: {english_ratio:.2f})")
            return 'en-US'
        elif english_ratio < 0.3:
            print(f"[LANG DETECT] ✅ Malayalam detected (low English ratio: {english_ratio:.2f})")
            return 'ml-IN'
    
    # 6. Default: If unclear, check UI language or default to Malayalam
    print(f"[LANG DETECT] ⚠️ Ambiguous text, defaulting to ml-IN")
    return 'ml-IN'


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