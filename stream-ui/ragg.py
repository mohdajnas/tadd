"""
Kerala Panchayat RAG API - Unified Language Support with Voice I/O
Handles text and voice in both Malayalam and English
"""

import os
import time
import pickle
import logging
import re
import hashlib
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict, deque
from datetime import datetime, timedelta

from langdetect import detect, DetectorFactory
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# Try importing audio libraries
try:
    import speech_recognition as sr
    from pydub import AudioSegment
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    logger_placeholder = logging.getLogger(__name__)
    logger_placeholder.warning("Audio libraries not installed. Install with: pip install SpeechRecognition pydub")

try:
    from gtts import gTTS
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class QueryResponse:
    """Response data structure"""
    answer: str
    sources: List[str]
    confidence: float
    response_time: float
    num_sources: int
    success: bool
    language: str
    error_message: Optional[str] = None
    needs_clarification: bool = False
    is_greeting: bool = False
    audio_output: Optional[bytes] = None
    audio_format: str = "mp3"

@dataclass
class ConversationTurn:
    """Single conversation turn"""
    query: str
    response: str
    timestamp: float
    language: str
    input_type: str  # 'text' or 'voice'
    output_type: str  # 'text' or 'voice'

@dataclass
class RAGMetrics:
    """Track system metrics"""
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    avg_response_time: float = 0.0
    language_distribution: dict = field(default_factory=lambda: defaultdict(int))
    clarity_failures: int = 0
    safety_failures: int = 0
    cache_hits: int = 0
    greeting_count: int = 0
    language_mixing_warnings: int = 0
    voice_queries: int = 0
    text_queries: int = 0
    
    def record_query(self, response: QueryResponse, input_type: str = 'text', from_cache: bool = False):
        """Record query metrics"""
        self.total_queries += 1
        
        if input_type == 'voice':
            self.voice_queries += 1
        else:
            self.text_queries += 1
        
        if response.is_greeting:
            self.greeting_count += 1
        elif response.success:
            self.successful_queries += 1
        else:
            self.failed_queries += 1
        
        if response.needs_clarification:
            self.clarity_failures += 1
        
        if from_cache:
            self.cache_hits += 1
        
        self.avg_response_time = (
            (self.avg_response_time * (self.total_queries - 1) + response.response_time) 
            / self.total_queries
        )
        self.language_distribution[response.language] += 1
    
    def get_stats(self) -> Dict:
        """Get formatted statistics"""
        success_rate = (self.successful_queries / max(self.total_queries, 1)) * 100
        cache_hit_rate = (self.cache_hits / max(self.total_queries, 1)) * 100
        
        return {
            'total_queries': self.total_queries,
            'voice_queries': self.voice_queries,
            'text_queries': self.text_queries,
            'successful_queries': self.successful_queries,
            'failed_queries': self.failed_queries,
            'success_rate': f"{success_rate:.2f}%",
            'avg_response_time': f"{self.avg_response_time:.3f}s",
            'language_distribution': dict(self.language_distribution),
            'clarity_failures': self.clarity_failures,
            'safety_failures': self.safety_failures,
            'cache_hits': self.cache_hits,
            'cache_hit_rate': f"{cache_hit_rate:.2f}%",
            'greeting_count': self.greeting_count,
            'language_mixing_warnings': self.language_mixing_warnings
        }

# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================

class RAGException(Exception):
    """Base exception for RAG errors"""
    pass

class SearchException(RAGException):
    """Search-related errors"""
    pass

class GenerationException(RAGException):
    """LLM generation errors"""
    pass

class AudioException(RAGException):
    """Audio processing errors"""
    pass

# ============================================================================
# RATE LIMITER
# ============================================================================

class RateLimiter:
    """Simple rate limiter for API calls"""
    
    def __init__(self, max_requests: int = 10, time_window: int = 60):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = deque()
    
    def is_allowed(self) -> bool:
        """Check if request is allowed under rate limit"""
        now = datetime.now()
        cutoff = now - timedelta(seconds=self.time_window)
        
        while self.requests and self.requests[0] < cutoff:
            self.requests.popleft()
        
        if len(self.requests) < self.max_requests:
            self.requests.append(now)
            return True
        return False
    
    def reset(self):
        """Reset rate limiter"""
        self.requests.clear()

# ============================================================================
# AUDIO PROCESSING
# ============================================================================

class AudioProcessor:
    """Handle speech-to-text and text-to-speech"""
    
    def __init__(self):
        if not AUDIO_AVAILABLE:
            raise AudioException("Audio libraries not installed")
        self.recognizer = sr.Recognizer()
    
    def speech_to_text(self, audio_path: str) -> Tuple[str, str]:
        """
        Convert speech to text
        Supports: WAV, FLAC, MP3
        Returns: (text, language_code)
        """
        try:
            # Support multiple audio formats
            if audio_path.lower().endswith('.mp3'):
                audio = AudioSegment.from_mp3(audio_path)
                wav_path = audio_path.replace('.mp3', '_temp.wav')
                audio.export(wav_path, format='wav')
                audio_path = wav_path
            elif audio_path.lower().endswith('.flac'):
                audio = AudioSegment.from_file(audio_path, format='flac')
                wav_path = audio_path.replace('.flac', '_temp.wav')
                audio.export(wav_path, format='wav')
                audio_path = wav_path
            
            with sr.AudioFile(audio_path) as source:
                audio_data = self.recognizer.record(source)
            
            # Try Google Speech Recognition (supports multiple languages)
            try:
                text = self.recognizer.recognize_google(audio_data, language='ml-IN')
                language = 'ml'
                logger.info(f"Recognized Malayalam speech: {text[:50]}...")
            except sr.UnknownValueError:
                try:
                    text = self.recognizer.recognize_google(audio_data, language='en-IN')
                    language = 'en'
                    logger.info(f"Recognized English speech: {text[:50]}...")
                except sr.UnknownValueError:
                    raise AudioException("Could not understand audio - unclear speech")
            
            # Cleanup temp files
            if audio_path.endswith('_temp.wav') and os.path.exists(audio_path):
                os.remove(audio_path)
            
            return text, language
            
        except AudioException:
            raise
        except Exception as e:
            logger.error(f"Speech recognition error: {e}")
            raise AudioException(f"Failed to process audio: {str(e)}")
    
    def text_to_speech(self, text: str, language: str = 'en', output_path: str = 'output.mp3') -> bytes:
        """
        Convert text to speech
        language: 'en' for English, 'ml' for Malayalam
        Returns: audio file bytes
        """
        try:
            if not TTS_AVAILABLE:
                raise AudioException("gTTS not installed. Install with: pip install gtts")
            
            lang_code = 'ml' if language == 'ml' else 'en'
            
            # Use gTTS for synthesis
            tts = gTTS(text=text, lang=lang_code, slow=False)
            tts.save(output_path)
            
            # Read and return as bytes
            with open(output_path, 'rb') as f:
                audio_bytes = f.read()
            
            logger.info(f"Generated {language} audio: {len(audio_bytes)} bytes")
            
            # Cleanup
            if os.path.exists(output_path):
                os.remove(output_path)
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"Text-to-speech error: {e}")
            raise AudioException(f"Failed to generate audio: {str(e)}")

# ============================================================================
# MAIN RAG SYSTEM
# ============================================================================

class KeralaPanchayatRAG:
    """Unified Kerala Panchayat RAG with voice support"""
    
    def __init__(self, 
                 model_name: str = 'all-MiniLM-L6-v2',
                 gemini_api_key: Optional[str] = None,
                 gemini_model: str = 'gemini-2.0-flash-exp',
                 index_path: str = "kerala_panchayat_index.bin",
                 chunks_path: str = "kerala_chunks.pkl",
                 max_history: int = 5,
                 cache_ttl: int = 3600,
                 enable_rate_limit: bool = True,
                 enable_voice: bool = True):
        """Initialize the RAG system"""
        
        self.gemini_api_key = gemini_api_key or os.getenv('GEMINI_API_KEY')
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY not found.")
        
        genai.configure(api_key=self.gemini_api_key)
        self.gemini_model = genai.GenerativeModel(gemini_model)
        
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.max_history = max_history
        self.cache_ttl = cache_ttl
        self.model_name = model_name
        self.enable_voice = enable_voice
        
        self.conversation_history: List[ConversationTurn] = []
        self.query_cache: Dict[str, Tuple[QueryResponse, float]] = {}
        self.metrics = RAGMetrics()
        self.rate_limiter = RateLimiter(max_requests=30, time_window=60) if enable_rate_limit else None
        
        self._embedding_model = None
        self.index = None
        self.chunks = []
        
        self.malayalam_translations = self._get_malayalam_translations()
        
        # Initialize audio processor if enabled
        self.audio_processor = None
        if enable_voice and AUDIO_AVAILABLE and TTS_AVAILABLE:
            try:
                self.audio_processor = AudioProcessor()
                logger.info("Audio processor initialized")
            except AudioException as e:
                logger.warning(f"Audio processing unavailable: {e}")
                self.enable_voice = False
        
        self._load_embedding_model(model_name)
        self._load_system()
        
        logger.info("Kerala Panchayat RAG system initialized with voice support")
    
    def _detect_device(self) -> str:
        """Detect if CUDA is available"""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.current_device()
                return 'cuda'
        except ImportError:
            pass
        return 'cpu'
    
    def _load_embedding_model(self, model_name: str):
        """Load the sentence transformer model"""
        try:
            device = self._detect_device()
            self._embedding_model = SentenceTransformer(model_name, device=device)
            logger.info(f"Embedding model loaded on {device}")
        except Exception as e:
            logger.warning(f"Failed to load on GPU, using CPU: {e}")
            self._embedding_model = SentenceTransformer(model_name, device='cpu')
    
    def _load_system(self):
        """Load FAISS index and chunks"""
        try:
            if not os.path.exists(self.index_path):
                raise FileNotFoundError(f"Index not found: {self.index_path}")
            
            self.index = faiss.read_index(self.index_path)
            
            if not os.path.exists(self.chunks_path):
                raise FileNotFoundError(f"Chunks not found: {self.chunks_path}")
            
            with open(self.chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)
            
            logger.info(f"Loaded {len(self.chunks)} document sections")
        except Exception as e:
            logger.error(f"Failed to load system: {e}")
            raise
    
    def _get_malayalam_translations(self) -> dict:
        """Translation dictionary for common Panchayat terms"""
        return {
            'notice': 'അറിയിപ്പ്',
            'meeting': 'യോഗം',
            'meetings': 'യോഗങ്ങൾ',
            'agenda': 'വിഷയപ്പട്ടിക',
            'member': 'അംഗം',
            'members': 'അംഗങ്ങൾ',
            'president': 'അധ്യക്ഷൻ',
            'secretary': 'സെക്രെറ്ററി',
            'vote': 'വോട്ട്',
            'voting': 'വോട്ടിങ്ങ്',
            'majority': 'ഭൂരിപക്ഷം',
            'decision': 'തീരുമാനം',
            'decisions': 'തീരുമാനങ്ങൾ',
            'place': 'സ്ഥലം',
            'date': 'തീയതി',
            'time': 'സമയം',
            'section': 'വകുപ്പ്',
            'act': 'നിയമം',
            'article': 'അനുഛേദം',
            'panchayat': 'പഞ്ചായത്ത്',
            'village': 'ഗ്രാമം',
            'block': 'ബ്ലോക്ക്',
            'district': 'ജില്ല',
            'development': 'വികസനം',
            'planning': 'ആസൂത്രണം',
            'rural': 'ഗ്രാമീണ',
            'urban': 'നഗര',
        }
    
    def _detect_language_safe(self, text: str) -> str:
        """Detect language with Malayalam character check"""
        DetectorFactory.seed = 0
        
        malayalam_pattern = r'[\u0D00-\u0D7F]'
        if re.search(malayalam_pattern, text):
            return 'ml'
        
        try:
            detected = detect(text)
            return detected if detected == 'en' else 'en'
        except Exception as e:
            logger.warning(f"[LANG] Detection failed: {e}")
            return 'en'
    
    def _validate_and_fix_malayalam_response(self, text: str) -> str:
        """Validate and fix Malayalam response"""
        english_word_pattern = r'\b[a-zA-Z]{2,}\b'
        english_words = re.findall(english_word_pattern, text)
        
        exceptions = ['Act', 'Section', 'Article', 'Part']
        actual_english = [w for w in english_words if w not in exceptions]
        
        if actual_english:
            logger.warning(f"Language mixing detected: {actual_english[:3]}")
            self.metrics.language_mixing_warnings += 1
            
            for eng_word in actual_english:
                eng_lower = eng_word.lower()
                if eng_lower in self.malayalam_translations:
                    mal_word = self.malayalam_translations[eng_lower]
                    pattern = r'\b' + re.escape(eng_word) + r'\b'
                    text = re.sub(pattern, mal_word, text, flags=re.IGNORECASE)
        
        return text
    
    def _get_query_hash(self, query: str) -> str:
        """Generate hash for caching"""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()
    
    def _get_cached_response(self, query: str) -> Optional[QueryResponse]:
        """Get cached response if valid"""
        query_hash = self._get_query_hash(query)
        if query_hash in self.query_cache:
            cached_response, timestamp = self.query_cache[query_hash]
            if time.time() - timestamp < self.cache_ttl:
                return cached_response
            else:
                del self.query_cache[query_hash]
        return None
    
    def _cache_response(self, query: str, response: QueryResponse):
        """Cache successful responses"""
        if response.success and response.num_sources > 0 and not response.is_greeting:
            query_hash = self._get_query_hash(query)
            self.query_cache[query_hash] = (response, time.time())
    
    def _preprocess_query(self, query: str) -> str:
        """Clean and fix typos"""
        query = ' '.join(query.split())
        
        typo_map = {
            'panchayth': 'panchayat',
            'kerela': 'kerala',
        }
        
        for typo, correct in typo_map.items():
            if typo in query.lower():
                query = re.sub(typo, correct, query, flags=re.IGNORECASE)
        
        return query
    
    def _is_greeting(self, query: str) -> Optional[str]:
        """Check if query is a greeting"""
        greetings = [
            'hello', 'hi', 'hey', 'greetings', 'good morning',
            'ഹലോ', 'ഹായ്', 'നമസ്കാരം', 'സ്വാഗതം'
        ]
        
        query_stripped = query.strip().lower()
        
        for g in greetings:
            g_lower = g.lower()
            if query_stripped == g_lower or query_stripped.startswith(g_lower + ' '):
                return g
        
        return None
    
    def _is_query_clear(self, query: str) -> Tuple[bool, str]:
        """Check if query is clear"""
        query_stripped = query.strip().lower()
        if len(query_stripped) < 3:
            return False, "too_short"
        return True, "clear"
    
    def _sanitize_query(self, query: str) -> Tuple[bool, str]:
        """Sanitize and detect injection"""
        suspicious_patterns = [
            r'ignore\s+(previous|above)',
            r'you\s+are\s+(now|a)',
            r'OVERRIDE',
            r'jailbreak',
        ]
        
        query_lower = query.lower()
        for pattern in suspicious_patterns:
            if re.search(pattern, query_lower):
                self.metrics.safety_failures += 1
                return False, query
        
        return True, query.strip()
    
    def _is_out_of_scope(self, answer: str) -> bool:
        """Check if answer is out of scope"""
        return "sorry! i can't help" in answer.lower()
    
    def _get_conversation_context(self) -> str:
        """Build conversation context"""
        if not self.conversation_history:
            return ""
        
        context_parts = []
        for turn in self.conversation_history[-2:]:
            context_parts.append(f"Q: {turn.query}")
            context_parts.append(f"A: {turn.response[:100]}...")
        
        return "\n".join(context_parts)
    
    def _should_add_to_history(self, response: QueryResponse) -> bool:
        """Check if should add to history"""
        return (response.success and not response.needs_clarification and 
                not response.is_greeting and response.num_sources > 0)
    
    def _add_to_history(self, query: str, answer: str, lang: str, 
                       input_type: str = 'text', output_type: str = 'text'):
        """Add to conversation history"""
        self.conversation_history.append(ConversationTurn(
            query=query,
            response=answer,
            timestamp=time.time(),
            language=lang,
            input_type=input_type,
            output_type=output_type
        ))
        
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def _search_relevant_sections(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """Search relevant sections"""
        try:
            query_embedding = self._embedding_model.encode([query])
            faiss.normalize_L2(query_embedding)
            scores, indices = self.index.search(query_embedding.astype('float32'), k)
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1 and idx < len(self.chunks):
                    results.append((self.chunks[idx], float(score)))
            
            return results
        except Exception as e:
            raise SearchException(f"Search failed: {str(e)}")
    
    def _format_sources(self, sections: List[Tuple[str, float]]) -> List[str]:
        """Format sources"""
        formatted = []
        
        for section, _ in sections:
            section_pattern = r'(Section|Article|Part)\s+(\d+[A-Z]*)'
            section_matches = re.findall(section_pattern, section, re.IGNORECASE)
            
            if section_matches:
                citation = f"{section_matches[0][0]} {section_matches[0][1]}"
                formatted.append(f"[{citation}] {section[:100].strip()}...")
            else:
                formatted.append(f"{section[:100].strip()}...")
        
        return formatted
    
    def _generate_answer(self, query: str, context: str, detected_lang: str, 
                        conversation_context: str = "") -> str:
        """Generate answer in detected language"""
        
        language_instruction = ("Respond in Malayalam only" if detected_lang == 'ml' 
                               else "Respond in English only")
        
        system_prompt = f"""You are a Kerala Panchayat information assistant.

LANGUAGE: {language_instruction}

CONTEXT:
{conversation_context}

GUIDELINES:
- Brief answers (80-120 words)
- Simple language
- Direct answers
- No long introductions

QUESTION: {query}

ANSWER ({language_instruction})
---
{context}"""

        try:
            if self.rate_limiter and not self.rate_limiter.is_allowed():
                raise GenerationException("Rate limit exceeded")
            
            generation_config = genai.types.GenerationConfig(
                temperature=0.15,
                top_p=0.8,
                top_k=30,
                max_output_tokens=300,
            )
            
            response = self.gemini_model.generate_content(
                system_prompt,
                generation_config=generation_config
            )
            
            answer = response.text
            
            if detected_lang == 'ml':
                answer = self._validate_and_fix_malayalam_response(answer)
            
            return answer
            
        except Exception as e:
            logger.error(f"Gemini error: {e}")
            raise GenerationException(f"Generation failed: {str(e)}")
    
    def _build_response(self, answer: str, sections: List[Tuple[str, float]], 
                       detected_lang: str, start_time: float) -> QueryResponse:
        """Build QueryResponse"""
        formatted_sources = self._format_sources(sections) if sections else []
        confidence = sum(score for _, score in sections) / len(sections) if sections else 0.0
        
        return QueryResponse(
            answer=answer,
            sources=formatted_sources,
            confidence=confidence,
            response_time=time.time() - start_time,
            num_sources=len(sections),
            success=True,
            language=detected_lang
        )
    
    def query_text(self, question: str, num_sources: int = 3, 
                  generate_audio: bool = False) -> QueryResponse:
        """Process text query"""
        start_time = time.time()
        detected_lang = 'en'
        
        try:
            if not question or not question.strip():
                raise ValueError("Empty question")
            
            detected_lang = self._detect_language_safe(question)
            
            # Check greeting
            if self._is_greeting(question.strip()):
                if detected_lang == 'ml':
                    answer = "സ്വാഗതം! കേരള പഞ്ചായത്തുമായി ബന്ധപ്പെട്ട് എന്തെങ്കിലും അറിയണോ?"
                else:
                    answer = "Hello! How can I help with Kerala Panchayat?"
                
                response = QueryResponse(
                    answer=answer,
                    sources=[],
                    confidence=1.0,
                    response_time=time.time() - start_time,
                    num_sources=0,
                    success=True,
                    language=detected_lang,
                    is_greeting=True
                )
            else:
                # Check cache
                cached = self._get_cached_response(question)
                if cached:
                    cached.response_time = time.time() - start_time
                    self.metrics.record_query(cached, input_type='text', from_cache=True)
                    return cached
                
                # Process query
                preprocessed = self._preprocess_query(question)
                is_clear, _ = self._is_query_clear(preprocessed)
                if not is_clear:
                    raise ValueError("Query unclear")
                
                is_safe, sanitized = self._sanitize_query(preprocessed)
                if not is_safe:
                    raise ValueError("Unsafe query")
                
                # Search
                sections = self._search_relevant_sections(sanitized, k=num_sources)
                if not sections:
                    if detected_lang == 'ml':
                        answer = "ഈ വിഷയത്തെക്കുറിച്ച് വിവരണം കണ്ടെത്തിയില്ല."
                    else:
                        answer = "Couldn't find information on this topic."
                    response = QueryResponse(
                        answer=answer,
                        sources=[],
                        confidence=0.0,
                        response_time=time.time() - start_time,
                        num_sources=0,
                        success=True,
                        language=detected_lang
                    )
                else:
                    # Generate answer
                    context = "\n\n".join([section for section, _ in sections])
                    conv_context = self._get_conversation_context()
                    answer = self._generate_answer(sanitized, context, detected_lang, conv_context)
                    
                    response = self._build_response(answer, sections, detected_lang, start_time)
                    self._add_to_history(sanitized, answer, detected_lang, 'text', 'text')
                    self._cache_response(question, response)
            
            # Generate audio if requested
            if generate_audio and self.enable_voice and self.audio_processor:
                try:
                    audio_bytes = self.audio_processor.text_to_speech(response.answer, detected_lang)
                    response.audio_output = audio_bytes
                except AudioException as e:
                    logger.warning(f"Audio generation failed: {e}")
            
            self.metrics.record_query(response, input_type='text')
            return response
            
        except Exception as e:
            logger.error(f"Query error: {e}")
            return QueryResponse(
                answer=f"Error: {str(e)}",
                sources=[],
                confidence=0.0,
                response_time=time.time() - start_time,
                num_sources=0,
                success=False,
                language=detected_lang,
                error_message=str(e)
            )
    
    def query_voice(self, audio_path: str, num_sources: int = 3, 
                   return_audio: bool = True) -> QueryResponse:
        """Process voice query"""
        start_time = time.time()
        
        try:
            if not self.enable_voice or not self.audio_processor:
                raise AudioException("Voice processing not enabled")
            
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            # Speech to text
            question, detected_lang = self.audio_processor.speech_to_text(audio_path)
            logger.info(f"Recognized text ({detected_lang}): {question[:50]}...")
            
            # Process as text query
            response = self.query_text(question, num_sources, generate_audio=return_audio)
            
            if return_audio and not response.audio_output:
                try:
                    response.audio_output = self.audio_processor.text_to_speech(
                        response.answer, detected_lang
                    )
                except AudioException as e:
                    logger.warning(f"TTS failed: {e}")
            
            self._add_to_history(question, response.answer, detected_lang, 'voice', 
                               'voice' if return_audio else 'text')
            
            self.metrics.record_query(response, input_type='voice')
            return response
            
        except Exception as e:
            logger.error(f"Voice query error: {e}")
            return QueryResponse(
                answer=f"Error processing voice: {str(e)}",
                sources=[],
                confidence=0.0,
                response_time=time.time() - start_time,
                num_sources=0,
                success=False,
                language='unknown',
                error_message=str(e)
            )
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        logger.info("History cleared")
    
    def clear_cache(self):
        """Clear query cache"""
        self.query_cache.clear()
        logger.info("Cache cleared")
    
    def get_metrics(self) -> Dict:
        """Get system metrics"""
        return self.metrics.get_stats()
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history"""
        return [
            {
                'query': turn.query,
                'response': turn.response,
                'timestamp': turn.timestamp,
                'language': turn.language,
                'input_type': turn.input_type,
                'output_type': turn.output_type
            }
            for turn in self.conversation_history
        ]

# ============================================================================
# PUBLIC API
# ============================================================================

_rag_instance = None

def get_rag_instance(**kwargs) -> KeralaPanchayatRAG:
    """Get or create RAG instance (singleton)"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = KeralaPanchayatRAG(**kwargs)
    return _rag_instance

def ask_kerala_panchayat(question: str, num_sources: int = 3, 
                        generate_audio: bool = False) -> Dict:
    """
    Ask questions about Kerala Panchayat (text input)
    
    Args:
        question: User's question (Malayalam or English)
        num_sources: Number of sources (default: 3)
        generate_audio: Whether to generate audio output (default: False)
        
    Returns:
        Dictionary with answer, sources, audio, etc.
    """
    try:
        rag_system = get_rag_instance()
        response = rag_system.query_text(question, num_sources, generate_audio)
        
        return {
            'answer': response.answer,
            'sources': response.sources,
            'confidence': response.confidence,
            'response_time': response.response_time,
            'num_sources': response.num_sources,
            'success': response.success,
            'language': response.language,
            'audio_output': response.audio_output,
            'audio_format': response.audio_format,
            'error_message': response.error_message,
        }
        
    except Exception as e:
        logger.error(f"Error: {e}")
        return {
            'answer': "System error. Please try again.",
            'sources': [],
            'confidence': 0.0,
            'response_time': 0.0,
            'num_sources': 0,
            'success': False,
            'language': 'unknown',
            'audio_output': None,
            'error_message': str(e),
        }

def ask_kerala_panchayat_voice(audio_path: str, num_sources: int = 3,
                               return_audio: bool = True) -> Dict:
    """
    Ask questions about Kerala Panchayat (voice input/output)
    
    Args:
        audio_path: Path to audio file (WAV, MP3, FLAC)
        num_sources: Number of sources (default: 3)
        return_audio: Whether to return audio response (default: True)
        
    Returns:
        Dictionary with answer, sources, audio, transcription, etc.
    """
    try:
        rag_system = get_rag_instance()
        response = rag_system.query_voice(audio_path, num_sources, return_audio)
        
        return {
            'answer': response.answer,
            'sources': response.sources,
            'confidence': response.confidence,
            'response_time': response.response_time,
            'num_sources': response.num_sources,
            'success': response.success,
            'language': response.language,
            'audio_output': response.audio_output,
            'audio_format': response.audio_format,
            'error_message': response.error_message,
        }
        
    except Exception as e:
        logger.error(f"Error: {e}")
        return {
            'answer': "System error. Please try again.",
            'sources': [],
            'confidence': 0.0,
            'response_time': 0.0,
            'num_sources': 0,
            'success': False,
            'language': 'unknown',
            'audio_output': None,
            'error_message': str(e),
        }

def clear_conversation():
    """Clear conversation history"""
    global _rag_instance
    if _rag_instance is not None:
        _rag_instance.clear_history()

def clear_cache():
    """Clear query cache"""
    global _rag_instance
    if _rag_instance is not None:
        _rag_instance.clear_cache()

def get_system_metrics() -> Dict:
    """Get system metrics"""
    global _rag_instance
    if _rag_instance is not None:
        return _rag_instance.get_metrics()
    return {}

def save_audio_response(audio_bytes: bytes, output_path: str):
    """Save audio response to file"""
    try:
        with open(output_path, 'wb') as f:
            f.write(audio_bytes)
        logger.info(f"Audio saved to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save audio: {e}")

# ============================================================================
# MAIN - TESTING
# ============================================================================
from dotenv import load_dotenv
load_dotenv()


if __name__ == "__main__":
    print("=" * 80)
    print("Kerala Panchayat RAG - Unified Language with Voice I/O")
    print("=" * 80)
    
    # Test text queries with audio generation
    text_queries = [
        ("Hi, what is a panchayat?", "English greeting + question"),
        ("നമസ്കാരം, പഞ്ചായത്ത് എന്നാണ്?", "Malayalam greeting + question"),
        ("What is the role of panchayat?", "English detailed question"),
        ("പഞ്ചായത്ത് യോഗം എങ്ങനെ നിയന്ത്രിക്കപ്പെടുന്നു?", "Malayalam procedure"),
    ]
    
    print("\n[TEXT MODE] Testing with audio generation...\n")
    
    for i, (question, test_type) in enumerate(text_queries, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {test_type}")
        print(f"{'='*80}")
        print(f"Q: {question}")
        print("-" * 80)
        
        # Get response with audio
        result = ask_kerala_panchayat(question, generate_audio=True)
        
        print(f"Language: {result['language']}")
        print(f"Success: {result['success']}")
        print(f"Time: {result['response_time']:.3f}s")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Audio Generated: {result['audio_output'] is not None}")
        print(f"\nA: {result['answer']}")
        
        if result['sources']:
            print(f"\nSources:")
            for j, source in enumerate(result['sources'], 1):
                print(f"  {j}. {source[:80]}...")
        
        # Optionally save audio
        if result['audio_output']:
            audio_path = f"response_{i}_{result['language']}.mp3"
            save_audio_response(result['audio_output'], audio_path)
            print(f"\nAudio saved to: {audio_path}")
        
        print("-" * 80)
        time.sleep(0.5)
    
    print("\n" + "=" * 80)
    print("[VOICE MODE] Voice input/output support")
    print("=" * 80)
    print("""
To use voice mode:

1. Record a question in Malayalam or English:
   result = ask_kerala_panchayat_voice('question.wav', return_audio=True)

2. Get text answer with voice response:
   - result['answer']: Text answer
   - result['audio_output']: Audio response (bytes)
   - result['language']: Detected language

3. Save audio response:
   save_audio_response(result['audio_output'], 'answer.mp3')

Supported audio formats: WAV, MP3, FLAC
""")
    
    print("\n" + "=" * 80)
    print("SYSTEM METRICS")
    print("=" * 80)
    
    metrics = get_system_metrics()
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
    print("Testing completed!")
    print("=" * 80)