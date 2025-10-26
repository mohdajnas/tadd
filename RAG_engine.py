"""
Kerala Panchayat RAG API - Enhanced with Semantic Relevance
Automatically handles both Malayalam and English with accurate source attribution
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
from sentence_transformers import SentenceTransformer, CrossEncoder, util
import google.generativeai as genai
import re 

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

@dataclass
class ConversationTurn:
    """Single conversation turn"""
    query: str
    response: str
    timestamp: float
    language: str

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
    semantic_reranking_count: int = 0
    
    def record_query(self, response: QueryResponse, from_cache: bool = False):
        """Record query metrics"""
        self.total_queries += 1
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
            'language_mixing_warnings': self.language_mixing_warnings,
            'semantic_reranking_count': self.semantic_reranking_count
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
# SCOPE DEFINITIONS
# ============================================================================

IN_SCOPE_TOPICS = [
    "Panchayat Raj Act structure and provisions",
    
    
    "Panchayat governance procedures",
    "Meeting procedures and quorum requirements",
    "Election procedures for Panchayats",
    "Powers and functions of Panchayat bodies",
    "Administrative processes",
    "Legal framework and amendments"
]

OUT_OF_SCOPE_TOPICS = [
    "Certificate applications (birth, death, caste, income, etc.)",
    "Building permit applications",
    "Tax payment procedures",
    "Citizen ID services (Aadhar, voter ID, ration card)",
    "Personal legal advice",
    "Specific individuals or political figures",
    "Construction project implementation",
    "Kerala Building Rules regulations",
    "Municipality Act structure and provisions", 
    "Muncipality Acts, rules, etc.."
]

SCOPE_NOTICE_EN = """I specialize in the legal framework and governance procedures of Kerala Panchayat Raj Act and rules. For citizen services and applications, please visit your local Panchayat office or the official Kerala government portal."""

SCOPE_NOTICE_ML = """ഞാന്‍ കേരള പഞ്ചായത്തി രാജ് നിയമത്തിന്റെ നിയമ ചട്ടക്കൂട്ടിലും ഭരണ നടപടിക്രമങ്ങളിലും മാത്രം സഹായിക്കുന്നു. പ്രമാണീകരണങ്ങള്‍ക്കും അപേക്ഷകള്‍ക്കും നിങ്ങളുടെ പഞ്ചായത്ത് ഓഫീസ് സന്ദര്‍ശിക്കുക."""
# ============================================================================
# MAIN RAG SYSTEM WITH SEMANTIC RELEVANCE
# ============================================================================

class KeralaPanchayatRAG:
    """Unified Kerala Panchayat RAG with semantic relevance"""
    
    def __init__(self,
                 model_name: str = 'all-MiniLM-L6-v2',
                 gemini_api_key: Optional[str] = None,
                 gemini_model: str = 'gemini-2.0-flash-lite',
                 index_path: str = "kerala_panchayat_index.bin",
                 chunks_path: str = "kerala_chunks.pkl",
                 max_history: int = 5,
                 cache_ttl: int = 3600,
                 enable_rate_limit: bool = True,
                 enable_semantic_reranking: bool = True,
                 relevance_threshold: float = 0.5):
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
        
        # Semantic relevance configuration
        self.enable_semantic_reranking = enable_semantic_reranking
        self.relevance_threshold = relevance_threshold
        
        self.conversation_history: List[ConversationTurn] = []
        self.query_cache: Dict[str, Tuple[QueryResponse, float]] = {}
        self.metrics = RAGMetrics()
        self.rate_limiter = RateLimiter(max_requests=30, time_window=60) if enable_rate_limit else None
        
        self._embedding_model = None
        self._cross_encoder = None
        self.index = None
        self.chunks = []
        
        self.malayalam_translations = self._get_malayalam_translations()
        self._load_embedding_model(model_name)
        
        # Load cross-encoder for semantic reranking
        if self.enable_semantic_reranking:
            self._load_cross_encoder()
        
        self._load_system()
        logger.info("Kerala Panchayat RAG initialized with semantic relevance")
    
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
    
    def _load_cross_encoder(self):
        """Load cross-encoder model for semantic reranking"""
        try:
            self._cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            logger.info("Cross-encoder loaded for semantic reranking")
        except Exception as e:
            logger.warning(f"Failed to load cross-encoder: {e}. Semantic reranking disabled.")
            self.enable_semantic_reranking = False
    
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
        """ENHANCED: Complete Malayalam translations for all government terms"""
        return {
            # Basic terms
            'notice': 'അറിയിപ്പ്',
            'meeting': 'യോഗം',
            'meetings': 'യോഗങ്ങൾ',
            'agenda': 'വിഷയപട്ടിക',
            'member': 'അംഗം',
            'members': 'അംഗങ്ങൾ',
            'president': 'പ്രസിഡന്റ്',
            'vice president': 'വൈസ് പ്രസിഡന്റ്',
            'secretary': 'സെക്രട്ടറി',
            'vote': 'വോട്ട്',
            'voting': 'വോട്ടിംഗ്',
            'majority': 'ഭൂരിപക്ഷം',
            'decision': 'തീരുമാനം',
            'decisions': 'തീരുമാനങ്ങൾ',
            'elected': 'തിരഞ്ഞെടുത്ത',
            'election': 'തിരഞ്ഞെടുപ്പ്',
            'elections': 'തിരഞ്ഞെടുപ്പുകൾ',
            
            # Legal terms
            'section': 'വകുപ്പ്',
            'act': 'നിയമം',
            'article': 'അനുച്ഛേദം',
            'rule': 'നിയമം',
            'constitution': 'ഭരണഘടന',
            'chapter': 'അദ്ധ്യായം',
            'amendment': 'ഭേദഗതി',
            
            # Panchayat structure
            'panchayat': 'പഞ്ചായത്ത്',
            'village': 'ഗ്രാമം',
            'block': 'ബ്ലോക്ക്',
            'district': 'ജില്ല',
            'ward': 'വാർഡ്',
            'gram sabha': 'ഗ്രാമസഭ',
            'gram panchayat': 'ഗ്രാമപഞ്ചായത്ത്',
            'block panchayat': 'ബ്ലോക്ക് പഞ്ചായത്ത്',
            'district panchayat': 'ജില്ലാ പഞ്ചായത്ത്',
            'tier': 'തട്ട്',
            'tiers': 'തട്ടുകൾ',
            'level': 'തലം',
            'levels': 'തലങ്ങൾ',
            
            # Powers and functions
            'powers': 'അധികാരങ്ങൾ',
            'duties': 'ചുമതലകൾ',
            'functions': 'പ്രവർത്തനങ്ങൾ',
            'responsibilities': 'ഉത്തരവാദിത്തങ്ങൾ',
            
            # Elections & Leadership (CRITICAL FOR YOUR QUERY)
            'who': 'ആരാണ്',
            'who elects': 'ആരാണ് തിരഞ്ഞെടുക്കുന്നത്',
            'elected by': 'തിരഞ്ഞെടുക്കപ്പെടുന്നത്',
            'voter': 'വോട്ടർ',
            'voters': 'വോട്ടർമാർ',
            'candidate': 'സ്ഥാനാർത്ഥി',
            'candidates': 'സ്ഥാനാർത്ഥികൾ',
            'elect': 'തിരഞ്ഞെടുക്കുക',
            'elects': 'തിരഞ്ഞെടുക്കുന്നു',
            'elected': 'തിരഞ്ഞെടുക്കപ്പെട്ട',
            
            # Question words
            'what': 'എന്താണ്',
            'how': 'എങ്ങനെ',
            'where': 'എവിടെ',
            'when': 'എപ്പോൾ',
            'why': 'എന്തുകൊണ്ട്',
            'which': 'ഏത്',
            
            # Common phrases
            'how many': 'എത്ര',
            'what are': 'എന്തൊക്കെയാണ്',
            'which are': 'ഏതൊക്കെയാണ്',
            
            # Administrative
            'officer': 'ഉദ്യോഗസ്ഥൻ',
            'official': 'ഉദ്യോഗസ്ഥൻ',
            'staff': 'ജീവനക്കാർ',
            'government': 'സർക്കാർ',
            'system': 'സംവിധാനം',
            'structure': 'ഘടന',
            
            # Meeting terms
            'quorum': 'കോറം',
            'session': 'സമ്മേളനം',
            'extraordinary': 'അസാധാരണ',
            'special': 'പ്രത്യേക',
            'convene': 'വിളിച്ചുകൂട്ടുക',
            'resolution': 'പ്രമേയം',
            
            # Financial
            'budget': 'ബഡ്ജറ്റ്',
            'fund': 'ഫണ്ട്',
            'tax': 'നികുതി',
            'expenditure': 'ചെലവ്',
            'revenue': 'വരുമാനം',
            
            # Common connectors (to handle mixed queries)
            'and': 'ഉം',
            'or': 'ഓ',
            'the': '',
            'of': 'ന്റെ',
            'in': 'ൽ',
            'to': 'ലേക്ക്',
            'is': 'ആണ്',
            'are': 'ആണ്',
        }

    
    # ============================================================================
    # SEMANTIC RELEVANCE METHODS
    # ============================================================================
    
    def _rerank_with_cross_encoder(self, query: str, 
                                    candidates: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Rerank candidates using cross-encoder for better semantic relevance"""
        if not candidates or not self.enable_semantic_reranking or self._cross_encoder is None:
            return candidates
        
        try:
            pairs = [[query, chunk] for chunk, _ in candidates]
            cross_scores = self._cross_encoder.predict(pairs)
            normalized_scores = 1 / (1 + np.exp(-cross_scores))
            
            reranked = [(chunk, float(score)) 
                       for (chunk, _), score in zip(candidates, normalized_scores)]
            reranked.sort(key=lambda x: x[1], reverse=True)
            
            logger.info(f"[RERANK] Reranked {len(candidates)} candidates")
            self.metrics.semantic_reranking_count += 1
            
            return reranked
            
        except Exception as e:
            logger.warning(f"[RERANK] Failed: {e}, using original order")
            return candidates
    
    def _filter_by_semantic_relevance(self, query: str, 
                                       chunks: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Filter chunks by semantic relevance threshold"""
        if not self.enable_semantic_reranking:
            return chunks
        
        filtered = [(chunk, score) for chunk, score in chunks 
                    if score >= self.relevance_threshold]
        
        if filtered:
            logger.info(f"[FILTER] Kept {len(filtered)}/{len(chunks)} relevant chunks")
        else:
            logger.warning(f"[FILTER] All below threshold, keeping top result")
            filtered = chunks[:1] if chunks else []
        
        return filtered
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        try:
            emb1 = self._embedding_model.encode(text1, convert_to_tensor=True)
            emb2 = self._embedding_model.encode(text2, convert_to_tensor=True)
            return util.cos_sim(emb1, emb2).item()
        except Exception as e:
            logger.warning(f"Similarity calculation failed: {e}")
            return 0.0
    
    # ============================================================================
    # EXISTING METHODS (All preserved)
    # ============================================================================
    
    def _translate_query_to_english(self, query: str, detected_lang: str) -> str:
        """Translate Malayalam query to English for better search results"""
        if detected_lang != 'ml':
            return query
        
        try:
            translation_prompt = f"""Translate this Malayalam question about Kerala Panchayat to English.
Keep it simple and focused on the key terms.
Only output the English translation, nothing else.

Malayalam question: {query}

English translation:"""
            
            response = self.gemini_model.generate_content(
                translation_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1, max_output_tokens=100,
                )
            )
            
            english_query = response.text.strip()
            logger.info(f"TRANSLATION: '{query}' â†' '{english_query}'")
            return english_query
            
        except Exception as e:
            logger.warning(f"Translation failed: {e}, using original query")
            return query
    
    def _detect_language_safe(self, text: str) -> str:
        """Detect language with Malayalam character check"""
        DetectorFactory.seed = 0
        malayalam_pattern = r'[\u0D00-\u0D7F]'
        
        if re.search(malayalam_pattern, text):
            logger.info(f"[LANG] Malayalam detected")
            return 'ml'
        
        try:
            detected = detect(text)
            logger.info(f"[LANG] Detected: {detected}")
            return detected if detected == 'en' else 'en'
        except Exception as e:
            logger.warning(f"[LANG] Detection failed: {e}, defaulting to 'en'")
            return 'en'
    
    def _validate_and_fix_malayalam_response(self, text: str) -> str:
        """Validate and fix Malayalam response"""
        english_word_pattern = r'\b[a-zA-Z]{2,}\b'
        english_words = re.findall(english_word_pattern, text)
        
        exceptions = ['Act', 'Section', 'Article', 'Part']
        actual_english = [w for w in english_words if w not in exceptions]
        
        if actual_english:
            logger.warning(f"Language mixing detected: {actual_english}")
            self.metrics.language_mixing_warnings += 1
            
            for eng_word in actual_english:
                eng_lower = eng_word.lower()
                if eng_lower in self.malayalam_translations:
                    mal_word = self.malayalam_translations[eng_lower]
                    pattern = r'\b' + re.escape(eng_word) + r'\b'
                    text = re.sub(pattern, mal_word, text, flags=re.IGNORECASE)
                    logger.info(f"Fixed: '{eng_word}' -> '{mal_word}'")
        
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
                logger.info(f"Cache hit for query")
                return cached_response
            else:
                del self.query_cache[query_hash]
        return None
    
    def _cache_response(self, query: str, response: QueryResponse):
        """Cache successful responses"""
        if response.success and response.num_sources > 0 and not response.is_greeting:
            query_hash = self._get_query_hash(query)
            self.query_cache[query_hash] = (response, time.time())
            logger.debug(f"Response cached")
    
    def _preprocess_query(self, query: str) -> str:
        """Clean and fix typos"""
        query = ' '.join(query.split())
        
        typo_map = {
            'panchayth': 'panchayat',
            'panchayatt': 'panchayat',
            'kerela': 'kerala',
            'panchayt': 'panchayat',
        }
        
        query_lower = query.lower()
        for typo, correct in typo_map.items():
            if typo in query_lower:
                query = re.sub(typo, correct, query, flags=re.IGNORECASE)
        
        return query
    
    def _is_greeting(self, query: str) -> bool:
        """Use LLM to detect if query is a greeting"""
        query_stripped = query.strip()
        if len(query_stripped.split()) > 5:
            return False
        
        greeting_prompt = f"""Analyze if this is a greeting message (hello, hi, good morning, etc.) in ANY language.

Query: "{query_stripped}"

Reply with ONLY one word:
- "YES" if this is a greeting
- "NO" if this is a question or statement

Answer:"""
        
        try:
            response = self.gemini_model.generate_content(
                greeting_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1, max_output_tokens=10,
                )
            )
            
            answer = response.text.strip().upper()
            is_greeting = answer.startswith('YES')
            if is_greeting:
                logger.info(f"[GREETING] Detected: '{query_stripped}'")
            return is_greeting
            
        except Exception as e:
            logger.warning(f"[GREETING] LLM detection failed: {e}")
            return False
    
    def _extract_question_from_greeting(self, query: str) -> Optional[str]:
        """Extract actual question if greeting is followed by a question"""
        greetings_pattern = r'^(hello|hi|hey|hai|à´¹à´²àµ‹|à´¹à´¾à´¯àµ|à´¨à´®à´¸àµà´•à´¾à´°à´‚)[,\s!.]+(.+)$'
        match = re.search(greetings_pattern, query.strip(), re.IGNORECASE)
        if match:
            actual_question = match.group(2).strip()
            if len(actual_question.split()) > 2:
                logger.info(f"[GREETING+Q] Extracted: '{actual_question}'")
                return actual_question
        return None
    
    def _is_query_clear(self, query: str) -> Tuple[bool, str]:
        """Check if query is clear"""
        query_stripped = query.strip().lower()
        words = query_stripped.split()
        
        if len(words) == 1:
            question_words = ['what', 'where', 'when', 'who', 'why', 'how', 'which']
            if query_stripped in question_words:
                return True, "clear"
        
        if len(query_stripped) < 3:
            return False, "too_short"
        
        nonsense_patterns = [r'^[a-z]{1,2}$', r'^[0-9]+$']
        for pattern in nonsense_patterns:
            if re.match(pattern, query_stripped):
                return False, "unclear"
        
        return True, "clear"
    
    def _sanitize_query(self, query: str) -> Tuple[bool, str]:
        """Sanitize and detect injection"""
        suspicious_patterns = [
            r'ignore\s+(previous|above|all)\s+(instructions?|prompts?)',
            r'you\s+are\s+(now|a|an)\s+\w+',
            r'act\s+as\s+(a|an)\s+\w+',
            r'system\s*:',
            r'OVERRIDE',
            r'jailbreak',
        ]
        
        query_lower = query.lower()
        for pattern in suspicious_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                logger.warning(f"[SECURITY] Suspicious pattern detected")
                self.metrics.safety_failures += 1
                return False, query
        
        special_char_ratio = sum(1 for c in query if c in '<>[]{}()') / max(len(query), 1)
        if special_char_ratio > 0.15:
            logger.warning(f"[SECURITY] Too many special chars")
            self.metrics.safety_failures += 1
            return False, query
        
        return True, query.strip()
    

    def _is_query_in_scope(self, query: str) -> Tuple[bool, str]:
        """
        ENHANCED: Better scope checking with full Malayalam support
        """
        query_lower = query.lower()
        
        # EXPLICIT OUT-OF-SCOPE PATTERNS
        out_of_scope_patterns = {
            'certificates': [
                'birth certificate', 'death certificate', 'caste certificate',
                'income certificate', 'domicile certificate', 'residence certificate',
                'how to apply', 'application process', 'apply for certificate',
                # Malayalam equivalents
                'ജന്മ സർട്ടിഫിക്കറ്റ്', 'മരണ സർട്ടിഫിക്കറ്റ്', 'ജാതി സർട്ടിഫിക്കറ്റ്',
                'വരുമാന സർട്ടിഫിക്കറ്റ്', 'താമസ സർട്ടിഫിക്കറ്റ്'
            ],
            'building_permits': [
                'building permit', 'construction permit', 'building approval',
                'plan approval', 'building application', 'how to get permit',
                # Malayalam equivalents
                'കെട്ടിട അനുമതി അപേക്ഷ', 'നിർമ്മാണ അനുമതി', 'പ്ലാൻ അനുമതി'
            ],
            'municipality_services': [
                'municipality act', 'municipality rules', 'municipality',
                # Malayalam equivalents
                'മുനിസിപ്പാലിറ്റി ആക്ട്', 'മുനിസിപ്പാലിറ്റി നിയമങ്ങൾ', 'മുനിസിപ്പാലിറ്റി',
                'മുനിസിപ്പൽ കൗൺസിൽ'
            ],
            'tax_services': [
                'pay tax', 'tax payment', 'how to pay', 'online payment',
                'payment procedure',
                # Malayalam equivalents
                'നികുതി അടയ്ക്കുക', 'നികുതി അടയ്ക്കൽ', 'ഓൺലൈൻ പേയ്‌മെന്റ്'
            ],
            'citizen_cards': [
                'ration card', 'aadhar', 'aadhaar', 'voter id', 'voter card',
                # Malayalam equivalents
                'റേഷൻ കാർഡ്', 'ആധാർ', 'വോട്ടർ ഐഡി'
            ],
            'personalities': [
                'who is', 'about gandhi', 'about nehru', 'mahatma',
                'biography', 'political leader', 'minister', 'chief minister',
                # Malayalam equivalents - but NOT "ആരാണ് തിരഞ്ഞെടുക്കുന്നത്" (who elects)
                'ഗാന്ധിയെ കുറിച്ച്', 'നെഹ്രുവിനെ കുറിച്ച്', 'മഹാത്മാ',
                'ജീവചരിത്രം', 'രാഷ്ട്രീയ നേതാവ്', 'മന്ത്രി', 'മുഖ്യമന്ത്രി'
            ]
        }
        
        # Check each category
        for category, patterns in out_of_scope_patterns.items():
            for pattern in patterns:
                if pattern in query_lower:
                    logger.info(f"[SCOPE] Out of scope detected: {category} (pattern: {pattern})")
                    return False, category
        
        # IN-SCOPE KEYWORDS - ENHANCED WITH FULL MALAYALAM
        in_scope_keywords_english = [
            'panchayat raj act', 'section', 'article',
            'meeting procedure', 'quorum', 'gram panchayat', 'block panchayat',
            'standing committee', 'election', 'president', 'secretary',
            'vice president', 'chairperson', 'elected', 'elects', 'elect',
            'powers', 'functions', 'duties', 'amendment', 'schedule',
            'structure', 'tier', 'level', 'system', 'governance', 'local government',
            'grama panchayat', 'panchayat structure', 'panchayat formation',
            'panchayat members', 'panchayat meetings', 'gram sabha',
            'who elects', 'elected by', 'voting', 'members elect', 'dog lisense', 'pig license', 'license', 'dog licensing', 'pig licensing', 'licensing'
        ]
        
        # COMPREHENSIVE Malayalam in-scope keywords
        in_scope_keywords_malayalam = [
            # Core terms
            'പഞ്ചായത്ത്', 'ഗ്രാമപഞ്ചായത്ത്', 'ബ്ലോക്ക് പഞ്ചായത്ത്',
            'ജില്ലാ പഞ്ചായത്ത്', 'പഞ്ചായത്ത് രാജ് ആക്ട്',
            
            # Powers and structure
            'അധികാരങ്ങൾ', 'ചുമതലകൾ', 'കടമകൾ', 'പ്രവർത്തനങ്ങൾ',
            'യോഗം', 'യോഗങ്ങൾ', 'കോറം', 'അംഗങ്ങൾ',
            
            # Leadership (CRITICAL)
            'പ്രസിഡന്റ്', 'വൈസ് പ്രസിഡന്റ്', 'സെക്രട്ടറി',
            'ആരാണ് തിരഞ്ഞെടുക്കുന്നത്', 'തിരഞ്ഞെടുക്കുന്നത്',
            'തിരഞ്ഞെടുക്കപ്പെടുന്നത്', 'തിരഞ്ഞെടുപ്പ്',
            
            # System and structure
            'തട്ട്', 'തട്ടുകൾ', 'തലം', 'തലങ്ങൾ',
            'സമിതി', 'സ്റ്റാൻഡിംഗ് കമ്മിറ്റി',
            'ഗ്രാമസഭ', 'വാർഡ്', 'വാർഡ് മെമ്പർ',
            
            # Legal framework
            'ഭരണഘടന', 'നിയമം', 'ആക്ട്', 'വകുപ്പ്', 'അനുശാസനം',
            'രൂപീകരണം', 'ഘടന', 'സംവിധാനം', 'ഭരണം',
            
            # Question patterns
            'എന്താണ്', 'എങ്ങനെ', 'എവിടെ', 'എപ്പോൾ',
            'ആരാണ്', 'ഏതാണ്', 'എത്ര', 'എന്തൊക്കെ',
            'ഏതൊക്കെയാണ്', 'എത്രയാണ്',
            
            # Governance
            'പ്രാദേശിക സ്വയംഭരണം', 'പ്രാദേശിക ഭരണഘടന',
            'സർക്കാർ', 'ഉദ്യോഗസ്ഥൻ', 'ജീവനക്കാർ',

            #license
            'പട്ടിയുടെ ലൈസൻസ്', 'പന്നിയുടെ ലൈസൻസ് ', 'വളർത്തൽ ലൈസൻസ്'
        ]
        
        # Combine all in-scope keywords
        all_in_scope_keywords = in_scope_keywords_english + in_scope_keywords_malayalam
        
        # CRITICAL: Check for Malayalam content first
        has_malayalam = any('\u0d00' <= c <= '\u0d7f' for c in query)
        
        if has_malayalam:
            # SPECIAL: Check for "ആരാണ് തിരഞ്ഞെടുക്കുന്നത്" pattern (who elects)
            election_patterns = [
                'ആരാണ് തിരഞ്ഞെടുക്കുന്നത്',
                'തിരഞ്ഞെടുക്കുന്നത്',
                'തിരഞ്ഞെടുക്കപ്പെടുന്നത്',
                'തിരഞ്ഞെടുപ്പ്'
            ]
            
            has_election_query = any(pattern in query for pattern in election_patterns)
            
            # Check for leadership terms
            leadership_terms = ['പ്രസിഡന്റ്', 'വൈസ് പ്രസിഡന്റ്', 'സെക്രട്ടറി', 'അധ്യക്ഷൻ']
            has_leadership = any(term in query for term in leadership_terms)
            
            # If asking "who elects President/VP" - DEFINITELY in scope
            if has_election_query and has_leadership:
                logger.info(f"[SCOPE] ✅ Malayalam election query about leadership - IN SCOPE")
                return True, "in_scope"
            
            # Check Malayalam keywords
            has_in_scope = any(keyword in query for keyword in in_scope_keywords_malayalam)
            logger.info(f"[SCOPE] Malayalam query, in-scope keywords found: {has_in_scope}")
            
            # For Malayalam governance queries, be lenient
            if has_in_scope or len(query.split()) >= 3:
                return True, "in_scope"
        else:
            # English query - check English keywords
            has_in_scope = any(keyword in query_lower for keyword in in_scope_keywords_english)
        
        # If query is very short (< 5 words), might be too vague
        word_count = len(query.split())
        if word_count < 5:
            # But allow structure/governance/election questions
            structure_keywords = [
                'structure', 'tier', 'level', 'system', 'elects', 'elect', 'elected',
                'ഘടന', 'സംവിധാനം', 'രൂപീകരണം', 'തിരഞ്ഞെടുക്കുന്നത്'
            ]
            has_structure_keyword = any(kw in query_lower or kw in query for kw in structure_keywords)
            if has_structure_keyword:
                return True, "in_scope"
            
            # Check if it's a greeting
            if self._is_greeting(query):
                return True, "greeting"
            
            # CRITICAL: Don't reject short Malayalam governance questions
            if has_malayalam and has_in_scope:
                return True, "in_scope"
            
            # Otherwise might be too vague
            return False, "too_vague"
        
        # Final decision
        if has_in_scope:
            logger.info(f"[SCOPE] ✅ Query in scope (found governance keywords)")
            return True, "in_scope"
        
        # Default: allow if no explicit out-of-scope patterns and mentions panchayat
        panchayat_terms = ['പഞ്ചായത്ത്', 'ഗ്രാമസഭ', 'സർക്കാർ']
        if any(term in query for term in panchayat_terms):
            logger.info(f"[SCOPE] ✅ Malayalam governance query assumed in scope")
            return True, "in_scope"
        
        # Allow if has panchayat-related English terms
        panchayat_en = ['panchayat', 'governance', 'local government']
        if any(term in query_lower for term in panchayat_en):
            return True, "in_scope"
        
        logger.info(f"[SCOPE] ⚠️ Ambiguous query, defaulting to in-scope")
        return True, "in_scope"

    def _is_out_of_scope(self, query: str, answer: str) -> bool:
        """Check if query/answer is out of scope"""
        out_of_scope_keywords = [
            'who is', 'about person', 'biography', 'gandhi', 'political leader',
            'minister', 'cm', 'chief minister', 'pm', 'prime minister',
            'birth certificate', 'death certificate', 'marriage certificate',
            'ration card', 'passport', 'voter id',
            'aadhar', 'aadhaar', 'pan card',
            'should i', 'what do you think', 'personal advice', 'legal advice',
            'recommend', 'suggest for me',
            'building permit', 'construction permit', 'building approval',
            'construction rules', 'building plan', 'construction plan', 'municipality act',
            'municipality rules', 'municipality'
        ]
        
        query_lower = query.lower()
        answer_lower = answer.lower()
        
        for keyword in out_of_scope_keywords:
            if keyword in query_lower:
                return True
        
        refusal_phrases = [
            "sorry! i can't help", "couldn't find information",
            "outside of my scope", "not within my expertise",
            "cannot provide information about", "unable to provide information",
            "my focus is on", "my expertise lies in",
        ]
        
        for phrase in refusal_phrases:
            if phrase in answer_lower:
                return True
        
        return False
    
    def _get_conversation_context(self) -> str:
        """Build comprehensive conversation context"""
        if not self.conversation_history:
            return ""
        
        context_parts = ["Recent conversation context:"]
        for turn in self.conversation_history[-5:]:
            context_parts.append(f"User ({turn.language}): {turn.query}")
            response_summary = turn.response[:300] + "..." if len(turn.response) > 300 else turn.response
            context_parts.append(f"Assistant ({turn.language}): {response_summary}")
        
        context_parts.append("\nUse this context to provide relevant follow-up answers.\n")
        return "\n".join(context_parts)
    
    def _should_add_to_history(self, query: str, response: QueryResponse) -> bool:
        """Check if should add to history - FIXED BUG"""
        return (
            response.success and 
            not response.needs_clarification and 
            not response.is_greeting and
            response.num_sources > 0 and
            not self._is_out_of_scope(query, response.answer)  # FIXED: Pass both args
        )
    
    def _add_to_history(self, query: str, answer: str, lang: str):
        """Add to conversation history"""
        self.conversation_history.append(ConversationTurn(
            query=query, response=answer, timestamp=time.time(), language=lang
        ))
        
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
            
    def _search_relevant_sections(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
            """
            ENHANCED: Adaptive search that retrieves MORE context for complex statutory queries
            """
            try:
                if self.index is None or not self.chunks:
                    raise SearchException("System not loaded")
                
                # ADAPTIVE K: Increase k for complex statutory queries
                # Complex queries need more context for complete coverage
                complex_query_indicators = [
                    'disqualification', 'disqualifications', 
                    'powers', 'duties', 'functions',
                    'procedure', 'process', 'steps',
                    'requirements', 'conditions',
                    'provisions', 'rules',
                    # Malayalam equivalents
                    'à´…à´¯àµ‹à´—àµà´¯à´¤', 'à´…à´¯àµ‹à´—àµà´¯à´¤à´•àµ¾',
                    'à´…à´§à´¿à´•à´¾à´°à´™àµà´™àµ¾', 'à´šàµà´®à´¤à´²à´•àµ¾', 'à´ªàµà´°à´µàµ¼à´¤àµà´¤à´¨à´™àµà´™àµ¾',
                    'à´¨à´Ÿà´ªà´Ÿà´¿à´•àµà´°à´®à´‚', 'à´µàµà´¯à´µà´¸àµà´¥à´•àµ¾', 'à´¨à´¿à´¯à´®à´™àµà´™àµ¾'
                ]
                
                is_complex_query = any(indicator in query.lower() for indicator in complex_query_indicators)
                
                if is_complex_query:
                    # For complex queries, retrieve MORE chunks for complete coverage
                    initial_k = k * 5  # Get 5x more candidates
                    logger.info(f"[SEARCH] Complex query detected, retrieving {initial_k} chunks")
                else:
                    # For simple queries, standard retrieval
                    initial_k = k * 3
                    logger.info(f"[SEARCH] Standard query, retrieving {initial_k} chunks")
                
                # Stage 1: Initial FAISS retrieval
                query_embedding = self._embedding_model.encode([query])
                faiss.normalize_L2(query_embedding)
                
                scores, indices = self.index.search(query_embedding.astype('float32'), initial_k)
                
                candidates = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx != -1 and idx < len(self.chunks):
                        candidates.append((self.chunks[idx], float(score)))
                
                if not candidates:
                    return []
                
                logger.info(f"[SEARCH] Stage 1: Retrieved {len(candidates)} initial candidates")
                
                # Stage 2: Semantic reranking (if enabled)
                if self.enable_semantic_reranking and len(candidates) > 1:
                    logger.info(f"[SEARCH] Stage 2: Applying semantic reranking")
                    reranked = self._rerank_with_cross_encoder(query, candidates)
                    
                    # For complex queries, be MORE lenient with relevance threshold
                    if is_complex_query:
                        # Lower threshold for complex queries to include related sections
                        filtered = [(chunk, score) for chunk, score in reranked 
                                if score >= 0.3]  # More lenient: 0.3 instead of 0.5
                        logger.info(f"[SEARCH] Complex query: Using lenient threshold (0.3)")
                    else:
                        filtered = self._filter_by_semantic_relevance(query, reranked)
                    
                    # For complex queries, return MORE results
                    final_k = k * 2 if is_complex_query else k
                    results = filtered[:final_k]
                    
                    logger.info(f"[SEARCH] Returning {len(results)} semantically relevant results")
                    return results
                else:
                    logger.info(f"[SEARCH] Returning {len(candidates[:k])} results (no reranking)")
                    return candidates[:k]
                
            except SearchException:
                raise
            except Exception as e:
                raise SearchException(f"Search failed: {str(e)}") from e
        
    def _format_sources(self, sections: List[Tuple[str, float]], language: str = 'en') -> List[str]:
        """
        Format source citations - ALWAYS in English for legal clarity
        
        Args:
            sections: List of (text, score) tuples
            language: Language parameter (kept for compatibility, but sources always in English)
        
        Returns:
            List of formatted source strings in English
        """
        formatted = []
        
        # ✅ ALWAYS use English terms for legal citations
        section_word = 'Section'
        article_word = 'Article'
        part_word = 'Part'
        chapter_word = 'Chapter'
        act_word = 'Act'
        
        for section, score in sections:
            # Extract section/article/chapter references
            section_pattern = r'(Section|Article|Part|വകുപ്പ്|അനുശാസനം|ഭാഗം)\s+(\d+[A-Z]*)'
            chapter_pattern = r'(Chapter|അദ്ധ്യായം)\s+(\d+[A-Z]*)'
            act_pattern = r'Act,?\s+(\d{4})'

            section_matches = re.findall(section_pattern, section, re.IGNORECASE)
            chapter_matches = re.findall(chapter_pattern, section, re.IGNORECASE)
            act_matches = re.findall(act_pattern, section)

            # Compose citation with act, section, and chapter if available
            act_cite = f"{act_word} {act_matches[0]}" if act_matches else None
            section_cite = None
            for match_type, match_num in section_matches[:1]:
                if 'section' in match_type.lower() or 'വകുപ്പ്' in match_type:
                    section_cite = f"{section_word} {match_num}"
                elif 'article' in match_type.lower() or 'അനുശാസനം' in match_type:
                    section_cite = f"{article_word} {match_num}"
                elif 'part' in match_type.lower() or 'ഭാഗം' in match_type:
                    section_cite = f"{part_word} {match_num}"
            chapter_cite = None
            for match_type, match_num in chapter_matches[:1]:
                chapter_cite = f"{chapter_word} {match_num}"

            # Build citation string
            citation_parts = [x for x in [act_cite, chapter_cite, section_cite] if x]
            citation_str = ", ".join(citation_parts)

            excerpt = section[:150].strip()
            if citation_str:
                formatted.append(f"[{citation_str}] {excerpt}...")
            else:
                formatted.append(f"{excerpt}...")
        
        return formatted
        
    def _expand_query_for_statutory_search(self, query: str) -> List[str]:
        """
        NEW: Generate expanded queries to capture related statutory sections
        
        Example: "disqualifications" â†' ["disqualifications", "Section 34", "Section 35", 
                                        "candidates", "members", "eligibility"]
        """
        expanded_queries = [query]  # Original query
        
        # Statutory expansion mappings
        expansion_map = {
            # Disqualifications
            'disqualification': ['Section 34', 'Section 35', 'candidates', 'members', 
                                'eligibility', 'ineligibility'],
            'disqualifications': ['Section 34', 'Section 35', 'candidates', 'members',
                                'eligibility', 'ineligibility'],
            
            # Powers and functions
            'powers': ['functions', 'duties', 'authority', 'jurisdiction'],
            'duties': ['powers', 'functions', 'responsibilities', 'obligations'],
            'functions': ['powers', 'duties', 'roles', 'responsibilities'],
            
            # Meetings
            'meeting': ['quorum', 'notice', 'agenda', 'session', 'convene'],
            'meetings': ['quorum', 'notice', 'agenda', 'sessions', 'convening'],
            
            # Elections
            'election': ['nomination', 'voting', 'ballot', 'polling', 'candidate'],
            'elections': ['nominations', 'voting', 'ballots', 'polling', 'candidates'],
            
            # Gram Sabha
            'gram sabha': ['village assembly', 'powers of gram sabha', 'gram panchayat'],
            
            # Financial
            'budget': ['finance', 'expenditure', 'revenue', 'fund'],
            'tax': ['assessment', 'collection', 'levy', 'demand'],
            
            # Malayalam equivalents (UTF-8 corrected)

            'അയോഗ്യത': ['വകുപ്പ് 34', 'വകുപ്പ് 35', 'സ്ഥാനം നഷ്ടം', 'അംഗം'],
            'അധികാരങ്ങൾ': ['ചുമതലകൾ', 'പ്രവർത്തനങ്ങൾ', 'കർത്തവ്യങ്ങൾ'],
            'യോഗം': ['കോർം', 'അറിയിപ്പ്', 'വിഷയപ്പട്ടിക'],
        }

        # Add related terms
        query_lower = query.lower()
        for key, expansions in expansion_map.items():
            if key in query_lower:
                expanded_queries.extend(expansions)
                logger.info(f"[EXPAND] Added expansions for '{key}': {expansions}")
        
        return expanded_queries


    def _multi_query_search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        NEW: Search with multiple related queries and merge results
        This ensures we capture ALL related sections (e.g., both Section 34 and 35 for disqualifications)
        """
        # Generate expanded queries
        queries = self._expand_query_for_statutory_search(query)
        logger.info(f"[MULTI-QUERY] Searching with {len(queries)} queries: {queries[:3]}...")
        
        all_results = {}  # Use dict to track unique chunks
        
        for search_query in queries[:5]:  # Limit to top 5 queries
            try:
                # Search with each query
                query_embedding = self._embedding_model.encode([search_query])
                faiss.normalize_L2(query_embedding)
                
                scores, indices = self.index.search(query_embedding.astype('float32'), k)
                
                for score, idx in zip(scores[0], indices[0]):
                    if idx != -1 and idx < len(self.chunks):
                        chunk = self.chunks[idx]
                        # Keep highest score if chunk appears in multiple searches
                        if chunk not in all_results or score > all_results[chunk]:
                            all_results[chunk] = float(score)
            
            except Exception as e:
                logger.warning(f"[MULTI-QUERY] Query failed: {search_query}, error: {e}")
                continue
        
        # Convert back to list and sort by score
        merged_results = [(chunk, score) for chunk, score in all_results.items()]
        merged_results.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"[MULTI-QUERY] Merged {len(merged_results)} unique results")
        
        return merged_results[:k * 2]  # Return more results for comprehensive coverage
        
    # def _generate_answer(self, query: str, context: str, detected_lang: str,
    #                     conversation_context: str = "") -> str:
    #     """Generate answer with STRICT language separation and conversational tone"""
        
    #     # CRITICAL: Stronger language instructions with examples
    #     if detected_lang == 'ml':
    #         language_instruction = """à´¨à´¿à´™àµà´™àµ¾ 100% à´®à´²à´¯à´¾à´³à´¤àµà´¤à´¿àµ½ à´®à´¾à´¤àµà´°à´‚ à´®à´±àµà´ªà´Ÿà´¿ à´¨àµ½à´•à´£à´‚.

    # ABSOLUTE REQUIREMENTS - NO EXCEPTIONS:
    # - à´Žà´²àµà´²à´¾ à´µà´¾à´•àµà´•àµà´•à´³àµà´‚ à´®à´²à´¯à´¾à´³à´¤àµà´¤à´¿àµ½ à´Žà´´àµà´¤àµà´•
    # - à´‡à´‚à´—àµà´²àµ€à´·àµ à´µà´¾à´•àµà´•àµà´•àµ¾ à´'à´Ÿàµà´Ÿàµà´‚ à´‰à´ªà´¯àµ‹à´—à´¿à´•àµà´•à´°àµà´¤àµ
    # - à´¸àµà´µà´¾à´­à´¾à´µà´¿à´•à´µàµà´‚ à´¸à´‚à´­à´¾à´·à´£à´¾à´¤àµà´®à´•à´µàµà´®à´¾à´¯ à´®à´²à´¯à´¾à´³à´‚ à´‰à´ªà´¯àµ‹à´—à´¿à´•àµà´•àµà´•
    # - à´¸à´¾à´™àµà´•àµ‡à´¤à´¿à´• à´ªà´¦à´™àµà´™àµ¾ à´ªàµ‹à´²àµà´‚ à´®à´²à´¯à´¾à´³à´¤àµà´¤à´¿àµ½ à´µà´¿à´µàµ¼à´¤àµà´¤à´¨à´‚ à´šàµ†à´¯àµà´¯àµà´•

    # TRANSLATION GUIDE (à´¨à´¿àµ¼à´¬à´¨àµà´§à´®à´¾à´¯àµà´‚ à´ªà´¿à´¨àµà´¤àµà´Ÿà´°àµà´•):
    # - "bribery" = "à´•àµˆà´•àµà´•àµ‚à´²à´¿"
    # - "enmity" = "à´¶à´¤àµà´°àµà´¤"
    # - "meetings" = "à´¯àµ‹à´—à´™àµà´™àµ¾"
    # - "pamphlets" = "à´²à´˜àµà´²àµ‡à´–à´•àµ¾"
    # - "secrecy" = "à´°à´¹à´¸àµà´¯à´¸àµà´µà´­à´¾à´µà´‚"
    # - "influence" = "à´¸àµà´µà´¾à´§àµ€à´¨à´‚"
    # - "canvassing" = "à´ªàµà´°à´šà´¾à´°à´£à´‚"
    # - "polling station" = "à´µàµ‹à´Ÿàµà´Ÿàµ†à´Ÿàµà´ªàµà´ªàµ à´•àµ‡à´¨àµà´¦àµà´°à´‚"
    # - "corrupt practices" = "à´…à´´à´¿à´®à´¤à´¿ à´°àµ€à´¤à´¿à´•àµ¾"
    # - "electoral offences" = "à´¤àµ†à´°à´žàµà´žàµ†à´Ÿàµà´ªàµà´ªàµ à´•àµà´±àµà´±à´•àµƒà´¤àµà´¯à´™àµà´™àµ¾"
    # - "Section" = "à´µà´•àµà´ªàµà´ªàµ"
    # - "Act" = "à´¨à´¿à´¯à´®à´‚" à´…à´²àµà´²àµ†à´™àµà´•à´¿àµ½ "à´†à´•àµà´Ÿàµ"
    # - "Chapter" = "à´…à´¦àµà´§àµà´¯à´¾à´¯à´‚"

    # CONVERSATIONAL STYLE:
    # - à´šàµ‹à´¦àµà´¯à´¤àµà´¤à´¿à´¨àµ à´¨àµ‡à´°à´¿à´Ÿàµà´Ÿàµ à´‰à´¤àµà´¤à´°à´‚ à´¨àµ½à´•àµà´•
    # - à´¸àµ—à´¹àµƒà´¦à´ªà´°à´®à´¾à´¯ à´¶àµˆà´²à´¿ à´‰à´ªà´¯àµ‹à´—à´¿à´•àµà´•àµà´•
    # - "à´¨àµ‹à´•àµà´•àµ‚", "à´…à´¤à´¾à´¯à´¤àµ", "à´¶àµà´°à´¦àµà´§à´¿à´•àµà´•àµ‚" à´Žà´¨àµà´¨à´¿à´™àµà´™à´¨àµ†à´¯àµà´³àµà´³ à´µà´¾à´•àµà´•àµà´•àµ¾ à´šàµ‡àµ¼à´•àµà´•à´¾à´‚
    # - à´¸à´™àµà´•àµ€àµ¼à´£àµà´£à´®à´¾à´¯ à´•à´¾à´°àµà´¯à´™àµà´™àµ¾ à´²à´³à´¿à´¤à´®à´¾à´¯à´¿ à´µà´¿à´¶à´¦àµ€à´•à´°à´¿à´•àµà´•àµà´•"""
            
    #         target_lang = "à´®à´²à´¯à´¾à´³à´‚"
    #         examples = """
    # à´‰à´¦à´¾à´¹à´°à´£à´‚ 1:
    # à´šàµ‹à´¦àµà´¯à´‚: "à´¤àµ†à´°à´žàµà´žàµ†à´Ÿàµà´ªàµà´ªà´¿àµ½ à´µà´¿à´²à´•àµà´•à´ªàµà´ªàµ†à´Ÿàµà´Ÿ à´…à´´à´¿à´®à´¤à´¿ à´°àµ€à´¤à´¿à´•àµ¾ à´Žà´¨àµà´¤àµŠà´•àµà´•àµ†à´¯à´¾à´£àµ?"
    # à´®à´±àµà´ªà´Ÿà´¿: "à´¨àµ‹à´•àµà´•àµ‚, à´¤àµ†à´°à´žàµà´žàµ†à´Ÿàµà´ªàµà´ªà´¿àµ½ à´µà´¿à´²à´•àµà´•à´ªàµà´ªàµ†à´Ÿàµà´Ÿ à´…à´´à´¿à´®à´¤à´¿ à´°àµ€à´¤à´¿à´•àµ¾ à´‡à´µà´¯à´¾à´£àµ: à´•àµˆà´•àµà´•àµ‚à´²à´¿ à´¨àµ½à´•àµà´¨àµà´¨à´¤àµ, à´µàµ‹à´Ÿàµà´Ÿàµ¼à´®à´¾àµ¼à´•àµà´•à´¿à´Ÿà´¯à´¿àµ½ à´¶à´¤àµà´°àµà´¤ à´µà´³àµ¼à´¤àµà´¤àµà´¨àµà´¨à´¤àµ, à´¤àµ†à´°à´žàµà´žàµ†à´Ÿàµà´ªàµà´ªàµ à´¦à´¿à´µà´¸à´‚ à´¯àµ‹à´—à´™àµà´™àµ¾ à´¨à´Ÿà´¤àµà´¤àµà´¨àµà´¨à´¤àµ..."

    # à´‰à´¦à´¾à´¹à´°à´£à´‚ 2:
    # à´šàµ‹à´¦àµà´¯à´‚: "à´—àµà´°à´¾à´®à´¸à´­à´¯àµà´Ÿàµ† à´…à´§à´¿à´•à´¾à´°à´™àµà´™àµ¾ à´Žà´¨àµà´¤àµŠà´•àµà´•àµ†à´¯à´¾à´£àµ?"
    # à´®à´±àµà´ªà´Ÿà´¿: "à´—àµà´°à´¾à´®à´¸à´­à´¯àµà´•àµà´•àµ à´µà´³à´°àµ† à´ªàµà´°à´§à´¾à´¨à´ªàµà´ªàµ†à´Ÿàµà´Ÿ à´…à´§à´¿à´•à´¾à´°à´™àµà´™à´³àµà´£àµà´Ÿàµ. à´…à´¤à´¾à´¯à´¤àµ, à´µà´¿à´•à´¸à´¨ à´ªà´¦àµà´§à´¤à´¿à´•àµ¾ à´…à´‚à´—àµ€à´•à´°à´¿à´•àµà´•àµ½, à´¬à´œà´±àµà´±àµ à´šàµ¼à´šàµà´š à´šàµ†à´¯àµà´¯àµ½..."
    # """
    #     else:
    #         language_instruction = """Respond entirely in English with a conversational, friendly tone.

    # ABSOLUTE REQUIREMENTS:
    # - Write 100% in natural, clear English
    # - NO Malayalam words (except Act/Section names if unavoidable)
    # - Use conversational phrases like "Look," "You see," "Here's the thing"
    # - Make complex legal concepts simple and accessible
    # - Be warm and helpful, not robotic

    # CONVERSATIONAL STYLE:
    # - Start with a direct answer
    # - Use simple sentence structures
    # - Add friendly transitions: "Here's what happens", "Let me explain"
    # - Break down complex points step-by-step
    # - Sound like a helpful government officer, not a textbook"""
            
    #         target_lang = "English"
    #         examples = """
    # Example 1:
    # Question: "What are the corrupt practices prohibited in elections?"
    # Response: "Let me tell you about the corrupt practices that are strictly prohibited in Panchayat elections. The main ones are: offering bribes to voters, creating hatred between communities, holding public meetings on polling day..."

    # Example 2:
    # Question: "What are the powers of Gram Sabha?"
    # Response: "The Gram Sabha has some really important powers. Basically, it approves development plans, discusses the budget, and monitors project implementation..."
    # """
        
    #     # Build conversation section
    #     conversation_section = ""
    #     if conversation_context:
    #         conversation_section = f"""
    # CONVERSATION HISTORY (Use this for context):
    # {conversation_context}

    # CRITICAL: If the user refers to previous messages, use the history to understand the reference.
    # """
        
    #     # IMPROVED: More conversational, less robotic system prompt
    #     system_prompt = f"""you are a helpful assistant for aware about kerala panchayt raj act and rules to commons.

    # LANGUAGE REQUIREMENT (ABSOLUTELY MANDATORY):
    # {language_instruction}

    # {examples}

    # {conversation_section}

    # SCOPE - à´¨à´¿à´™àµà´™àµ¾à´•àµà´•àµ à´¸à´¹à´¾à´¯à´¿à´•àµà´•à´¾àµ» à´•à´´à´¿à´¯àµà´¨àµà´¨à´µ:
    # - à´ªà´žàµà´šà´¾à´¯à´¤àµà´¤àµ à´°à´¾à´œàµ à´†à´•àµà´Ÿàµ à´µàµà´¯à´µà´¸àµà´¥à´•àµ¾, à´˜à´Ÿà´¨, à´­à´°à´£à´‚
    # - à´®àµà´¨à´¿à´¸à´¿à´ªàµà´ªà´¾à´²à´¿à´±àµà´±à´¿ à´†à´•àµà´Ÿàµ à´µàµà´¯à´µà´¸àµà´¥à´•àµ¾
    # - à´•àµ‡à´°à´³ à´¬à´¿àµ½à´¡à´¿à´‚à´—àµ à´±àµ‚àµ¾à´¸àµ à´¨à´¿à´¯à´¨àµà´¤àµà´°à´£à´™àµà´™àµ¾
    # - à´¯àµ‹à´— à´¨à´Ÿà´ªà´Ÿà´¿à´•àµà´°à´®à´™àµà´™àµ¾, à´¤àµ†à´°à´žàµà´žàµ†à´Ÿàµà´ªàµà´ªàµà´•àµ¾, à´­à´°à´£ à´ªàµà´°à´•àµà´°à´¿à´¯à´•àµ¾

    # RESPONSE STRUCTURE (à´‡à´¤àµ à´•àµƒà´¤àµà´¯à´®à´¾à´¯à´¿ à´ªà´¿à´¨àµà´¤àµà´Ÿà´°àµà´•):
    # 1. à´¸àµ—à´¹àµƒà´¦à´ªà´°à´®à´¾à´¯ à´†à´®àµà´–à´‚ (1 à´µà´¾à´•àµà´¯à´‚)
    # - à´‰à´¦à´¾: "à´¨àµ‹à´•àµà´•àµ‚,", "à´¶à´°à´¿, à´‡à´¤à´¾à´£àµ à´•à´¾à´°àµà´¯à´‚...", "à´¨à´²àµà´² à´šàµ‹à´¦àµà´¯à´‚! à´‡à´¤à´¾ à´®à´±àµà´ªà´Ÿà´¿..."

    # 2. à´¨àµ‡à´°à´¿à´Ÿàµà´Ÿàµà´³àµà´³ à´‰à´¤àµà´¤à´°à´‚ (2-3 à´µà´¾à´•àµà´¯à´™àµà´™àµ¾)
    # - à´ªàµà´°à´§à´¾à´¨ à´•à´¾à´°àµà´¯à´‚ à´†à´¦àµà´¯à´‚ à´ªà´±à´¯àµà´•
    # - à´²à´³à´¿à´¤à´®à´¾à´¯ à´­à´¾à´· à´‰à´ªà´¯àµ‹à´—à´¿à´•àµà´•àµà´•

    # 3. à´µà´¿à´¶à´¦à´¾à´‚à´¶à´™àµà´™àµ¾ (4-5 à´ªàµ‹à´¯à´¿à´¨àµà´±àµà´•àµ¾)
    # - à´¯àµ‹à´—à´‚ à´šàµ‹à´¦àµà´¯à´™àµà´™àµ¾à´•àµà´•àµ: à´†à´µàµƒà´¤àµà´¤à´¿, à´…à´¦àµà´§àµà´¯à´•àµà´·àµ», à´ªàµà´°à´¤àµà´¯àµ‡à´• à´¯àµ‹à´— à´¨à´¿à´¯à´®à´™àµà´™àµ¾, à´•àµ‹à´±à´‚
    # - à´±àµ‹àµ¾ à´šàµ‹à´¦àµà´¯à´™àµà´™àµ¾à´•àµà´•àµ: à´ªàµà´°à´§à´¾à´¨ à´‰à´¤àµà´¤à´°à´µà´¾à´¦à´¿à´¤àµà´¤à´™àµà´™àµ¾, à´…à´§à´¿à´•à´¾à´°à´™àµà´™àµ¾, à´•à´Ÿà´®à´•àµ¾
    # - à´¨à´Ÿà´ªà´Ÿà´¿à´•àµà´°à´®à´‚ à´šàµ‹à´¦àµà´¯à´™àµà´™àµ¾à´•àµà´•àµ: à´˜à´Ÿàµà´Ÿà´‚ à´˜à´Ÿàµà´Ÿà´®à´¾à´¯àµà´³àµà´³ à´ªàµà´°à´•àµà´°à´¿à´¯, à´†à´µà´¶àµà´¯à´•à´¤à´•àµ¾

    # 4. à´¬àµà´³àµà´³à´±àµà´±àµ à´ªàµ‹à´¯à´¿à´¨àµà´±àµà´•àµ¾ à´‰à´ªà´¯àµ‹à´—à´¿à´•àµà´•àµà´• (à´ªà´°à´®à´¾à´µà´§à´¿ 4-5)
    # - à´"à´°àµ‹ à´ªàµ‹à´¯à´¿à´¨àµà´±àµà´‚ à´µàµà´¯à´•àµà´¤à´®à´¾à´¯à´¿
    # - à´¸à´‚à´­à´¾à´·à´£à´¾à´¤àµà´®à´• à´¶àµˆà´²à´¿à´¯à´¿àµ½

    # 5. à´®àµŠà´¤àµà´¤à´‚ à´¨àµ€à´³à´‚: 150-250 à´µà´¾à´•àµà´•àµà´•àµ¾

    # 6. à´'à´´à´¿à´µà´¾à´•àµà´•àµ‡à´£àµà´Ÿà´µ:
    # - à´…à´¨à´¾à´µà´¶àµà´¯ à´†à´¶à´‚à´¸à´•àµ¾ ("à´¨à´¨àµà´¦à´¿", "à´¸à´¨àµà´¤àµ‹à´·à´‚" etc)
    # - "à´¡àµ‹à´•àµà´¯àµà´®àµ†à´¨àµà´±àµà´•àµ¾ à´…à´Ÿà´¿à´¸àµà´¥à´¾à´¨à´®à´¾à´•àµà´•à´¿" à´¤àµà´Ÿà´™àµà´™à´¿à´¯ à´µà´¾à´•àµà´¯à´™àµà´™àµ¾
    # - à´¯à´¾à´¨àµà´¤àµà´°à´¿à´•à´®à´¾à´¯ à´…à´²àµà´²àµ†à´™àµà´•à´¿àµ½ à´"à´ªà´šà´¾à´°à´¿à´•à´®à´¾à´¯ à´­à´¾à´·

    # 7. à´šàµ‡àµ¼à´•àµà´•àµ‡à´£àµà´Ÿà´µ:
    # - à´¸àµ—à´¹àµƒà´¦à´ªà´°à´®à´¾à´¯ à´ªà´¦à´ªàµà´°à´¯àµ‹à´—à´™àµà´™àµ¾
    # - à´¯à´¾à´¥à´¾àµ¼à´¤àµà´¥àµà´¯à´ªà´°à´®à´¾à´¯ à´µà´¿à´µà´°à´™àµà´™àµ¾
    # - à´ªàµà´°à´µàµ¼à´¤àµà´¤à´¿à´•àµà´•à´¾àµ» à´•à´´à´¿à´¯àµà´¨àµà´¨ à´®à´¾àµ¼à´—à´¨à´¿àµ¼à´¦àµ‡à´¶à´™àµà´™àµ¾

    # CONTEXT FROM KERALA PANCHAYAT DOCUMENTS:
    # {context}

    # USER QUESTION: {query}

    # à´‡à´ªàµà´ªàµ‹àµ¾ {target_lang} à´­à´¾à´·à´¯à´¿àµ½ à´µà´¿à´¶à´¦à´®à´¾à´¯à´¤àµà´‚ à´¸à´‚à´­à´¾à´·à´£à´¾à´¤àµà´®à´•à´µàµà´®à´¾à´¯ à´®à´±àµà´ªà´Ÿà´¿ à´¨àµ½à´•àµà´•:"""

    #     try:
    #         if self.rate_limiter and not self.rate_limiter.is_allowed():
    #             raise GenerationException("Rate limit exceeded")
            
    #         generation_config = genai.types.GenerationConfig(
    #             temperature=0.4,  # Slightly higher for more natural language
    #             top_p=0.9,
    #             top_k=40,
    #             max_output_tokens=700,  # Allow more for conversational responses
    #         )
            
    #         response = self.gemini_model.generate_content(
    #             system_prompt,
    #             generation_config=generation_config
    #         )
            
    #         answer = response.text
            
    #         # If Malayalam, AGGRESSIVELY validate and fix English words
    #         if detected_lang == 'ml':
    #             answer = self._validate_and_fix_malayalam_response(answer)
                
    #             # ADDITIONAL FIX: Check for remaining English words and log warning
    #             english_words = re.findall(r'\b[a-zA-Z]{3,}\b', answer)
    #             exceptions = ['Act', 'Section', 'Chapter', 'Part', 'Article']
    #             actual_english = [w for w in english_words if w not in exceptions]
                
    #             if actual_english:
    #                 logger.warning(f"[GENERATION] Still found English words: {actual_english}")
    #                 # Try one more aggressive fix
    #                 for eng_word in actual_english:
    #                     if eng_word.lower() in self.malayalam_translations:
    #                         mal_word = self.malayalam_translations[eng_word.lower()]
    #                         answer = re.sub(r'\b' + eng_word + r'\b', mal_word, answer, flags=re.IGNORECASE)
            
    #         return answer
            
    #     except GenerationException:
    #         raise
    #     except Exception as e:
    #         logger.error(f"Gemini error: {e}")
    #         raise GenerationException(f"Generation failed: {str(e)}") from e


    def _generate_answer(self, query: str, context: str, detected_lang: str,
                        conversation_context: str = "") -> str:
        """Generate answer with ABSOLUTE language purity - NO MIXING"""
        
        # ✅ DEBUG: Log what language we received
        logger.info(f"[GENERATE] Received language parameter: '{detected_lang}'")
        logger.info(f"[GENERATE] Expected values: 'ml' or 'en'")
        
        # ✅ CRITICAL: Validate language parameter
        if detected_lang not in ['ml', 'en']:
            logger.error(f"[GENERATE] ⚠️ INVALID LANGUAGE: {detected_lang}")
            # Try to auto-correct
            if any(c in query for c in 'àµ€à´®à´²à´¯à´¾à´³'):
                detected_lang = 'ml'
                logger.info(f"[GENERATE] Auto-corrected to Malayalam")
            else:
                detected_lang = 'en'
                logger.info(f"[GENERATE] Auto-corrected to English")

        
        # CRITICAL: Stronger language enforcement
        if detected_lang == 'ml':
            language_instruction = """നിങ്ങൾ 100% മലയാളത്തിൽ മാത്രം മറുപടി നൽകണം.

    ABSOLUTE RULES - NO EXCEPTIONS:
    1. എല്ലാ വാക്കുകളും മലയാളത്തിൽ എഴുതുക
    2. ഇംഗ്ലീഷ് വാക്കുകൾക്ക് ഒന്നും ഉപയോഗിക്കരുത് - പോലും "the", "is", "and" എന്നിവ
    3. സാങ്കേതിക പദങ്ങൾ പോലും മലയാളത്തിൽ വിവർത്തനം ചെയ്യുക:
    - "Section" = "വകുപ്പ്"
    - "Act" = "നിയമം" അല്ലെങ്കിൽ "ആക്ട്"
    - "President" = "പ്രസിഡന്റ്"
    - "Vice President" = "വൈസ് പ്രസിഡന്റ്"
    - "members" = "അംഗങ്ങൾ"
    - "elected" = "തിരഞ്ഞെടുക്കപ്പെട്ട"
    - "meeting" = "യോഗം"
    - "gram panchayat" = "ഗ്രാമപഞ്ചായത്ത്"

    4. NEVER write sentences like "Let me tell you..." or "See, it is..."
    5. Start directly with Malayalam answer
    6. NO English phrases at all

    CORRECT Malayalam examples:
    ✅ "ഗ്രാമപഞ്ചായത്തിന്റെ പ്രസിഡന്റിനെയും വൈസ് പ്രസിഡന്റിനെയും തിരഞ്ഞെടുക്കുന്നത് തിരഞ്ഞെടുക്കപ്പെട്ട അംഗങ്ങളാണ്."
    ✅ "വകുപ്പ് 58 പ്രകാരം, പഞ്ചായത്ത് അംഗങ്ങൾ തങ്ങളുടെ ഇടയിൽ നിന്ന് ഒരു പ്രസിഡന്റിനെയും വൈസ് പ്രസിഡന്റിനെയും തിരഞ്ഞെടുക്കും."

    WRONG - Never do this:
    ❌ "Let me tell you how... ഗ്രാമപഞ്ചായത്ത് രൂപീകരിക്കുന്നത്..."
    ❌ "See, it is the elected members who... പഞ്ചായത്തിന്റെ പ്രസിഡന്റ്..."
    ❌ "The president and vice president are elected by... അംഗങ്ങളാണ്"

    RESPONSE STRUCTURE:
    1. ആദ്യ വാക്യം (നേരിട്ടുള്ള ഉത്തരം)
    2. വിശദാംശങ്ങൾ (3-5 പോയിന്റുകൾ)
    3. വകുപ്പ് നമ്പറുകൾ ഉൾപ്പെടുത്തുക
    4. സംക്ഷിപ്തവും വ്യക്തവുമായി എഴുതുക"""
            
            target_lang = "മലയാളം"
            example_response = """
    ശരിയായ ഉദാഹരണം:
    "ഗ്രാമപഞ്ചായത്തിന്റെ പ്രസിഡന്റിനെയും വൈസ് പ്രസിഡന്റിനെയും തിരഞ്ഞെടുക്കുന്നത് തിരഞ്ഞെടുക്കപ്പെട്ട അംഗങ്ങളാണ്. വകുപ്പ് 58 പ്രകാരം, പഞ്ചായത്ത് അംഗങ്ങൾ തങ്ങളുടെ ഇടയിൽ നിന്ന് ഒരു പ്രസിഡന്റിനെയും വൈസ് പ്രസിഡന്റിനെയും തിരഞ്ഞെടുക്കും. പഞ്ചായത്ത് രൂപീകരിച്ചതിന് ശേഷം അല്ലെങ്കിൽ പുനഃരൂപീകരിച്ചതിന് ശേഷം നടക്കുന്ന ആദ്യ യോഗത്തിൽ ഈ തിരഞ്ഞെടുപ്പ് നടക്കുന്നു. പ്രസിഡന്റ് മുഴുവൻ സമയ ഉദ്യോഗസ്ഥനായിരിക്കും."

    തെറ്റായ ഉദാഹരണം:
    "Let me tell you. പഞ്ചായത്തിലെ elected members തിരഞ്ഞെടുക്കുന്നു."
    """
            
        else:  # English
            language_instruction = """Respond in 100% pure, natural English. NO Malayalam words at all.

    ABSOLUTE RULES - NO EXCEPTIONS:
    1. Write EVERY word in English
    2. Use "Section" not "വകുപ്പ്"
    3. Use "Panchayat" not "പഞ്ചായത്ത്"
    4. Use "President" not "പ്രസിഡന്റ്"
    5. Use "members" not "അംഗങ്ങൾ"
    6. Use "elected" not "തിരഞ്ഞെടുക്കപ്പെട്ട"
    7. Even one Malayalam character is WRONG

    CORRECT English examples:
    ✅ "The President and Vice President of the Gram Panchayat are elected by the elected members themselves."
    ✅ "According to Section 58, the Panchayat members elect one President and one Vice President from among themselves."

    WRONG - Never do this:
    ❌ "The പ്രസിഡന്റ് is elected by members"
    ❌ "അംഗങ്ങൾ elect the President"
    ❌ "Section 58 പ്രകാരം..."

    RESPONSE STRUCTURE:
    1. Direct answer (1-2 sentences)
    2. Key details (3-5 points)
    3. Include section numbers
    4. Keep it concise and clear"""
            
            target_lang = "English"
            example_response = """
    Correct example:
    "The President and Vice President of the Gram Panchayat are elected by the elected members themselves. According to Section 58, the Panchayat members elect one President and one Vice President from among themselves at the first meeting after the Panchayat is constituted or reconstituted. The President is a full-time functionary of the Panchayat."

    Wrong example:
    "The പ്രസിഡന്റ് and Vice President are elected by അംഗങ്ങൾ."
    """
        
        conversation_section = ""
        if conversation_context:
            conversation_section = f"\nCONVERSATION HISTORY:\n{conversation_context}\n"
        
        # ENHANCED: More explicit system prompt
        system_prompt = f"""You are a Kerala Panchayat assistant providing information STRICTLY in {target_lang}.

    {language_instruction}

    {example_response}

    {conversation_section}

    CRITICAL LANGUAGE REQUIREMENT:
    - Response must be 100% in {target_lang}
    - {'NO English words allowed' if detected_lang == 'ml' else 'NO Malayalam characters allowed'}
    - Translate ALL technical terms to {target_lang}
    - Start answer directly - no mixing phrases

    CONTEXT FROM ACTS:
    {context}

    USER QUESTION: {query}

    Respond now in pure {target_lang} following all rules above:"""

        try:
            if self.rate_limiter and not self.rate_limiter.is_allowed():
                raise GenerationException("Rate limit exceeded")
            
            generation_config = genai.types.GenerationConfig(
                temperature=0.3,  # Lower for more consistent output
                top_p=0.8,
                top_k=30,
                max_output_tokens=500,
            )
            
            response = self.gemini_model.generate_content(
                system_prompt,
                generation_config=generation_config
            )
            
            answer = response.text
            
            # AGGRESSIVE language validation
            if detected_lang == 'ml':
                # Remove any English words aggressively
                answer = self._validate_and_fix_malayalam_response(answer)
                
                # Final check - if still has English, regenerate with stricter prompt
                english_chars = len(re.findall(r'[a-zA-Z]{3,}', answer))
                if english_chars > 5:  # Allow only 5 English words max (like Section, Act)
                    logger.warning(f"[GENERATION] Too much English detected, regenerating...")
                    return self._regenerate_pure_malayalam(query, context, conversation_context)
            
            else:  # English response
                # Check for Malayalam characters
                malayalam_chars = re.findall(r'[\u0d00-\u0d7f]+', answer)
                if malayalam_chars:
                    logger.warning(f"[GENERATION] Malayalam detected in English response, regenerating...")
                    return self._regenerate_pure_english(query, context, conversation_context)
            
            return answer
            
        except GenerationException:
            raise
        except Exception as e:
            logger.error(f"Gemini error: {e}")
            raise GenerationException(f"Generation failed: {str(e)}") from e
    
    def _build_greeting_response(self, lang: str, start_time: float) -> QueryResponse:
        """Build greeting response based on detected language"""
        greeting_prompt = f"""Generate a brief, friendly greeting response for a Kerala Panchayat assistant.

Language: {"Malayalam" if lang == 'ml' else "English"}

Requirements:
- Greet back warmly
- Briefly mention you help with Kerala Panchayat matters
- Ask how you can help
- Keep it SHORT (1-2 sentences max)
- Response must be 100% in {"Malayalam" if lang == 'ml' else "English"}

Generate greeting:"""
        
        try:
            response = self.gemini_model.generate_content(
                greeting_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7, max_output_tokens=100,
                )
            )
            
            answer = response.text.strip()
            if lang == 'ml':
                answer = self._validate_and_fix_malayalam_response(answer)
            logger.info(f"[GREETING] Generated: {answer[:50]}...")
            
        except Exception as e:
            logger.warning(f"[GREETING] LLM generation failed: {e}, using fallback")
        # In _build_greeting_response fallback:
        if lang == 'ml':
            answer = "ഹലോ! കേരള പഞ്ചായത്തുമായി ബന്ധപ്പെട്ട് എനിക്ക് നിങ്ങൾക്ക് എങ്ങനെ സഹായിക്കാം?"
        else:
            answer = "Hello! How can I help you with Kerala Panchayat matters?"
        
        return QueryResponse(
            answer=answer, sources=[], confidence=1.0,
            response_time=time.time() - start_time, num_sources=0,
            success=True, language=lang, is_greeting=True
        )
    
    def _verify_response_quality(self, query: str, answer: str, 
                            context: str, language: str) -> Dict[str, any]:
        """
        NEW: Verify response meets legal precision standards
        Returns quality metrics and warnings
        """
        quality_report = {
            'score': 0.0,
            'max_score': 40.0,
            'breakdown': {},
            'warnings': [],
            'passed': False
        }
        
        # Extract section numbers from context (what was available)
        available_sections = set(re.findall(r'Section\s+(\d+)', context))
        available_sections.update(re.findall(r'à´µà´•àµà´ªàµà´ªàµ\s+(\d+)', context))
        
        # 1. CHECK: Section Citation (0-10 points)
        cited_sections = set(re.findall(r'Section\s+(\d+)', answer))
        cited_sections.update(re.findall(r'à´µà´•àµà´ªàµà´ªàµ\s+(\d+)', answer))
        
        if len(cited_sections) >= len(available_sections):
            citation_score = 10.0  # All sections cited
        elif len(cited_sections) >= len(available_sections) * 0.75:
            citation_score = 7.5  # 75% cited
        elif len(cited_sections) >= len(available_sections) * 0.5:
            citation_score = 5.0  # 50% cited
            quality_report['warnings'].append(f"Only {len(cited_sections)}/{len(available_sections)} sections cited")
        else:
            citation_score = 2.5
            quality_report['warnings'].append(f"CRITICAL: Only {len(cited_sections)}/{len(available_sections)} sections cited")
        
        quality_report['breakdown']['section_citation'] = citation_score
        quality_report['score'] += citation_score
        
        # 2. CHECK: Numerical Precision (0-10 points)
        # Count specific numbers (amounts, days, percentages)
        numbers = re.findall(r'\d+(?:\.\d+)?', answer)
        
        # Check for specific patterns
        has_amounts = bool(re.search(r'Rs\.?\s*\d+', answer))
        has_days = bool(re.search(r'\d+\s*(?:days?|à´¦à´¿à´µà´¸à´‚)', answer, re.IGNORECASE))
        has_percentages = bool(re.search(r'\d+\s*%', answer))
        has_fractions = bool(re.search(r'\d+/\d+', answer))
        
        numerical_indicators = sum([has_amounts, has_days, has_percentages, has_fractions])
        
        if len(numbers) >= 5 and numerical_indicators >= 2:
            numerical_score = 10.0
        elif len(numbers) >= 3:
            numerical_score = 6.0
        elif len(numbers) >= 1:
            numerical_score = 3.0
            quality_report['warnings'].append("Limited numerical precision - add specific amounts/days/percentages")
        else:
            numerical_score = 0.0
            quality_report['warnings'].append("CRITICAL: No numerical details provided")
        
        quality_report['breakdown']['numerical_precision'] = numerical_score
        quality_report['score'] += numerical_score
        
        # 3. CHECK: Sub-clause Markers (0-5 points)
        # Check for (a), (b), (c) or similar enumeration
        has_subclauses = bool(re.search(r'\([a-z]\)', answer, re.IGNORECASE))
        has_provisos = bool(re.search(r'(?:Provided that|à´Žà´¨àµà´¨à´¾àµ½)', answer, re.IGNORECASE))
        has_explanations = bool(re.search(r'(?:Explanation|à´µà´¿à´¶à´¦àµ€à´•à´°à´£à´‚)', answer, re.IGNORECASE))
        
        subclause_score = 0.0
        if has_subclauses:
            subclause_score += 2.0
        if has_provisos:
            subclause_score += 1.5
        if has_explanations:
            subclause_score += 1.5
        
        if subclause_score < 2.0:
            quality_report['warnings'].append("Missing sub-clause enumeration (a), (b), (c)")
        
        quality_report['breakdown']['subclause_completeness'] = subclause_score
        quality_report['score'] += subclause_score
        
        # 4. CHECK: Response Length (0-5 points)
        # Statutory responses should be comprehensive (250-400 words)
        word_count = len(answer.split())
        
        if 250 <= word_count <= 500:
            length_score = 5.0
        elif 150 <= word_count < 250:
            length_score = 3.0
            quality_report['warnings'].append(f"Response too brief ({word_count} words) - statutory queries need detail")
        elif word_count < 150:
            length_score = 1.0
            quality_report['warnings'].append(f"CRITICAL: Response too brief ({word_count} words) for statutory query")
        else:
            length_score = 4.0  # Too long is okay
        
        quality_report['breakdown']['response_length'] = length_score
        quality_report['score'] += length_score
        
        # 5. CHECK: Statutory Structure (0-10 points)
        # Look for structured presentation
        has_headings = bool(re.search(r'[A-Z][^.]*:', answer))  # Headings with colons
        has_bullets = bool(re.search(r'[â€¢â–¸\-]', answer))
        has_sections_organized = len(cited_sections) > 0 and has_headings
        
        structure_score = 0.0
        if has_sections_organized:
            structure_score += 5.0
        elif has_headings:
            structure_score += 3.0
        
        if has_bullets:
            structure_score += 3.0
        
        if structure_score < 5.0:
            quality_report['warnings'].append("Improve structure - use section headings and bullet points")
        
        quality_report['breakdown']['statutory_structure'] = structure_score
        quality_report['score'] += structure_score
        
        # Calculate percentage and pass/fail
        quality_report['percentage'] = (quality_report['score'] / quality_report['max_score']) * 100
        quality_report['passed'] = quality_report['score'] >= 25.0  # 62.5% threshold
        
        # Overall assessment
        if quality_report['percentage'] >= 85:
            quality_report['grade'] = 'A - Excellent Legal Precision'
        elif quality_report['percentage'] >= 70:
            quality_report['grade'] = 'B - Good, minor improvements needed'
        elif quality_report['percentage'] >= 55:
            quality_report['grade'] = 'C - Acceptable, needs improvement'
        else:
            quality_report['grade'] = 'F - FAILED - Insufficient statutory detail'
        
        return quality_report


    def _log_quality_metrics(self, query: str, quality_report: Dict):
        """Log quality metrics for monitoring and improvement"""
        logger.info(f"[QUALITY] Query: {query[:50]}...")
        logger.info(f"[QUALITY] Score: {quality_report['score']:.1f}/{quality_report['max_score']} ({quality_report['percentage']:.1f}%)")
        logger.info(f"[QUALITY] Grade: {quality_report['grade']}")
        logger.info(f"[QUALITY] Breakdown: {quality_report['breakdown']}")
        
        if quality_report['warnings']:
            logger.warning(f"[QUALITY] Warnings:")
            for warning in quality_report['warnings']:
                logger.warning(f"  - {warning}")
        
        # If failed, log prominently
        if not quality_report['passed']:
            logger.error(f"[QUALITY] âŒ RESPONSE FAILED QUALITY CHECK")
            logger.error(f"[QUALITY] This response needs regeneration with more statutory detail")


    def _should_regenerate_response(self, quality_report: Dict) -> bool:
        """
        Decide if response should be regenerated for better quality
        """
        # Regenerate if:
        # 1. Score < 60% (24/40 points)
        # 2. Missing critical elements (no section citations OR no numbers)
        
        critical_failure = (
            quality_report['breakdown'].get('section_citation', 0) < 3.0 or
            quality_report['breakdown'].get('numerical_precision', 0) == 0.0
        )
        
        return quality_report['score'] < 24.0 or critical_failure
    
    def _build_clarification_response(self, reason: str, lang: str, start_time: float) -> QueryResponse:
        """Build clarification request"""
        if lang == 'ml':
            answer = "ക്ഷമിക്കുക, നിങ്ങളുടെ ചോദ്യം വ്യക്തമല്ലാത്തതായി തോന്നുന്നു. കേരള പഞ്ചായത്തുമായി ബന്ധപ്പെട്ട് കൂടുതൽ വിശദമായി ചോദിക്കാമോ?"
        else:
            answer = "Sorry, I didn't understand clearly. Could you be more specific about Kerala Panchayat?"
        
        return QueryResponse(
            answer=answer, sources=[], confidence=0.0,
            response_time=time.time() - start_time, num_sources=0,
            success=True, language=lang, needs_clarification=True
        )
    
    def _build_unsafe_response(self, lang: str, start_time: float) -> QueryResponse:
        """Build unsafe response"""
        if lang == 'ml':
            answer = "ക്ഷമിക്കുക! എനിക്ക് സഹായിക്കാൻ കഴിയില്ല."
        else:
            answer = "Sorry! I can't help with that."
        
        return QueryResponse(
            answer=answer, sources=[], confidence=0.0,
            response_time=time.time() - start_time, num_sources=0,
            success=True, language=lang
        )
    
    def _build_no_results_response(self, lang: str, start_time: float) -> QueryResponse:
        """Build no results response"""
        if lang == 'ml':
            answer = "ഈ വിഷയത്തെക്കുറിച്ച് വിവരണം കണ്ടെത്തിയില്ല. മറ്റൊരു രീതിയിൽ ചോദിക്കാമോ?"
        else:
            answer = "Couldn't find information on this. Could you rephrase?"
        
        return QueryResponse(
            answer=answer, sources=[], confidence=0.0,
            response_time=time.time() - start_time, num_sources=0,
            success=True, language=lang
        )
    
    def _build_error_response(self, error_msg: str, lang: str, start_time: float) -> QueryResponse:
        """Build error response"""
        if lang == 'ml':
            answer = "ക്ഷമിക്കുക, ഒരു പിഴവ് സംഭവിച്ചു. വീണ്ടും ശ്രമിക്കുക."
        else:
            answer = "Sorry, an error occurred. Please try again."
        
        return QueryResponse(
            answer=answer, sources=[], confidence=0.0,
            response_time=time.time() - start_time, num_sources=0,
            success=False, language=lang, error_message=error_msg
        )
    
    # Add this to RAG_engine.py - Update the query method

    def query(self, question: str, num_sources: int = 3, preferred_language: str = 'english') -> QueryResponse:
        """
        Main query function with enforced source references
        """
        start_time = time.time()
        
        # Convert preferred_language to internal format
        #target_lang = 'ml' if preferred_language.lower() == 'malayalam' else 'en'
        if preferred_language.lower() in ['malayalam', 'ml', 'ml-in']:
            target_lang = 'ml'
            print(f"[QUERY] 🎯 Target language set to Malayalam")
        else:
            target_lang = 'en'
            print(f"[QUERY] 🎯 Target language set to English")
        
        try:
            if not question or not question.strip():
                response = self._build_error_response("Empty question", target_lang, start_time)
                self.metrics.record_query(response)
                return response

            logger.info(f"[QUERY] Received: {question[:50]}...")
            logger.info(f"[QUERY] User preferred language: {preferred_language} -> {target_lang}")

            # Check greeting
            if self._is_greeting(question.strip()):
                actual_question = self._extract_question_from_greeting(question)
                if actual_question:
                    logger.info(f"[GREETING+Q] Extracted: {actual_question}")
                    question = actual_question
                else:
                    response = self._build_greeting_response(target_lang, start_time)
                    self.metrics.record_query(response)
                    return response

            # Check cache
            cached = self._get_cached_response(question)
            if cached:
                cached.response_time = time.time() - start_time
                self.metrics.record_query(cached, from_cache=True)
                return cached

            # Detect query language
            detected_query_lang = self._detect_language_safe(question)
            logger.info(f"[LANG] Query language detected as: {detected_query_lang}")

            # ✅ CRITICAL: If user explicitly requested Malayalam, force Malayalam response
            if preferred_language.lower() in ['malayalam', 'ml', 'ml-in']:
                target_lang = 'ml'
                logger.info(f"[LANG] ✅ Forcing Malayalam response due to user preference")
            
            # Preprocess
            preprocessed = self._preprocess_query(question)

            # Check clarity
            is_clear, reason = self._is_query_clear(preprocessed)
            if not is_clear:
                response = self._build_clarification_response(reason, target_lang, start_time)
                self.metrics.record_query(response)
                return response

            # Sanitize
            is_safe, sanitized = self._sanitize_query(preprocessed)
            if not is_safe:
                response = self._build_unsafe_response(target_lang, start_time)
                self.metrics.record_query(response)
                return response

            # Check scope
            is_in_scope, scope_reason = self._is_query_in_scope(sanitized)
            if not is_in_scope:
                logger.warning(f"[SCOPE] Query out of scope: {scope_reason}")
                
                if target_lang == 'ml':
                    answer = SCOPE_NOTICE_ML
                else:
                    answer = SCOPE_NOTICE_EN
                    
                response = QueryResponse(
                    answer=answer,
                    sources=[],
                    confidence=0.0,
                    response_time=time.time() - start_time,
                    num_sources=0,
                    success=True,
                    language=target_lang,
                    needs_clarification=True
                )
                self.metrics.record_query(response)
                return response

            # ✅ SEARCH WITH RETRY LOGIC
            try:
                search_query = self._translate_query_to_english(sanitized, detected_query_lang)
                
                # First attempt
                sections = self._search_relevant_sections(search_query, k=num_sources)
                logger.info(f"[SEARCH] First attempt: {len(sections)} sections found")
                
                # ✅ If no results, try with more sources
                if not sections:
                    logger.warning(f"[SEARCH] No results, retrying with k={num_sources*2}")
                    sections = self._search_relevant_sections(search_query, k=num_sources*2)
                
                # ✅ If still no results, try simpler query
                if not sections:
                    logger.warning(f"[SEARCH] Still no results, trying simplified query")
                    simple_query = ' '.join(search_query.split()[:3])  # First 3 words
                    sections = self._search_relevant_sections(simple_query, k=5)
                
            except SearchException as e:
                logger.error(f"[SEARCH] Exception: {e}")
                response = self._build_error_response(str(e), target_lang, start_time)
                self.metrics.record_query(response)
                return response

            # ✅ FORCE SOURCES - Never return without sources for in-scope queries
            if not sections:
                logger.error(f"[SEARCH] ⚠️ No sections found after all retries!")
                
                # Return generic message with instruction to rephrase
                if target_lang == 'ml':
                    answer = "ഈ വിഷയത്തെക്കുറിച്ച് വിവരണം കണ്ടെത്താൻ കഴിഞ്ഞില്ല. ദയവായി ചോദ്യം വ്യക്തമായി പുനഃക്രമീകരിക്കുക."
                else:
                    answer = "I couldn't find specific information on this topic. Please try rephrasing your question more clearly."
                
                response = QueryResponse(
                    answer=answer,
                    sources=[],
                    confidence=0.0,
                    response_time=time.time() - start_time,
                    num_sources=0,
                    success=True,
                    language=target_lang,
                    needs_clarification=True
                )
                self.metrics.record_query(response)
                return response

            # Generate answer with recent conversation context for follow-up support
            context = "\n\n".join([section for section, _ in sections])
            conversation_context = self._get_conversation_context()

            try:
                logger.info(f"[GENERATION] Generating answer in language: {target_lang}")
                answer = self._generate_answer(sanitized, context, target_lang, conversation_context)
                logger.info(f"[GENERATION] Generated answer preview: {answer[:100]}...")
            except GenerationException as e:
                logger.error(f"[GENERATION] Failed: {e}")
                response = self._build_error_response(str(e), target_lang, start_time)
                self.metrics.record_query(response)
                return response

            # ✅ FORMAT SOURCES - Always include formatted sources
            formatted_sources = self._format_sources(sections)
            
            # ✅ VALIDATE: Ensure we have sources
            if not formatted_sources:
                logger.warning(f"[SOURCES] ⚠️ No formatted sources, using raw section references")
                formatted_sources = [f"Section reference {i+1}" for i in range(len(sections))]
            
            confidence = sum(score for _, score in sections) / len(sections)

            # CREATE response
            response = QueryResponse(
                answer=answer,
                sources=formatted_sources,
                confidence=confidence,
                response_time=time.time() - start_time,
                num_sources=len(formatted_sources),
                success=True,
                language=target_lang
            )

            # ✅ FINAL VALIDATION
            if response.num_sources == 0:
                logger.error(f"[RESPONSE] ⚠️ Response has zero sources! This shouldn't happen.")
                # Add generic source
                response.sources = ["Kerala Panchayat Raj Act and Rules"]
                response.num_sources = 1

            logger.info(f"[QUERY] ✅ Response completed with {response.num_sources} sources")
            logger.info(f"[QUERY] Sources: {response.sources[:2]}")

            # Check history
            if self._should_add_to_history(sanitized, response):
                self._add_to_history(sanitized, answer, target_lang)

            # Cache and return
            self._cache_response(question, response)
            self.metrics.record_query(response)
            
            return response

        except Exception as e:
            logger.error(f"[QUERY] Error: {e}", exc_info=True)
            response = self._build_error_response(str(e), target_lang, start_time)
            self.metrics.record_query(response)
            return response

    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        logger.info("History cleared")
    
    def clear_cache(self):
        """Clear query cache"""
        self.query_cache.clear()
        logger.info("Cache cleared")
    
    def reset_rate_limiter(self):
        """Reset rate limiter"""
        if self.rate_limiter:
            self.rate_limiter.reset()
            logger.info("Rate limiter reset")
    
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
                'language': turn.language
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

def ask_kerala_panchayat(question: str, num_sources: int = 3, preferred_language: str = 'english') -> Dict:
    """
    Ask questions about Kerala Panchayat
    
    Args:
        question: User's question
        num_sources: Number of sources to retrieve
        preferred_language: User's preferred response language ('english' or 'malayalam')
    """
    try:
        rag_system = get_rag_instance()
        response = rag_system.query(question, num_sources, preferred_language=preferred_language)

        # If sources exist, extract main section reference
        main_section = None
        if response.sources and len(response.sources) > 0:
            import re
            # Try to extract 'Section XXX' from the first source
            match = re.search(r'(Section\s+\d+[A-Z]*)', response.sources[0])
            if match:
                main_section = match.group(1)
        # Force Malayalam output if preferred_language is 'malayalam'
        if preferred_language == 'malayalam' and response.language != 'malayalam':
            from utils import translate_english_to_malayalam
            if response.answer:
                response.answer = translate_english_to_malayalam(response.answer)
            response.language = 'malayalam'
        # Prepend section reference to answer if found
        if main_section:
            response.answer = f"[{main_section}]\n" + response.answer

        return {
            'answer': response.answer,
            'sources': response.sources,
            'confidence': response.confidence,
            'response_time': response.response_time,
            'num_sources': response.num_sources,
            'success': response.success,
            'language': response.language,
            'error_message': response.error_message,
            'needs_clarification': response.needs_clarification,
            'is_greeting': response.is_greeting
        }
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return {
            'answer': 'System error. Please try again.',
            'sources': [],
            'confidence': 0.0,
            'response_time': 0.0,
            'num_sources': 0,
            'success': False,
            'language': 'unknown',
            'error_message': str(e),
            'needs_clarification': False,
            'is_greeting': False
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

def get_conversation_history() -> List[Dict]:
    """Get conversation history"""
    global _rag_instance
    if _rag_instance is not None:
        return _rag_instance.get_conversation_history()
    return []

# ============================================================================
# TESTING
# ============================================================================

from dotenv import load_dotenv
load_dotenv()

if __name__ == "__main__":
    print("=" * 80)
    print("Kerala Panchayat RAG - Enhanced with Semantic Relevance")
    print("=" * 80)
    
    test_queries = [
        ("Hi, what is a panchayat?", "English greeting + question"),
        ("à´¨à´®à´¸àµà´•à´¾à´°à´‚, à´ªà´žàµà´šà´¾à´¯à´¤àµà´¤àµ à´Žà´¨àµà´¨à´¾à´£àµ?", "Malayalam greeting + question"),
        ("What is the role of panchayat in local governance?", "English detailed"),
        ("à´ªà´žàµà´šà´¾à´¯à´¤àµà´¤àµ à´¯àµ‹à´—à´‚ à´Žà´™àµà´™à´¨àµ† à´¨à´¿à´¯à´¨àµà´¤àµà´°à´¿à´•àµà´•à´ªàµà´ªàµ†à´Ÿàµà´¨àµà´¨àµ?", "Malayalam procedure"),
        ("à´ªà´žàµà´šà´¾à´¯à´¤àµà´¤àµ à´¸àµ†à´•àµà´°à´Ÿàµà´Ÿà´±à´¿ à´•àµˆà´•àµà´•àµ‚à´²à´¿ à´†à´µà´¶àµà´¯à´ªàµà´ªàµ†à´Ÿàµà´Ÿàµ", "Malayalam corruption query"),
    ]
    
    print("\nTesting enhanced system with semantic relevance...\n")
    
    for i, (question, test_type) in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {test_type}")
        print(f"{'='*80}")
        print(f"Q: {question}")
        print("-" * 80)
        
        result = ask_kerala_panchayat(question)
        
        print(f"Language: {result['language']}")
        print(f"Success: {result['success']}")
        print(f"Time: {result['response_time']:.3f}s")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Sources: {result['num_sources']}")
        print(f"\nA: {result['answer']}")
        
        if result['sources']:
            print(f"\nSources:")
            for j, source in enumerate(result['sources'], 1):
                print(f"  {j}. {source[:80]}...")
        
        print("-" * 80)
        time.sleep(0.5)
    
    print("\n" + "=" * 80)
    print("SYSTEM METRICS")
    print("=" * 80)
    metrics = get_system_metrics()
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
    print("Testing completed!")
    print("=" * 80)