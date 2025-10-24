"""
Kerala Panchayat Chatbot - Streamlit UI
Modern interface with text and voice support
"""

import streamlit as st
import time
from datetime import datetime
import base64
from io import BytesIO
import os

# Import the RAG system
from ragg import (
    ask_kerala_panchayat,
    ask_kerala_panchayat_voice,
    get_system_metrics,
    clear_conversation,
    clear_cache,
    save_audio_response,
    AUDIO_AVAILABLE,
    TTS_AVAILABLE
)

# Page configuration
st.set_page_config(
    page_title="Kerala Panchayat Assistant",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better design
st.markdown("""
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0;
    }
    
    /* Chat container */
    .chat-container {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
    }
    
    /* Message bubbles */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 0.5rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .assistant-message {
        background: #f8f9fa;
        color: #333;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 0.5rem 0;
        max-width: 80%;
        border-left: 4px solid #667eea;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    /* Headers */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.4);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Metrics cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    
    .metric-card h3 {
        color: #667eea;
        margin: 0 0 0.5rem 0;
        font-size: 1rem;
    }
    
    .metric-card p {
        color: #333;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    /* Source citations */
    .source-box {
        background: #f0f4ff;
        border-left: 3px solid #667eea;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        font-size: 0.9rem;
        color: #555;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Input boxes */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        padding: 0.8rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: #f8f9fa;
    }
    
    /* Audio player */
    audio {
        width: 100%;
        margin: 1rem 0;
    }
    
    /* Language badge */
    .lang-badge {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    
    /* Confidence indicator */
    .confidence-bar {
        height: 6px;
        background: #e0e0e0;
        border-radius: 3px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        transition: width 0.3s ease;
    }
    
    /* Typing indicator */
    .typing-indicator {
        display: inline-block;
        padding: 1rem;
    }
    
    .typing-indicator span {
        height: 10px;
        width: 10px;
        background: #667eea;
        border-radius: 50%;
        display: inline-block;
        margin: 0 2px;
        animation: typing 1.4s infinite;
    }
    
    .typing-indicator span:nth-child(2) {
        animation-delay: 0.2s;
    }
    
    .typing-indicator span:nth-child(3) {
        animation-delay: 0.4s;
    }
    
    @keyframes typing {
        0%, 60%, 100% { transform: translateY(0); }
        30% { transform: translateY(-10px); }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'total_queries' not in st.session_state:
    st.session_state.total_queries = 0
if 'voice_enabled' not in st.session_state:
    st.session_state.voice_enabled = AUDIO_AVAILABLE and TTS_AVAILABLE

# Header
st.markdown("""
<div class="main-header">
    <h1>🏛️ Kerala Panchayat Assistant</h1>
    <p>Ask questions in Malayalam (മലയാളം) or English • Powered by AI</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    
    # Input mode
    input_mode = st.radio(
        "Input Mode",
        ["💬 Text", "🎤 Voice"],
        disabled=not st.session_state.voice_enabled
    )
    
    if not st.session_state.voice_enabled and input_mode == "🎤 Voice":
        st.warning("⚠️ Voice features require audio libraries. Install with: `pip install SpeechRecognition pydub gtts`")
    
    # Number of sources
    num_sources = st.slider("Number of Sources", 1, 5, 3)
    
    # Generate audio toggle
    generate_audio = st.checkbox(
        "🔊 Generate Audio Response",
        value=False,
        disabled=not st.session_state.voice_enabled
    )
    
    st.markdown("---")
    
    # Quick actions
    st.markdown("### 🔧 Quick Actions")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            clear_conversation()
            st.rerun()
    
    with col2:
        if st.button("💾 Clear Cache", use_container_width=True):
            clear_cache()
            st.success("Cache cleared!")
    
    st.markdown("---")
    
    # System metrics
    st.markdown("### 📊 System Metrics")
    
    try:
        metrics = get_system_metrics()
        
        if metrics:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Queries</h3>
                <p>{metrics.get('total_queries', 0)}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>Success Rate</h3>
                <p>{metrics.get('success_rate', '0%')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Response Time</h3>
                <p>{metrics.get('avg_response_time', '0s')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Language distribution
            lang_dist = metrics.get('language_distribution', {})
            if lang_dist:
                st.markdown("#### Language Usage")
                for lang, count in lang_dist.items():
                    lang_name = "Malayalam" if lang == 'ml' else "English"
                    st.markdown(f"**{lang_name}**: {count}")
    except Exception as e:
        st.error(f"Error loading metrics: {str(e)}")
    
    st.markdown("---")
    
    # Example queries
    st.markdown("### 💡 Example Questions")
    
    example_queries = [
        ("What is a Panchayat?", "en"),
        ("പഞ്ചായത്ത് യോഗം എങ്ങനെ?", "ml"),
        ("Role of Panchayat President", "en"),
        ("ഗ്രാമസഭയുടെ അധികാരങ്ങൾ", "ml"),
    ]
    
    for query, lang in example_queries:
        if st.button(f"{'🇮🇳' if lang == 'ml' else '🇬🇧'} {query[:30]}...", use_container_width=True):
            st.session_state.example_query = query
            st.rerun()

# Main chat interface
chat_container = st.container()

with chat_container:
    # Display chat messages
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="user-message">
                <strong>You</strong> 
                <span class="lang-badge">{message.get('language', 'Unknown').upper()}</span>
                <br>{message["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="assistant-message">
                <strong>Assistant</strong>
                <span class="lang-badge">{message.get('language', 'Unknown').upper()}</span>
                <br>{message["content"]}
            </div>
            """, unsafe_allow_html=True)
            
            # Show confidence
            if 'confidence' in message and message['confidence'] > 0:
                confidence_pct = int(message['confidence'] * 100)
                st.markdown(f"""
                <div style="margin: 0.5rem 0;">
                    <small>Confidence: {confidence_pct}%</small>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {confidence_pct}%"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Show sources
            if 'sources' in message and message['sources']:
                st.markdown("**📚 Sources:**")
                for source in message['sources']:
                    st.markdown(f"""
                    <div class="source-box">
                        {source}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Show audio player if available
            if 'audio' in message and message['audio']:
                st.audio(message['audio'], format='audio/mp3')

# Input area
st.markdown("---")

# Check for example query
if hasattr(st.session_state, 'example_query'):
    query_text = st.session_state.example_query
    del st.session_state.example_query
else:
    query_text = None

if input_mode == "💬 Text":
    # Text input
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Ask your question...",
            value=query_text or "",
            key="user_input",
            placeholder="Type your question in English or Malayalam..."
        )
    
    with col2:
        send_button = st.button("📤 Send", use_container_width=True)
    
    if (send_button or query_text) and user_input:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "language": "detecting..."
        })
        
        # Show typing indicator
        with st.spinner("🤔 Thinking..."):
            # Get response
            result = ask_kerala_panchayat(
                user_input,
                num_sources=num_sources,
                generate_audio=generate_audio
            )
            
            # Update user message with detected language
            st.session_state.messages[-1]["language"] = result.get('language', 'unknown')
            
            # Add assistant message
            assistant_msg = {
                "role": "assistant",
                "content": result['answer'],
                "language": result.get('language', 'unknown'),
                "confidence": result.get('confidence', 0),
                "sources": result.get('sources', [])
            }
            
            # Add audio if generated
            if result.get('audio_output'):
                assistant_msg['audio'] = result['audio_output']
            
            st.session_state.messages.append(assistant_msg)
            st.session_state.total_queries += 1
        
        st.rerun()

else:
    # Voice input
    st.markdown("### 🎤 Voice Input")
    
    audio_file = st.file_uploader(
        "Upload audio file (WAV, MP3, FLAC)",
        type=['wav', 'mp3', 'flac'],
        key="audio_upload"
    )
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        process_button = st.button("🎙️ Process Audio", use_container_width=True)
    
    with col2:
        return_audio = st.checkbox("Return Voice Response", value=True)
    
    if process_button and audio_file:
        # Save uploaded file temporarily
        temp_path = f"temp_audio_{int(time.time())}.{audio_file.name.split('.')[-1]}"
        with open(temp_path, 'wb') as f:
            f.write(audio_file.read())
        
        with st.spinner("🎧 Processing audio..."):
            try:
                # Process voice query
                result = ask_kerala_panchayat_voice(
                    temp_path,
                    num_sources=num_sources,
                    return_audio=return_audio
                )
                
                # Add messages
                st.session_state.messages.append({
                    "role": "user",
                    "content": "[Voice Message]",
                    "language": result.get('language', 'unknown')
                })
                
                assistant_msg = {
                    "role": "assistant",
                    "content": result['answer'],
                    "language": result.get('language', 'unknown'),
                    "confidence": result.get('confidence', 0),
                    "sources": result.get('sources', [])
                }
                
                if result.get('audio_output'):
                    assistant_msg['audio'] = result['audio_output']
                
                st.session_state.messages.append(assistant_msg)
                st.session_state.total_queries += 1
                
                # Cleanup
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                
                st.rerun()
                
            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")
                if os.path.exists(temp_path):
                    os.remove(temp_path)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Kerala Panchayat Assistant • Built with Streamlit & Google Gemini</p>
    <p style="font-size: 0.9rem;">For help with Panchayat rules, regulations, and procedures</p>
</div>
""", unsafe_allow_html=True)