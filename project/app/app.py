"""
Handwritten Verification System - Streamlit Web Application
Main user interface for comparing handwritten samples
"""

import streamlit as st
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.image_preprocessing import ImagePreprocessor
from model.inference import HandwritingVerifier, PredictionLogger

# ========== PAGE CONFIGURATION ==========
st.set_page_config(
    page_title="Handwritten Verification System",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== CUSTOM CSS ==========
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 30px;
    }
    
    .section-header {
        color: #1f77b4;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 10px;
    }
    
    .result-box {
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
        font-size: 18px;
        text-align: center;
    }
    
    .same-writer {
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
    }
    
    .different-writer {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        color: #721c24;
    }
    
    .metric-card {
        background-color: #f0f0f0;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .upload-box {
        border: 2px dashed #1f77b4;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        background-color: #f9f9f9;
    }
    </style>
""", unsafe_allow_html=True)

# ========== HELPER FUNCTIONS ==========

@st.cache_resource
def load_model_and_preprocessor():
    """Load model and preprocessor (cached for performance)"""
    try:
        # Find the latest model in saved_models directory
        model_dir = Path(__file__).parent.parent / 'saved_models'
        # Also check for a saved_models directory at the repository root
        alt_model_dir = Path(__file__).parent.parent.parent / 'saved_models'

        # Prefer project/saved_models if it exists, otherwise fallback to repo root
        if model_dir.exists():
            search_dirs = [model_dir]
        elif alt_model_dir.exists():
            search_dirs = [alt_model_dir]
        else:
            return None, None, "Models directory not found"

        # Collect all .h5 files from available search directories
        model_files = []
        for d in search_dirs:
            model_files.extend(list(d.glob('*.h5')))

        if not model_files:
            return None, None, "No trained model found. Please train the model first."

        # Prefer explicitly named best models, otherwise use the latest model by creation time
        best_models = [m for m in model_files if 'best_model' in m.name.lower()]
        if best_models:
            latest_model = max(best_models, key=os.path.getctime)
        else:
            latest_model = max(model_files, key=os.path.getctime)

        # Initialize preprocessor
        preprocessor = ImagePreprocessor(target_size=128)

        # Initialize verifier
        verifier = HandwritingVerifier(
            str(latest_model),
            preprocessor,
            similarity_threshold=0.5
        )

        return verifier, preprocessor, None
        
    except Exception as e:
        return None, None, f"Error loading model: {str(e)}"


def process_uploaded_image(uploaded_file):
    """Convert uploaded file to numpy array"""
    image = Image.open(uploaded_file)
    image_array = np.array(image)
    
    # Convert to grayscale if needed
    if len(image_array.shape) == 3:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    
    return image_array, image


def display_image(image, title="Image"):
    """Display image in streamlit"""
    st.image(image, caption=title, use_column_width=True)


def display_result(result):
    """Display verification result"""
    prediction = result['prediction']
    similarity_score = result['similarity_score']
    similarity_percentage = result['similarity_percentage']
    confidence = result['confidence']
    
    # Determine styling
    if prediction == 'SAME WRITER':
        css_class = 'same-writer'
        emoji = '✅'
    else:
        css_class = 'different-writer'
        emoji = '❌'
    
    # Display result box
    result_html = f"""
    <div class="result-box {css_class}">
        <h2>{emoji} {prediction}</h2>
        <hr>
        <p style="font-size: 24px; margin: 10px 0;"><strong>{similarity_percentage}%</strong></p>
        <p style="font-size: 14px; margin: 5px 0;">Similarity Score: {similarity_score}</p>
        <p style="font-size: 14px; margin: 5px 0;">Confidence: {confidence}%</p>
    </div>
    """
    
    st.markdown(result_html, unsafe_allow_html=True)


def save_uploaded_file(uploaded_file, folder='temp_uploads'):
    """Save uploaded file locally and return path"""
    os.makedirs(folder, exist_ok=True)
    
    file_path = os.path.join(folder, uploaded_file.name)
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


# ========== MAIN APPLICATION ==========

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">✍️ Handwritten Verification System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown('<h2 class="section-header">⚙️ Settings</h2>', unsafe_allow_html=True)
        
        # Model threshold
        threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Samples with similarity above this threshold are classified as same writer"
        )
        
        st.markdown("---")
        
        # About
        st.markdown('<h3>About This System</h3>', unsafe_allow_html=True)
        st.info(
            """
            This system uses a **Siamese Convolutional Neural Network** 
            to compare two handwritten samples and determine if they 
            were written by the same person.
            
            **How it works:**
            1. Upload two handwriting samples
            2. The system extracts features from both images
            3. Similarity is computed using cosine distance
            4. Result shows if same or different writer
            """
        )
    
    # Main content
    st.markdown('<h2 class="section-header">📋 System Description</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Purpose:** Verify if two handwritten scripts were written by the same person
        
        **Technology:** Siamese CNN with metric learning
        
        **Input:** Two handwritten image samples
        
        **Output:** Similarity score and classification
        """)
    
    with col2:
        st.markdown("""
        **Use Cases:**
        - Exam invigilation (compare Expo papers with exam scripts)
        - Document verification
        - Signature authentication
        - Handwriting analysis
        """)
    
    st.markdown("---")
    
    # Load model
    st.markdown('<h2 class="section-header">🤖 Model Status</h2>', unsafe_allow_html=True)
    
    verifier, preprocessor, error = load_model_and_preprocessor()
    
    if error:
        st.error(f"⚠️ {error}")
        st.stop()
    
    st.success("✅ Model loaded successfully!")
    
    st.markdown("---")
    
    # Upload section
    st.markdown('<h2 class="section-header">📤 Upload Handwriting Samples</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="upload-box">', unsafe_allow_html=True)
        st.markdown('**Sample 1** (First Handwriting)')
        uploaded_file1 = st.file_uploader(
            "Upload first handwriting sample",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            key='file1',
            label_visibility='collapsed'
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="upload-box">', unsafe_allow_html=True)
        st.markdown('**Sample 2** (Second Handwriting)')
        uploaded_file2 = st.file_uploader(
            "Upload second handwriting sample",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            key='file2',
            label_visibility='collapsed'
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Preview uploaded images
    if uploaded_file1 or uploaded_file2:
        st.markdown('<h3 class="section-header">👁️ Preview</h3>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if uploaded_file1:
                img1_array, img1_pil = process_uploaded_image(uploaded_file1)
                st.image(img1_pil, caption="Sample 1", use_column_width=True)
        
        with col2:
            if uploaded_file2:
                img2_array, img2_pil = process_uploaded_image(uploaded_file2)
                st.image(img2_pil, caption="Sample 2", use_column_width=True)
    
    st.markdown("---")
    
    # Compare button
    if st.button(
        "🔍 Compare Handwriting",
        key='compare_button',
        use_container_width=True,
        type='primary'
    ):
        if not uploaded_file1 or not uploaded_file2:
            st.error("❌ Please upload both images before comparing")
        else:
            with st.spinner("Processing images and comparing..."):
                try:
                    # Convert uploaded files to arrays
                    img1_array, _ = process_uploaded_image(uploaded_file1)
                    img2_array, _ = process_uploaded_image(uploaded_file2)
                    
                    # Set threshold
                    verifier.set_similarity_threshold(threshold)
                    
                    # Verify
                    result = verifier.verify_arrays(img1_array, img2_array)
                    
                    # Log prediction
                    logger = PredictionLogger()
                    logger.log_prediction(
                        uploaded_file1.name,
                        uploaded_file2.name,
                        result,
                        user_info={'threshold': threshold}
                    )
                    
                    # Store in session state
                    st.session_state.comparison_result = result
                    st.session_state.comparison_done = True
                    
                except Exception as e:
                    st.error(f"❌ Error during comparison: {str(e)}")
    
    # Display results
    if st.session_state.get('comparison_done', False):
        st.markdown('<h2 class="section-header">📊 Result</h2>', unsafe_allow_html=True)
        
        result = st.session_state.comparison_result
        display_result(result)
        
        # Detailed metrics
        st.markdown('<h3>📈 Detailed Metrics</h3>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Similarity Score",
                value=f"{result['similarity_score']:.4f}",
                delta="Out of 1.0"
            )
        
        with col2:
            st.metric(
                label="Similarity %",
                value=f"{result['similarity_percentage']:.2f}%",
                delta="Percent match"
            )
        
        with col3:
            st.metric(
                label="Confidence",
                value=f"{result['confidence']:.2f}%",
                delta="Decision confidence"
            )
        
        with col4:
            st.metric(
                label="Threshold Used",
                value=f"{result['threshold']:.2f}",
                delta="Classification threshold"
            )
        
        # Interpretation
        st.markdown('<h3>💡 Interpretation</h3>', unsafe_allow_html=True)
        
        if result['is_same_writer']:
            st.success(
                f"The system believes these samples were written by the **SAME WRITER** "
                f"with a similarity of **{result['similarity_percentage']:.2f}%**"
            )
        else:
            st.warning(
                f"The system believes these samples were written by **DIFFERENT WRITERS** "
                f"with a similarity of only **{result['similarity_percentage']:.2f}%**"
            )
        
        # Download results
        st.markdown("---")
        
        import json
        result_json = json.dumps(result, indent=2)
        st.download_button(
            label="📥 Download Result as JSON",
            data=result_json,
            file_name="verification_result.json",
            mime="application/json"
        )


# ========== SESSION STATE INITIALIZATION ==========
if 'comparison_done' not in st.session_state:
    st.session_state.comparison_done = False
    st.session_state.comparison_result = None


if __name__ == '__main__':
    main()
