import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# Set page configuration
st.set_page_config(
    page_title="YOLOv3 Object Detection",
    page_icon="🎯",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        height: 3em;
        border-radius: 10px;
        font-size: 18px;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'processed_image' not in st.session_state:
    st.session_state.processed_image = None

class YOLODetector:
    def __init__(self, config_path, weights_path, names_path):
        """Initialize YOLO detector"""
        self.config_path = config_path
        self.weights_path = weights_path
        self.names_path = names_path
        self.net = None
        self.classes = None
        self.output_layers = None
        self.colors = None
        
    def load_model(self):
        """Load YOLO model and configuration"""
        try:
            # Load YOLO
            self.net = cv2.dnn.readNet(self.weights_path, self.config_path)
            
            # Load class names
            with open(self.names_path, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            # Get output layer names
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
            
            # Generate random colors for each class
            self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
            
            return True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False
    
    def detect_objects(self, image, confidence_threshold=0.5, nms_threshold=0.4):
        """Detect objects in image"""
        height, width, channels = image.shape
        
        # Prepare image for YOLO
        blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        
        # Run forward pass
        outputs = self.net.forward(self.output_layers)
        
        # Initialize lists for detected objects
        class_ids = []
        confidences = []
        boxes = []
        
        # Parse detections
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > confidence_threshold:
                    # Object detected
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)
        
        # Draw bounding boxes
        detected_objects = []
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(self.classes[class_ids[i]])
                confidence = confidences[i]
                color = self.colors[class_ids[i]]
                
                # Draw rectangle and label
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
                cv2.putText(image, f"{label} {confidence:.2f}", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                detected_objects.append({
                    'label': label,
                    'confidence': confidence,
                    'bbox': [x, y, w, h]
                })
        
        return image, detected_objects

def main():
    # Header
    st.markdown('<h1 class="main-header">🎯 Object Detection</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model paths
        st.subheader("Model Files")
        config_path = st.text_input("Config Path", "yolov3-coco/yolov3.cfg")
        weights_path = st.text_input("Weights Path", "yolov3-coco/yolov3.weights")
        names_path = st.text_input("Names Path", "yolov3-coco/coco.names")
        
        st.markdown("---")
        
        # Detection parameters
        st.subheader("Detection Parameters")
        confidence = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
        nms_threshold = st.slider("NMS Threshold", 0.0, 1.0, 0.4, 0.05)
        
        st.markdown("---")
        
        # Load model button
        if st.button("🔄 Load Model"):
            with st.spinner("Loading YOLO model..."):
                detector = YOLODetector(config_path, weights_path, names_path)
                if detector.load_model():
                    st.session_state.detector = detector
                    st.success("✅ Model loaded successfully!")
                else:
                    st.error("❌ Failed to load model")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("📤 Input")
        
        # Input method selection
        input_method = st.radio("Select Input Method:", 
                               ["Upload Image", "Upload Video", "Use Webcam"])
        
        if input_method == "Upload Image":
            uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_file is not None:
                # Display original image
                image = Image.open(uploaded_file)
                st.image(image, caption="Original Image", width="stretch")
                
                # Convert PIL image to OpenCV format
                image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Detect button
                if st.button("🔍 Detect Objects"):
                    if 'detector' in st.session_state:
                        with st.spinner("Detecting objects..."):
                            processed_image, detected_objects = st.session_state.detector.detect_objects(
                                image_cv, confidence, nms_threshold
                            )
                            st.session_state.processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
                            st.session_state.detected_objects = detected_objects
                    else:
                        st.error("Please load the model first!")
        
        elif input_method == "Upload Video":
            uploaded_video = st.file_uploader("Choose a video...", type=['mp4', 'avi', 'mov'])
            
            if uploaded_video is not None:
                # Save uploaded video temporarily
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_video.read())
                
                st.video(uploaded_video)
                
                if st.button("🔍 Process Video"):
                    if 'detector' in st.session_state:
                        st.info("Video processing will be implemented in the full version")
                    else:
                        st.error("Please load the model first!")
        
        else:  # Webcam
            st.info("Webcam functionality requires running locally with proper camera access")
            if st.button("🎥 Start Webcam"):
                st.warning("This feature works best when running locally")
    
    with col2:
        st.header("📥 Output")
        
        if st.session_state.processed_image is not None:
            # Display processed image
            st.image(st.session_state.processed_image, caption="Detected Objects", width="stretch")
            
            # Display detection results
            if 'detected_objects' in st.session_state:
                st.subheader("📊 Detection Results")
                
                # Create a summary
                total_objects = len(st.session_state.detected_objects)
                st.metric("Total Objects Detected", total_objects)
                
                # Display detailed results
                if total_objects > 0:
                    st.subheader("Detected Objects:")
                    for i, obj in enumerate(st.session_state.detected_objects, 1):
                        with st.expander(f"Object {i}: {obj['label']} ({obj['confidence']:.2%})"):
                            st.write(f"**Class:** {obj['label']}")
                            st.write(f"**Confidence:** {obj['confidence']:.2%}")
                            st.write(f"**Bounding Box:** x={obj['bbox'][0]}, y={obj['bbox'][1]}, "
                                   f"w={obj['bbox'][2]}, h={obj['bbox'][3]}")
            
            # Download button
            result_image = Image.fromarray(st.session_state.processed_image)
            
            # Convert to bytes
            import io
            buf = io.BytesIO()
            result_image.save(buf, format='PNG')
            byte_im = buf.getvalue()
            
            st.download_button(
                label="💾 Download Result",
                data=byte_im,
                file_name="detected_objects.png",
                mime="image/png"
            )

if __name__ == "__main__":
    main()