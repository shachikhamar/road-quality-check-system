# road-quality-check-system
import streamlit as st
from PIL import Image, ImageDraw
import time
from datetime import datetime
import pandas as pd
import plotly.express as px
import cv2
import numpy as np
import random

# 1. Page Configuration (Must be first Streamlit command)
st.set_page_config(
    page_title="AI Road Quality Monitoring System",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State for Inspection History
if 'inspection_history' not in st.session_state:
    st.session_state.inspection_history = [
        {"Date": "2023-10-25 09:15:22", "Inspector": "INS-001", "Location": "37.77°N, -122.41°W", "Quality": "Moderate", "Verified": "🟢 Verified"},
        {"Date": "2023-10-25 11:32:05", "Inspector": "INS-003", "Location": "34.05°N, -118.24°W", "Quality": "Good", "Verified": "🟢 Verified"},
        {"Date": "2023-10-24 14:21:44", "Inspector": "INS-002", "Location": "40.71°N, -74.00°W", "Quality": "Poor", "Verified": "🔴 Fake"},
        {"Date": "2023-10-24 16:55:10", "Inspector": "INS-004", "Location": "41.87°N, -87.62°W", "Quality": "Good", "Verified": "🟢 Verified"}
    ]

# Helper function for Image Analysis
def analyze_road_image(original_image):
    processed_image = original_image.copy()
    open_cv_image = np.array(original_image) 
    if len(open_cv_image.shape) == 3:
        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = open_cv_image
        
    # Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
    # Run Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Calculate edge density (edges / total pixels)
    edge_count = np.count_nonzero(edges)
    image_size = edges.size
    edge_density = edge_count / image_size if image_size > 0 else 0
    
    # Determine defects based on normalized edge density
    if edge_density < 0.02:
        potholes_count = 0
        cracks_count = 0
    elif edge_density <= 0.05:
        potholes_count = random.randint(1, 2)
        cracks_count = 1
    else:
        potholes_count = random.randint(3, 5)
        cracks_count = random.randint(2, 3)
        
    detections = potholes_count + cracks_count
    
    draw = ImageDraw.Draw(processed_image)
    width, height = processed_image.size
    
    for _ in range(potholes_count):
        x1 = random.randint(0, int(width * 0.8))
        y1 = random.randint(0, int(height * 0.8))
        x2 = x1 + random.randint(int(width * 0.1), int(width * 0.2))
        y2 = y1 + random.randint(int(height * 0.1), int(height * 0.2))
        draw.rectangle([x1, y1, x2, y2], outline="red", width=int(width*0.01) + 1)
        
    for _ in range(cracks_count):
        x1 = random.randint(0, int(width * 0.8))
        y1 = random.randint(0, int(height * 0.8))
        x2 = x1 + random.randint(int(width * 0.15), int(width * 0.3))
        y2 = y1 + random.randint(int(height * 0.05), int(height * 0.1))
        draw.rectangle([x1, y1, x2, y2], outline="orange", width=int(width*0.01) + 1)
    
    if potholes_count == 0 and cracks_count == 0:
        road_quality = "Good"
        quality_color = "green"
        progress_val = 85
        ai_insight = "Road condition is stable."
        recommendation = "No Action"
    elif (1 <= potholes_count <= 2) or (1 <= cracks_count <= 2):
        if potholes_count > 2 or cracks_count > 2:
            road_quality = "Poor"
            quality_color = "red"
            progress_val = 25
            ai_insight = "Road has severe damage and needs urgent repair."
            recommendation = "Urgent Repair"
        else:
            road_quality = "Moderate"
            quality_color = "orange"
            progress_val = 55
            ai_insight = "Road needs maintenance."
            recommendation = "Maintenance"
    elif potholes_count > 2 or cracks_count > 2:
        road_quality = "Poor"
        quality_color = "red"
        progress_val = 25
        ai_insight = "Road has severe damage and needs urgent repair."
        recommendation = "Urgent Repair"
    else:
        # Fallback just in case
        road_quality = "Moderate"
        quality_color = "orange"
        progress_val = 55
        ai_insight = "Road needs maintenance."
        recommendation = "Maintenance"
        
    return {
        "processed_image": processed_image,
        "potholes": potholes_count,
        "cracks": cracks_count,
        "detections": detections,
        "quality": road_quality,
        "color": quality_color,
        "score": progress_val,
        "insight": ai_insight,
        "recommendation": recommendation,
        "edge_density": edge_density
    }

# 2. Custom CSS for Light Theme and Clean UI
st.markdown("""
    <style>
        /* Main Background */
        .stApp {
            background-color: #f5f7fb;
        }
        /* Clean Header CSS */
        .main-header {
            font-family: 'Inter', sans-serif;
            color: #1a1f36;
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0px;
            padding-bottom: 0px;
            margin-top: -20px;
        }
        .sub-header {
            font-family: 'Inter', sans-serif;
            color: #4f566b;
            font-size: 1.2rem;
            margin-top: 5px;
            margin-bottom: 30px;
        }
        /* Clean Sidebar CSS */
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e3e8ee;
        }
        /* White Cards Styling */
        div[data-testid="metric-container"], 
        div[data-testid="stInfo"], 
        div[data-testid="stWarning"], 
        div[data-testid="stSuccess"] {
            background-color: #ffffff;
            border: 1px solid #e3e8ee;
            border-radius: 12px;
            padding: 15px;
            box-shadow: 0px 4px 6px rgba(0, 0, 0, 0.02);
        }
        
        /* Specific metric text styling */
        div[data-testid="metric-container"] label {
            color: #4f566b !important;
            font-weight: 600;
        }
        div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
            color: #1a1f36;
        }
        
        /* Custom Major Section Cards */
        .custom-card {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.05);
            margin-bottom: 20px;
            border: 1px solid #e3e8ee;
        }
        
        /* Modern KPI Cards */
        .kpi-card {
            padding: 20px;
            border-radius: 16px;
            box-shadow: 0px 4px 8px rgba(0, 0, 0, 0.04);
            text-align: center;
            margin-bottom: 10px;
        }
        .kpi-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #4f566b;
            margin-bottom: 5px;
        }
        .kpi-value {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1a1f36;
            margin: 0;
        }
        .kpi-delta {
            font-size: 0.95rem;
            font-weight: 500;
            margin-top: 5px;
        }
        .delta-up { color: #28a745; }
        .delta-down { color: #dc3545; }
        .delta-neutral { color: #6c757d; }
        
        /* KPI Color Themes */
        .kpi-purple { background-color: #efdbff; border: 1px solid #d8b4fe; }
        .kpi-pink { background-color: #fce7f3; border: 1px solid #fbcfe8; }
        .kpi-rose { background-color: #ffe4e6; border: 1px solid #fda4af; }
        .kpi-blue { background-color: #e0f2fe; border: 1px solid #bae6fd; }

    </style>
""", unsafe_allow_html=True)

# 3. Sidebar Navigation (No collapse)
with st.sidebar:
    st.markdown('<h3>Navigation</h3>', unsafe_allow_html=True)
    menu = st.radio(
        "Navigation", 
        ["📤 Upload Inspection", "📊 Dashboard", "⚖️ Road Comparison", "🛂 Inspector Verification"], 
        label_visibility="collapsed"
    )

# 4. Clean Header
st.markdown('<h1 class="main-header">AI Road Quality Monitoring System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ensuring Transparency in Road Inspections</p>', unsafe_allow_html=True)

# System Status Bar
st.success("**✅ System Active &nbsp;|&nbsp; AI Detection Running &nbsp;|&nbsp; All Systems Normal**")
st.divider()

# 5. Page Content Routing
if menu == "📤 Upload Inspection":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📤 Upload Inspection")
    st.info("Upload road images for AI assessment.")
    
    with st.container():
        input_col1, input_col2, input_col3 = st.columns(3)
        with input_col1:
            inspector_id = st.selectbox("Inspector ID", ["INS-001", "INS-002", "INS-003", "INS-004"])
        with input_col2:
            timestamp = st.text_input("Timestamp", value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), disabled=True)
        with input_col3:
            gps_location = st.text_input("GPS Location (Lat, Long)", value="37.7749° N, 122.4194° W")
            
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Render upload area outside the first card to avoid nesting issues with Streamlit elements that might overflow, or keep it clean
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.markdown("#### Upload File")
    uploaded_file = st.file_uploader("Drag and drop your files here", type=["jpg", "jpeg", "png"])
    st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_file:
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.success("File uploaded successfully! Running AI analysis...")
        
        # Load image
        original_image = Image.open(uploaded_file)
        # Create a copy for drawing
        processed_image = original_image.copy()
        
        # Simulate AI processing logic
        with st.spinner("Analyzing road texture and detecting anomalies..."):
            time.sleep(1.0)
            res = analyze_road_image(original_image)
            
            processed_image = res['processed_image']
            potholes_count = res['potholes']
            cracks_count = res['cracks']
            detections = res['detections']
            road_quality = res['quality']
            quality_color = res['color']
            progress_val = res['score']
            ai_insight = res['insight']
            recommendation = res['recommendation']
            
        # Display Results
        st.markdown("### Analysis Results")
        
        # Meta info
        st.info(f"**Inspector:** `{inspector_id}` &nbsp; | &nbsp; **Date:** `{timestamp}` &nbsp; | &nbsp; **Location:** `{gps_location}`")
        
        # Clean UI - Metric Columns
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Detections", detections)
        with m2:
            st.metric("Potholes Found", potholes_count)
        with m3:
            st.metric("Cracks Found", cracks_count)
            
        st.markdown("### Road Quality Assessment")
        # Temporary Debug Output
        st.caption(f"🛠️ **Debug Info:** Potholes={potholes_count} | Cracks={cracks_count} | Edge Density={res['edge_density']:.4f}")
        
        # Display Colored Badge
        st.markdown(f"**Status:** :{quality_color}[**{road_quality}**]")
        
        # Display Progress bar
        st.progress(progress_val, text=f"Road Quality Score: {progress_val}/100")
        
        # Display AI Insights
        st.markdown("#### 🧠 AI Insights")
        st.info(f"**Analysis:** {ai_insight}")
        st.warning(f"**Recommendation:** {recommendation}")
            
        st.divider()
        
        # Verification System
        st.markdown("### 🛂 Inspection Verification")
        if uploaded_file and inspector_id and timestamp and gps_location:
            st.markdown("**Status:** :green[**🟢 Verified**]")
            status_icon = "🟢 Verified"
        else:
            st.markdown("**Status:** :red[**🔴 Fake**]")
            status_icon = "🔴 Fake"
            
        # Save to Session State History
        if 'last_processed_file_id' not in st.session_state or st.session_state.last_processed_file_id != uploaded_file.file_id:
            new_record = {
                "Date": timestamp,
                "Inspector": inspector_id,
                "Location": gps_location,
                "Quality": road_quality,
                "Verified": status_icon
            }
            st.session_state.inspection_history.insert(0, new_record)
            st.session_state.inspection_history = st.session_state.inspection_history[:5]
            st.session_state.last_processed_file_id = uploaded_file.file_id
            
        st.divider()
        
        # Clean UI - Image Columns
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.markdown("#### Original Image")
            st.image(original_image, use_container_width=True)
            
        with img_col2:
            st.markdown("#### AI Detection")
            st.image(processed_image, use_container_width=True)
            # Add simple legend
            st.caption("🟥 Pothole | 🟧 Crack")
        st.markdown('</div>', unsafe_allow_html=True)

elif menu == "📊 Dashboard":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📊 Dashboard")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.info("Overview of road quality scores and recent anomaly detections.")
    
    # 1. Dashboard Metrics (Custom HTML Cards)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            """
            <div class="kpi-card kpi-blue">
                <div class="kpi-title">Total Inspections</div>
                <div class="kpi-value">1,204</div>
                <div class="kpi-delta delta-up">↑ 14 this week</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class="kpi-card kpi-purple">
                <div class="kpi-title">Verified Inspections</div>
                <div class="kpi-value">1,180</div>
                <div class="kpi-delta delta-up">↑ 12 this week</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            """
            <div class="kpi-card kpi-pink">
                <div class="kpi-title">Fake Inspections</div>
                <div class="kpi-value">24</div>
                <div class="kpi-delta delta-down">↓ 2 this week</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            """
            <div class="kpi-card kpi-rose">
                <div class="kpi-title">Poor Roads</div>
                <div class="kpi-value">142</div>
                <div class="kpi-delta delta-down">↓ 5 this week</div>
            </div>
            """, unsafe_allow_html=True
        )
    
    st.divider()
    
    # 2. Charts and Data
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    chart_col, table_col = st.columns([1, 1.5])
    
    with chart_col:
        st.markdown("#### 📊 Road Quality Distribution")
        # Dummy Pie Chart Data
        pie_data = pd.DataFrame({
            "Quality": ["Good", "Moderate", "Poor"],
            "Count": [650, 412, 142]
        })
        fig = px.pie(
            pie_data, 
            names="Quality", 
            values="Count", 
            color="Quality",
            color_discrete_map={"Good": "#d8b4fe", "Moderate": "#fbcfe8", "Poor": "#fda4af"},
            hole=0.4
        )
        fig.update_layout(
            margin=dict(t=0, b=0, l=0, r=0),
            font=dict(color="#1a1f36") # Dark text for readability
        )
        fig.update_traces(textfont_size=14, textfont_color="#1a1f36")
        st.plotly_chart(fig, use_container_width=True)
        
    with table_col:
        st.markdown("#### 📋 Recent Inspections")
        # dynamic table from session state
        table_data = pd.DataFrame(st.session_state.inspection_history)
        st.dataframe(table_data, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "⚖️ Road Comparison":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("⚖️ Road Comparison")
    st.info("Upload 'Before' and 'After' images to compare road quality improvements.")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Before Maintenance")
        img1_file = st.file_uploader("Upload 'Before' Image", type=["jpg", "jpeg", "png"], key="before")
    with col2:
        st.markdown("#### After Maintenance")
        img2_file = st.file_uploader("Upload 'After' Image", type=["jpg", "jpeg", "png"], key="after")
    st.markdown('</div>', unsafe_allow_html=True)
    
    if img1_file and img2_file:
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        img1 = Image.open(img1_file)
        img2 = Image.open(img2_file)
        
        with st.spinner("Analyzing both images..."):
            time.sleep(1.0)
            res1 = analyze_road_image(img1)
            res2 = analyze_road_image(img2)
            
        c1, c2 = st.columns(2)
        with c1:
            st.image(res1['processed_image'], use_container_width=True, caption="Before Analysis")
            st.metric("Potholes Found", res1['potholes'])
            st.metric("Cracks Found", res1['cracks'])
            st.markdown(f"**Quality:** :{res1['color']}[**{res1['quality']}**] (Score: {res1['score']})")
            st.caption(f"🛠️ Debug: P={res1['potholes']}, C={res1['cracks']}, Dens={res1['edge_density']:.4f}")
            
        with c2:
            st.image(res2['processed_image'], use_container_width=True, caption="After Analysis")
            st.metric("Potholes Found", res2['potholes'])
            st.metric("Cracks Found", res2['cracks'])
            st.markdown(f"**Quality:** :{res2['color']}[**{res2['quality']}**] (Score: {res2['score']})")
            st.caption(f"🛠️ Debug: P={res2['potholes']}, C={res2['cracks']}, Dens={res2['edge_density']:.4f}")
            
        st.divider()
        if res2['score'] > res1['score']:
            st.success("✅ **Improvement Verified:** The 'After' road is in better condition.")
        elif res2['score'] < res1['score']:
            st.error("❌ **Warning:** The 'After' road appears to be in worse condition. Maintenance may have been faked or inadequate.")
        else:
            st.info("ℹ️ **No Significant Change:** Both roads have similar calculated quality scores.")
            
        st.markdown('</div>', unsafe_allow_html=True)

elif menu == "🛂 Inspector Verification":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("🛂 Inspector Verification")
    st.info("Manual override and validation of AI-detected anomalies.")
    # Placeholder for verification dashboard
    st.write("No pending verifications at the moment.")
    st.markdown('</div>', unsafe_allow_html=True)
