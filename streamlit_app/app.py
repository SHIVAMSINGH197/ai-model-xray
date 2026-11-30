import os
import tempfile
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from fpdf import FPDF
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input

try:
    from supabase_client import (
        sign_up_doctor, sign_in_doctor, 
        save_scan_to_supabase, fetch_patient_records
    )
except ModuleNotFoundError:
    from streamlit_app.supabase_client import (
        sign_up_doctor, sign_in_doctor, 
        save_scan_to_supabase, fetch_patient_records
    )

# 1. Page Configuration
st.set_page_config(
    page_title="PULMA AI | Cloud Clinical Diagnostic Hub",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom Styling
st.markdown("""
    <style>
    .main { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; }
    h1, h2, h3 { color: #38bdf8 !important; font-family: 'Inter', sans-serif; font-weight: 700; }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4);
        margin-bottom: 16px;
    }
    .badge { padding: 6px 14px; border-radius: 50px; font-size: 0.85rem; font-weight: 600; display: inline-block; }
    .badge-normal { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid #22c55e; }
    .badge-danger { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid #ef4444; }
    .badge-warning { background: rgba(234, 179, 8, 0.2); color: #fde047; border: 1px solid #eab308; }
    </style>
""", unsafe_allow_html=True)

# 3. Session State Management
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "user_name" not in st.session_state:
    st.session_state.user_name = ""

# --- AUTHENTICATION PORTAL ---
if not st.session_state.authenticated:
    st.markdown("""
        <div style='text-align: center; padding: 20px 0;'>
            <h1 style='font-size: 2.8rem;'>🫁 PULMA AI Cloud Diagnostic Hub</h1>
            <p style='color: #94a3b8;'>Cloud-Connected Diagnostic Platform for Medical Professionals</p>
        </div>
    """, unsafe_allow_html=True)

    auth_tab1, auth_tab2 = st.tabs(["🔑 Sign In", "📝 Create Account"])
    
    with auth_tab1:
        col_a, col_b, col_c = st.columns([1, 2, 1])
        with col_b:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            u_email = st.text_input("Email Address", key="login_email")
            p_word = st.text_input("Password", type="password", key="login_pass")
            if st.button("Access Workspace", use_container_width=True):
                if u_email and p_word:
                    success, full_name, user_mail = sign_in_doctor(u_email.strip(), p_word)
                    if success:
                        st.session_state.authenticated = True
                        st.session_state.user_email = user_mail
                        st.session_state.user_name = full_name
                        st.rerun()
                    else:
                        st.error(f"Sign in failed: {full_name}")
                else:
                    st.warning("Please enter your email and password.")
            st.markdown('</div>', unsafe_allow_html=True)

    with auth_tab2:
        col_a, col_b, col_c = st.columns([1, 2, 1])
        with col_b:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            reg_name = st.text_input("Full Name (e.g. Shivam Singh)")
            reg_email = st.text_input("Email Address", key="reg_email")
            reg_pass = st.text_input("Password (min 6 characters)", type="password", key="reg_pass")
            if st.button("Create Account", use_container_width=True):
                if reg_name and reg_email and reg_pass:
                    ok, msg = sign_up_doctor(reg_email.strip(), reg_pass, reg_name.strip())
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
                else:
                    st.warning("Please fill in all fields.")
            st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# --- SIDEBAR: USER PROFILE & CLOUD RECORDS ---
with st.sidebar:
    st.markdown(f"### 👤 {st.session_state.user_name}")
    st.caption(f"Account: `{st.session_state.user_email}`")
    
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user_email = ""
        st.session_state.user_name = ""
        st.rerun()

    st.markdown("---")
    st.markdown("### ☁️ Saved Patient Records & Scans")
    try:
        records = fetch_patient_records(st.session_state.user_email)
        if records:
            # Group records by Patient ID
            patient_groups = {}
            for r in records:
                pid = r.get("patient_id", "Unknown")
                patient_groups.setdefault(pid, []).append(r)

            for pid, rec_list in patient_groups.items():
                pname = rec_list[0].get("patient_name", "Patient")
                with st.expander(f"📁 {pname} (`{pid}` - {len(rec_list)} scan(s))"):
                    for idx, rec in enumerate(rec_list, 1):
                        st.markdown(f"**Scan #{idx}: {rec['diagnosis']}** ({rec['confidence']:.1f}%)")
                        date_str = str(rec.get('created_at', ''))[:19].replace('T', ' ')
                        st.caption(f"📅 {date_str}")
                        st.markdown(f"[📄 View & Download Cloud PDF]({rec['pdf_url']})")
                        st.divider()
        else:
            st.caption("No cloud patient records saved yet.")
    except Exception as e:
        st.caption(f"Database sync message: {e}")

# --- GRAD-CAM & PDF GENERATOR ---
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if len(layer.output_shape) == 4:
            return layer.name
    return "conv5_block16_concat"

def generate_gradcam(img_array, model):
    last_conv_layer_name = get_last_conv_layer(model)
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def overlay_gradcam(original_img, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (original_img.size[0], original_img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    original_arr = np.array(original_img)
    superimposed_img = np.uint8(heatmap * alpha + original_arr * (1 - alpha))
    return Image.fromarray(superimposed_img)

def generate_pdf_report(user_name, patient_name, patient_id, pred_class, confidence, probabilities, classes, orig_img, cam_img):
    pdf = FPDF()
    pdf.add_page()
    
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 30, 'F')
    pdf.set_text_color(56, 189, 248)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "PULMA AI - Clinical Radiograph Diagnostic Report", ln=True, align="C")
    
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 10)
    pdf.ln(10)
    pdf.cell(100, 6, f"Evaluator / Clinician: {user_name}", ln=False)
    pdf.cell(0, 6, f"Patient ID / MRN: {patient_id}", ln=True)
    pdf.cell(100, 6, f"Patient Name: {patient_name}", ln=False)
    pdf.cell(0, 6, f"Primary AI Diagnosis: {pred_class} ({confidence:.2f}%)", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Differential Probability Spectrum:", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for c, p in zip(classes, probabilities):
        pdf.cell(0, 5, f" - {c}: {p*100:.2f}%", ln=True)
    pdf.ln(5)
    
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f1, \
         tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f2:
        orig_img.save(f1.name)
        cam_img.save(f2.name)
        pdf.image(f1.name, x=15, y=95, w=85)
        pdf.image(f2.name, x=110, y=95, w=85)
        f1_path, f2_path = f1.name, f2.name
    
    pdf.set_xy(15, 185)
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(85, 5, "Original Chest Radiograph", align="C")
    pdf.cell(95, 5, "Grad-CAM Activation Heatmap", align="C")
    
    pdf_bytes = pdf.output()
    os.unlink(f1_path)
    os.unlink(f2_path)
    return bytes(pdf_bytes)

# --- LOAD MODEL ---
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model("models/best_model.keras", compile=False)

try:
    model = load_my_model()
except Exception as e:
    st.error(f"⚠️ Model loading error: {str(e)}")
    st.stop()

classes = ["COVID", "Cancer", "Normal", "Pneumonia", "Tuberculosis"]

# --- DASHBOARD MAIN WORKSPACE ---
st.markdown("""
    <div style='text-align: center; padding: 10px 0 25px 0;'>
        <h1 style='font-size: 2.5rem; margin-bottom: 5px;'>🫁 PULMA AI Diagnostic Hub</h1>
        <p style='color: #94a3b8; font-size: 1rem;'>Deep Learning Screening Suite with Supabase Cloud Integration</p>
        <span class="badge badge-normal">5-Class Multi-Pathology</span>
        <span class="badge badge-normal">PostgreSQL Cloud Sync</span>
    </div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📥 Patient Digital Media Input")
    uploaded_file = st.file_uploader("Upload Chest Radiograph", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    patient_name = st.text_input("Patient Full Name", value="Jane Doe")
    patient_id = st.text_input("Patient Case / MRN ID", value="PX-89104")

    if uploaded_file is not None:
        try:
            raw_image = Image.open(uploaded_file).convert("RGB")
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.image(raw_image, caption="Uploaded Radiograph", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error loading image: {str(e)}")
    else:
        st.markdown("""
            <div class="metric-card" style="text-align: center; color: #64748b; padding: 50px 20px;">
                <p style="font-size: 3.5rem; margin-bottom: 8px;">📊</p>
                <p>Upload a chest radiograph to start automated inference and Grad-CAM generation.</p>
            </div>
        """, unsafe_allow_html=True)

with col2:
    st.markdown("### 📊 Automated AI Diagnostics & XAI")
    
    if uploaded_file is not None:
        try:
            # 1. Resize Image
            img_resized = raw_image.resize((224, 224))
            img_array = np.array(img_resized, dtype=np.float32)
            
            # 2. Ensure 3-channel RGB format
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            elif img_array.shape[2] == 4:
                img_array = img_array[:, :, :3]
                
            img_batch = np.expand_dims(img_array, axis=0)
            img_batch_preprocessed = preprocess_input(img_batch.copy())

            with st.spinner("Analyzing radiograph & generating activation map..."):
                predictions = model.predict(img_batch_preprocessed, verbose=0)[0]
                max_idx = np.argmax(predictions)
                confidence = float(predictions[max_idx] * 100)
                predicted_class = classes[max_idx]
                
                heatmap = generate_gradcam(img_batch_preprocessed, model)
                gradcam_image = overlay_gradcam(raw_image, heatmap)

            if predicted_class == "Normal":
                status_badge = '<span class="badge badge-normal">Clear Architecture</span>'
            elif predicted_class in ["Cancer", "COVID", "Tuberculosis"]:
                status_badge = '<span class="badge badge-danger">Critical Pathology Alert</span>'
            else:
                status_badge = '<span class="badge badge-warning">Pathology Detected</span>'

            st.markdown(f"""
                <div class="metric-card">
                    <p style="color: #94a3b8; text-transform: uppercase; font-size: 0.8rem; font-weight: 600; margin-bottom: 5px;">Primary Condition Analysis</p>
                    <h2 style="margin: 0; font-size: 2.2rem; color: #fff !important;">{predicted_class} ({confidence:.1f}%)</h2>
                    <div style="margin-top: 10px;">{status_badge}</div>
                </div>
            """, unsafe_allow_html=True)

            raw_percentages = (predictions * 100).tolist()
            percentage_text = [f"{val:.1f}%" for val in raw_percentages]

            fig = go.Figure(go.Bar(
                x=raw_percentages,
                y=classes,
                orientation='h',
                text=percentage_text,
                textposition='outside',
                textfont=dict(color='#f8fafc', size=12),
                marker=dict(
                    color=['#22c55e' if c == "Normal" else '#ef4444' if c == predicted_class else '#38bdf8' for c in classes]
                )
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=90, r=60, t=10, b=10),
                height=220,
                font=dict(color='#f8fafc', size=12),
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', range=[0, 120]),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            st.markdown("#### 🎯 Grad-CAM Attention Map")
            st.image(gradcam_image, caption=f"Attention mapping for {predicted_class}", use_container_width=True)

            # Generate PDF buffer
            pdf_bytes = generate_pdf_report(
                st.session_state.user_name, patient_name, patient_id, 
                predicted_class, confidence, predictions, classes, raw_image, gradcam_image
            )
            
            col_save, col_dl = st.columns([1, 1])
            with col_save:
                if st.button("☁️ Save Record & PDF to Cloud", use_container_width=True):
                    with st.spinner("Uploading report to Supabase bucket..."):
                        public_url = save_scan_to_supabase(
                            st.session_state.user_email, st.session_state.user_name,
                            patient_name, patient_id, predicted_class, confidence, pdf_bytes
                        )
                    st.success("✅ Diagnostic record & PDF saved to Supabase!")
                    st.rerun()

            with col_dl:
                st.download_button(
                    label="📄 Download PDF Locally",
                    data=pdf_bytes,
                    file_name=f"{patient_id}_diagnostic_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
        except Exception as err:
            st.error(f"Inference error: {str(err)}")
    else:
        st.markdown("""
            <div class="metric-card" style="text-align: center; color: #64748b; padding: 50px 20px;">
                <p>Upload a radiograph to view the AI diagnosis, Grad-CAM attention map, and PDF generator.</p>
            </div>
        """, unsafe_allow_html=True)