import os
from datetime import datetime
from supabase import create_client, Client

# Strict base URL (no trailing slash or subpaths)
SUPABASE_URL = "https://jyzcicpngyaguztugbhi.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Imp5emNpY3BuZ3lhZ3V6dHVnYmhpIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc4Njg1NzkxNCwiZXhwIjoyMTAyNDMzOTE0fQ.m0b0qvPZzCe9juAXo9NN0enFSmFCbFJ7xbuEvEvn9gw"
BUCKET_NAME = "diagnostic_reports"

def get_supabase() -> Client:
    return create_client(SUPABASE_URL.strip().rstrip("/"), SUPABASE_KEY.strip())

# 1. Clinician Authentication APIs
def sign_up_doctor(email, password, full_name):
    supabase = get_supabase()
    try:
        res = supabase.auth.sign_up({
            "email": email.strip(),
            "password": password,
            "options": {"data": {"full_name": full_name.strip()}}
        })
        if res.user is None:
            return False, "Registration failed. Check if email is valid."
        return True, "Account registered successfully! You can now log in."
    except Exception as e:
        return False, str(e)

def sign_in_doctor(email, password):
    supabase = get_supabase()
    try:
        res = supabase.auth.sign_in_with_password({
            "email": email.strip(),
            "password": password
        })
        if res.user is None:
            return False, "Invalid credentials", None
        doctor_name = res.user.user_metadata.get("full_name", email)
        return True, doctor_name, res.user.email
    except Exception as e:
        return False, str(e), None

# 2. PDF Storage & Database Record Insertion
def save_scan_to_supabase(doctor_email, doctor_name, patient_name, patient_id, diagnosis, confidence, pdf_bytes):
    supabase = get_supabase()
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = f"{patient_id.strip()}_{timestamp_str}.pdf"
    
    # Upload PDF report to bucket
    supabase.storage.from_(BUCKET_NAME).upload(
        path=file_path,
        file=pdf_bytes,
        file_options={"content-type": "application/pdf"}
    )
    
    pdf_url = supabase.storage.from_(BUCKET_NAME).get_public_url(file_path)
    
    # Store complete metadata in PostgreSQL
    res = supabase.table("patient_records").insert({
        "doctor_email": doctor_email.strip(),
        "doctor_name": doctor_name.strip(),
        "patient_name": patient_name.strip(),
        "patient_id": patient_id.strip(),
        "diagnosis": diagnosis,
        "confidence": float(confidence),
        "pdf_url": pdf_url
    }).execute()
    
    return pdf_url

# 3. Retrieve Historical Patient Records
def fetch_patient_records(doctor_email):
    supabase = get_supabase()
    try:
        response = (
            supabase.table("patient_records")
            .select("*")
            .eq("doctor_email", doctor_email.strip())
            .order("created_at", desc=True)
            .execute()
        )
        return response.data if response.data else []
    except Exception as e:
        print(f"Error fetching patient records: {e}")
        return []