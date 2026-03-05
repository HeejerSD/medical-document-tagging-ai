import streamlit as st
from typing import List
import os
import base64
from io import BytesIO
from PIL import Image

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


# -----------------------
# CSS (interface médicale)
# -----------------------

st.markdown("""
<style>

.main-title{
    text-align:center;
    color:#1f77b4;
    font-size:42px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:#555;
    margin-bottom:30px;
}

.stButton>button{
    background-color:#1f77b4;
    color:white;
    font-weight:bold;
    border-radius:8px;
    height:45px;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>

.extracted-box {
    border: 2px solid #c7d9ff;
    border-radius: 10px;
    padding: 20px;
    background-color: #f8fbff;
    margin-top: 15px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------
# NVIDIA MODEL
# -----------------------

os.environ["NVIDIA_API_KEY"] = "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"

model = "meta/llama-3.2-11b-vision-instruct"

llm = ChatNVIDIA(
    model=model,
    temperature=0
)


# -----------------------
# Pydantic Models
# -----------------------

class Doctor(BaseModel):
    name: str = Field(description="The name of the doctor")
    specialty: str = Field(description="The medical specialty of the doctor")


class Patient(BaseModel):
    name: str = Field(description="The name of the patient")
    age: int = Field(description="The age of the patient")
    disease: str = Field(description="The diagnosed disease")


class Medication(BaseModel):
    name: str = Field(description="The name of the prescribed medication")
    dosage: str = Field(description="The dosage of the medication")
    duration: str = Field(description="The duration of the treatment")


class MedicalCertificate(BaseModel):
    doctor: Doctor
    patient: Patient
    medications: List[Medication]


# -----------------------
# Parser
# -----------------------

parser = JsonOutputParser(pydantic_object=MedicalCertificate)

format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You extract medical information and return only JSON."),
    
    ("human",
     "Extract the information from this text.\n"
     "Text: {input}\n\n"
     "{format_instructions}")
])

prompt = prompt.partial(format_instructions=format_instructions)

chain = prompt | llm | parser


# -----------------------
# UI
# -----------------------

st.markdown('<div class="main-title">🏥 Medical Document Tagging</div>', unsafe_allow_html=True)

st.markdown(
'<div class="subtitle">Extract structured medical information from certificates and prescriptions</div>',
unsafe_allow_html=True
)

st.subheader("📄 Medical Document Input")

text = st.text_area(
    "✏️ Paste the medical certificate text",
    height=200
)

uploaded_image = st.file_uploader(
    "🖼 Upload a medical certificate image",
    type=["png", "jpg", "jpeg"]
)


# bouton centré
col1, col2, col3 = st.columns([1,2,1])

with col2:
    extract = st.button("🔎 Extract Medical Information")


# -----------------------
# EXTRACTION
# -----------------------

if extract:

    # CAS IMAGE
    if uploaded_image is not None:

        image = Image.open(uploaded_image)

        st.image(image, width=500)

        img_bytes = uploaded_image.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode()

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read all text in this medical certificate image."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    }
                ]
            }
        ]

        response = llm.invoke(message)

        extracted_text = response.content

        st.markdown('<div class="card-box">', unsafe_allow_html=True)

        st.subheader("📄 Extracted Information From Image")
        st.write(extracted_text)
        result = chain.invoke({"input": extracted_text})

        st.subheader("🧾 Extracted Medical Information")
        st.json(result)


    # CAS TEXTE
    elif text:

        result = chain.invoke({"input": text})

        st.subheader("🧾 Extracted Medical Information")
        st.json(result)


    # CAS ERREUR
    else:
        st.warning("Please paste a document or upload an image.")