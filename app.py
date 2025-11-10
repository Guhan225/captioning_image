
import streamlit as st
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

st.set_page_config(page_title="🖼️ Image Captioning Demo", page_icon="📸", layout="centered")

@st.cache_resource(show_spinner=False)
def load_model():
    model_name = "nlpconnect/vit-gpt2-image-captioning"
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, feature_extractor, tokenizer, device

model, feature_extractor, tokenizer, device = load_model()

st.title("🖼️ Image Captioning — Streamlit Demo")
st.markdown("Upload an image and get an automatic caption using a pretrained ViT + GPT-2 model.")

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
gen_button = st.button("Generate caption")

max_length = st.slider("Max caption length", 10, 50, 20)
num_beams = st.slider("Beam width", 1, 5, 3)
num_return_sequences = st.slider("Number of captions", 1, 3, 1)

def generate_caption(pil_img):
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    pixel_values = feature_extractor(images=pil_img, return_tensors="pt").pixel_values.to(device)
    gen_kwargs = {
        "max_length": max_length,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "early_stopping": True,
        "no_repeat_ngram_size": 2
    }
    output_ids = model.generate(pixel_values, **gen_kwargs)
    captions = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    return [c.strip() for c in captions]

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)
    if gen_button:
        with st.spinner("Generating caption..."):
            captions = generate_caption(image)
            st.success("Generated Caption(s):")
            for i, cap in enumerate(captions):
                st.write(f"**{i+1}.** {cap}")
else:
    st.info("Upload an image (JPG/PNG) to get started.")
