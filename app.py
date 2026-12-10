import streamlit as st
import numpy as np
import cv2
from PIL import Image
from huggingface_hub import hf_hub_download
import torch
import segmentation_models_pytorch as smp

REPO_ID = "anushkapat/surfaceguard-weights"
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
THRESHOLDS = [0.5, 0.4, 0.6, 0.5]
MIN_AREAS = [200, 200, 400, 800]

@st.cache_resource
def load_model():
    # Make sure filename matches what is in your Hugging Face repo (e.g., fpn_resnet34.zip or fpn_resnet34.pt)
    fpn_path = hf_hub_download(repo_id=REPO_ID, filename="fpn_resnet34.zip")
    model = smp.FPN("resnet34", encoder_weights=None, in_channels=1, classes=4)
    state = torch.load(fpn_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model

def predict_masks(model, gray_img):
    h, w = gray_img.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded = np.pad(gray_img, ((0, pad_h), (0, pad_w)), mode="constant")

    x = (padded.astype(np.float32) / 255.0 - 0.5) / 0.25
    t_orig = torch.from_numpy(x)[None, None, :, :]
    t_hflip = torch.flip(t_orig, dims=[3])
    t_vflip = torch.flip(t_orig, dims=[2])

    with torch.no_grad():
        p_orig = torch.sigmoid(model(t_orig))
        p_hflip = torch.flip(torch.sigmoid(model(t_hflip)), dims=[3])
        p_vflip = torch.flip(torch.sigmoid(model(t_vflip)), dims=[2])
        probs = ((p_orig + p_hflip + p_vflip) / 3.0)[0, :, :h, :w].numpy()

    masks = []
    for i in range(4):
        mask = (probs[i] > THRESHOLDS[i]).astype(np.uint8)
        if mask.sum() < MIN_AREAS[i]:
            mask[:] = 0
        masks.append(mask)
    return masks

model = load_model()

st.title("SurfaceGuard AI: Steel Surface Defect Segmentation")
up = st.file_uploader("Upload a steel strip image", type=["png", "jpg", "jpeg"])

if up is not None:
    rgb = np.array(Image.open(up).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    st.image(rgb, caption="Uploaded Steel Strip", use_container_width=True)

    with st.spinner("Running segmentation with TTA..."):
        masks = predict_masks(model, gray)

    found_any = False
    for cls_name, mask in zip(CLASSES, masks):
        area = int(mask.sum())
        if area > 0:
            found_any = True
            overlay = rgb.copy()
            overlay[mask == 1] = [255, 0, 0]
            blended = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)
            st.subheader(f"{cls_name} — Detected ({area} pixels)")
            st.image(blended, use_container_width=True)

    if not found_any:
        st.success("No defects detected (all masks empty).")