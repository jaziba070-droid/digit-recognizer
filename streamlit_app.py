import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from streamlit_drawable_canvas import st_canvas

from model import DigitCNN

@st.cache_resource
def load_model():
    model = DigitCNN()
    model.load_state_dict(torch.load("digit_model.pth", weights_only=True))
    model.eval()
    return model

st.title("Handwritten Digit Recognizer")
st.write("Draw one digit (0-9) in the middle of the box.")

drawing = st_canvas(
    fill_color="#000000",
    stroke_width=20,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if drawing.image_data is not None:
    rgba = Image.fromarray(drawing.image_data.astype("uint8"), "RGBA")
    black = Image.new("RGBA", rgba.size, "black")
    image = Image.alpha_composite(black, rgba).convert("L")
    box = image.getbbox()

    if box:
        digit = image.crop(box)
        digit.thumbnail((20, 20))
        small = Image.new("L", (28, 28), 0)
        small.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
        x = transforms.ToTensor()(small).unsqueeze(0)

        with torch.no_grad():
            chances = torch.softmax(load_model()(x), dim=1)[0]

        answer = chances.argmax().item()
        st.success(f"I think it is {answer} ({chances[answer] * 100:.1f}%)")