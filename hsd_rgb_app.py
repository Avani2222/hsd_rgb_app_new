import streamlit as st
import os
import numpy as np
import tempfile
import zipfile
import pandas as pd
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import io

BANDS = 141
MAX_CANVAS_SIZE = 700


# ==============================
# HSD READERS
# ==============================
def try_read(buffer, X, Y, Z, dtype):
    RAW_len = X * Y * Z * np.dtype(dtype).itemsize
    if len(buffer) < RAW_len:
        raise ValueError("Too small")

    header_size = len(buffer) - RAW_len
    dat = np.frombuffer(buffer[header_size:], dtype=dtype)
    cube = np.reshape(dat, (Y, Z, X))
    return cube.transpose(0, 2, 1), Y, X


def auto_read_HSD(file_path):
    with open(file_path, "rb") as f:
        buffer = f.read()

    shapes = [(1920,1080,BANDS),(1280,1024,BANDS),(640,480,BANDS)]
    dtypes = [np.uint16, np.uint8, np.float32]

    for X,Y,Z in shapes:
        for dt in dtypes:
            try:
                cube,Y,X = try_read(buffer,X,Y,Z,dt)
                return cube.astype(np.float32),Y,X
            except:
                pass

    raise ValueError("Unknown HSD format")


# ==============================
# RGB PREVIEW
# ==============================
def get_rgb(cube,r,g,b):
    rgb = np.stack([cube[:,:,r],cube[:,:,g],cube[:,:,b]],axis=-1)
    rgb -= rgb.min()
    rgb /= (rgb.max()+1e-6)
    rgb *= 255
    return rgb.astype(np.uint8)


def resize_for_canvas(rgb):
    h,w = rgb.shape[:2]
    scale = max(h,w)/MAX_CANVAS_SIZE
    if scale>1:
        new_w,new_h=int(w/scale),int(h/scale)
        img=Image.fromarray(rgb).resize((new_w,new_h))
        return np.array(img),scale
    return rgb,1


# ==============================
# UI
# ==============================
st.title("HSD → RGB Tool")

st.sidebar.header("Band Selection")
BAND_R=int(st.sidebar.number_input("Red Band",value=60))
BAND_G=int(st.sidebar.number_input("Green Band",value=40))
BAND_B=int(st.sidebar.number_input("Blue Band",value=20))

uploaded_zip=st.file_uploader("Upload ZIP with HSD files",type="zip")

if uploaded_zip:

    # Extract files
    temp_dir=tempfile.mkdtemp()
    with zipfile.ZipFile(uploaded_zip,'r') as z:
        z.extractall(temp_dir)

    valid_files=[]
    for root,_,files in os.walk(temp_dir):
        for f in files:
            if f.lower().endswith(".hsd") and not f.startswith("."):
                valid_files.append(os.path.join(root,f))

    valid_files.sort()

    if len(valid_files)==0:
        st.error("No valid HSD files found")
        st.stop()

    # ==============================
    # MODE BUTTONS
    # ==============================
    colA,colB=st.columns(2)

    with colA:
        if st.button("🖼 Preview All RGB Images"):
            st.session_state.mode="preview"

    with colB:
        if st.button("✏️ Start Annotation"):
            st.session_state.mode="annotate"

    if "mode" not in st.session_state:
        st.info("Choose Preview or Annotation mode above")
        st.stop()

    # ==============================
    # PREVIEW MODE
    # ==============================
    if st.session_state.mode=="preview":

        st.header("All RGB Previews")

        for file in valid_files:
            try:
                cube,Y,X=auto_read_HSD(file)
                rgb=get_rgb(cube,BAND_R,BAND_G,BAND_B)
                rgb_small,_=resize_for_canvas(rgb)
                st.image(rgb_small,caption=os.path.basename(file))
            except:
                st.warning(f"Failed to read {os.path.basename(file)}")

        st.stop()

    # ==============================
    # ANNOTATION MODE
    # ==============================
    if "img_index" not in st.session_state:
        st.session_state.img_index=0

    col1,col2,col3=st.columns([1,2,1])

    with col1:
        if st.button("⬅ Previous"):
            st.session_state.img_index=max(0,st.session_state.img_index-1)
            st.session_state.pop("outputs",None)

    with col3:
        if st.button("Next ➡"):
            st.session_state.img_index=min(len(valid_files)-1,
                                           st.session_state.img_index+1)
            st.session_state.pop("outputs",None)

    path=valid_files[st.session_state.img_index]
    st.write(f"Image {st.session_state.img_index+1}/{len(valid_files)}")
    st.write(os.path.basename(path))

    try:
        cube,Y,X=auto_read_HSD(path)
        rgb=get_rgb(cube,BAND_R,BAND_G,BAND_B)
        rgb_small,scale=resize_for_canvas(rgb)

        st.image(rgb_small,caption="RGB Preview")

        canvas=st_canvas(
            stroke_width=3,
            stroke_color="#ff0000",
            background_image=Image.fromarray(rgb_small),
            height=rgb_small.shape[0],
            width=rgb_small.shape[1],
            drawing_mode="freedraw",
            key=f"canvas_{st.session_state.img_index}"
        )

        mask_full=None
        if canvas.image_data is not None:
            mask_small = canvas.image_data[:,:,3] > 0
            mask_img = Image.fromarray((mask_small*255).astype(np.uint8))
            mask_full = np.array(mask_img.resize((X,Y))) > 0

        if st.button("Save Mask + CSV + Annotated"):

            if mask_full is None or mask_full.sum()==0:
                st.error("Draw ROI first!")
            else:
                outputs={}

                buf_mask=io.BytesIO()
                Image.fromarray((mask_full*255).astype(np.uint8)).save(buf_mask,"PNG")
                outputs["mask"]=buf_mask.getvalue()

                pixels=cube[mask_full]
                df=pd.DataFrame(pixels)
                buf_csv=io.StringIO()
                df.to_csv(buf_csv,index=False)
                outputs["csv"]=buf_csv.getvalue().encode()

                annotated=rgb.copy()
                annotated[mask_full]=(
                    0.5*annotated[mask_full]+0.5*np.array([255,0,0])
                ).astype(np.uint8)

                buf_ann=io.BytesIO()
                Image.fromarray(annotated).save(buf_ann,"PNG")
                outputs["annot"]=buf_ann.getvalue()

                st.session_state.outputs=outputs
                st.success("Saved!")

        if "outputs" in st.session_state:
            st.download_button("Download Mask",
                st.session_state.outputs["mask"],
                file_name=os.path.basename(path)+"_mask.png")

            st.download_button("Download CSV",
                st.session_state.outputs["csv"],
                file_name=os.path.basename(path)+"_pixels.csv")

            st.download_button("Download Annotated Image",
                st.session_state.outputs["annot"],
                file_name=os.path.basename(path)+"_annotated.png")

    except Exception as e:
        st.error(f"Failed: {e}")
