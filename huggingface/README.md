---
title: HiRes Cloud GPU
emoji: 🖼️
colorFrom: green
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
---
# HiRes Cloud GPU
Real-ESRGAN cloud backend for HiRes AI Studio. Choose public Gradio ZeroGPU hardware when creating this Space. Upload the three files in this folder into the Space root, not a nested folder. Wait until the Space status is Running. Test the Enhance button with a small non-sensitive image. Then enter your Space ID (username/hires-ai) in HiRes and choose Cloud GPU. The API is /enhance and returns a PNG, a small preview, and a status string. No token is embedded in the website. Public Spaces can be called by other users and quota limits apply. Images are transferred to the Space and temporary outputs are managed by Gradio cache cleanup; do not upload confidential material. The app uses official Real-ESRGAN 4× general and anime checkpoints, with resizing for other targets. https://github.com/xinntao/Real-ESRGAN
