# HiRes AI Studio
Browser-based AI image super-resolution for photos and raster logos. No backend or API key. Uses UpscalerJS / ESRGAN Slim and TensorFlow.js loaded via jsDelivr. Images are processed on the device. An internet connection is needed to load dependencies and model weights.

## Deploy on GitHub Pages
1. Create a new public repository named `hires-ai` at https://github.com/new (initialize with a README if using the ChatGPT connector).
2. Upload `index.html` to the root of the main branch and commit it.
3. Open Settings > Pages. Under Build and deployment, choose Deploy from a branch > main > /(root) > Save.
4. Use the URL displayed by GitHub Pages when the deployment is complete.

## Features and limitations
- 2x or 4x ESRGAN AI, with a separate 8K longest-edge target (AI plus standard resizing). All sizes preserve aspect ratio; a 32 megapixel / 8192 pixel output limit applies.
- Inputs are restricted to PNG/JPEG/WEBP, 25 MB, and 50 MP. AI input is downsampled if longer than 1536 px or larger than 1.4 MP to reduce browser memory pressure. Results can be slower on phones and CPUs.
- Logo mode prefers PNG and a white matte for AI inference; the original alpha mask is resized and restored. Not vector tracing, and small text/edges may change. JPEG flattens alpha onto white.
- CDN dependencies are necessary. This prototype has not been end-to-end tested with live model downloads. No guarantee of restoration of true lost detail.

AI library: https://upscalerjs.com/ (MIT). Model documentation: https://upscalerjs.com/models/available/upscaling/esrgan-slim/.
