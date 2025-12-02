# 🌍 Multilingual Image Captioning System

## 📌 Overview
This Multilingual Image Captioning System uses BLIP to generate English descriptions for images, then translates them into French and Arabic via Helsinki-NLP models. Its Gradio interface allows users to upload images and instantly get captions in three languages, enhancing visual content understanding and accessibility across linguistic barriers.

## ✨ Key Features
*   **Image Captioning**: Generates descriptive text in English from uploaded images using the BLIP model.
*   **Caption Detail Control**: Offers options for "Simple" or "Detailed" caption generation.
*   **Multilingual Output**: Provides automatic translations of the English caption into French and Arabic.
*   **User-Friendly Web Interface**: An interactive UI built with Gradio for easy image upload and caption retrieval.

## 🚀 Technologies Used
*   **Python**: The core programming language.
*   **PIL (Pillow)**: For image manipulation.
*   **Hugging Face Transformers**:
    *   `BlipProcessor`, `BlipForConditionalGeneration`: For image captioning.
    *   `pipeline` (for `translation` task): To access pre-trained translation models.
*   **Gradio**: For creating the interactive web interface.
*   **Helsinki-NLP Translation Models**: Specifically `opus-mt-en-ar` (English to Arabic) and `opus-mt-en-fr` (English to French).
*   **PyTorch (`torch`)**: Underlying deep learning framework for Transformers models.
*   **SentencePiece (`sentencepiece`)**: Tokenizer dependency for translation models.

## 📁 Project Structure

## ⚙️ How It Works (Code Description)

The `app.py` script orchestrates the entire process, from loading models to serving the Gradio interface.

### 1. Model Loading
The script initializes the BLIP captioning model and two translation pipelines (English to French, English to Arabic) from Hugging Face Transformers.
```python
# BLIP Model for captioning
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Translation Models
translator_en_ar = pipeline("translation", model="Helsinki-NLP/opus-mt-en-ar")
translator_en_fr = pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
```
### 2. Caption Generation (`generate_caption` function)
This function takes an image (as a NumPy array from Gradio) and an option for detail level. It converts the image to a PIL object, tokenizes it using `BlipProcessor`, and then uses `BlipForConditionalGeneration` to produce an English caption.
```python
def generate_caption(img, use_detailed=False):
    img_input = Image.fromarray(img)
    inputs = processor(img_input, return_tensors="pt")
    
    generation_kwargs = {}
    if use_detailed: # Apply detailed generation parameters if requested
        generation_kwargs = {
            "max_length": 80, "min_length": 20, "num_beams": 5,
            "repetition_penalty": 1.2, "length_penalty": 1.5, "temperature": 0.7
        }
    
    out = model.generate(**inputs, **generation_kwargs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption
```
### 3. Text Translation (`translate_text` function)
This helper function takes English text and a specific translation pipeline. It passes the text through the pipeline to get the translated output.
```python
def translate_text(text, target_language_pipeline):
    result = target_language_pipeline(text, max_length=512)
    return result[0]['translation_text']
```

### 4. Image Processing Flow (`process_image` function)
This is the main function called by the Gradio interface. It orchestrates the process:
*   Calls `generate_caption` to get the English description.
*   Calls `translate_text` twice to translate the English caption into French and Arabic using their respective pipelines.
*   Returns all three captions.
```python
def process_image(img, detail_level):
    use_detailed = (detail_level == "Detailed")
    caption_en = generate_caption(img, use_detailed=use_detailed)
    
    caption_fr = translate_text(caption_en, translator_en_fr)
    caption_ar = translate_text(caption_en, translator_en_ar)
    
    return caption_en, caption_fr, caption_ar
```
### 5. Gradio Interface
A `gr.Interface` object is configured to link the `process_image` function to the UI elements (image input, radio buttons for detail level, and text outputs for each language).
```python
demo = gr.Interface(
    fn=process_image,
    inputs=[
        gr.Image(label="Image to Analyze"),
        gr.Radio(choices=["Simple", "Detailed"], value="Detailed", label="Caption Detail Level")
    ],
    outputs=[
        gr.Text(label="1. Description (English)"),
        gr.Text(label="2. Description (French)"),
        gr.Text(label="3. الوصف (Arabic)", rtl=True)
    ],
    title="Multilingual Image Captioning",
    description="Upload an image to get its description in English, French, and Arabic."
)
```
## 🛠️ Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YourUsername/YourRepoName.git
    cd YourRepoName
    ```
2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate # On Windows, use `venv\Scripts\activate`
    ```
3.  **Install dependencies:**
    Create a `requirements.txt` file in the root directory of your project with the following content:
    ```
    transformers
    Pillow
    gradio
    torch
    sentencepiece
    ```
    Then, install them:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: The BLIP model and translation models will be downloaded automatically by the `transformers` library on first run, which may take some time depending on your internet connection.)*

## 🚀 Usage

To launch the Gradio web interface, run the `app.py` script:

```bash
python app.py
```

Open your web browser and navigate to the local URL provided by Gradio (usually `http://127.0.0.1:7860`).

### Interface Instructions:
1.  **Upload Image**: Click on the image box to upload an image from your device.
2.  **Caption Detail Level**: Select "Simple" for a concise caption or "Detailed" for a more elaborate description.
3.  **View Descriptions**: The system will automatically generate and display the descriptions in English, French, and Arabic.

## 🖼️ Interface Screenshot

*(Please insert a screenshot of your Gradio interface here)*

`![Gradio Interface Screenshot](images/interface_screenshot.png)`
*(You might need to create an `images` folder and save your screenshot there, then update the path `images/interface_screenshot.png` accordingly.)*

## 🔮 Future Improvements
*   **Support for More Languages**: Integrate additional translation models to expand the linguistic coverage.
*   **Fine-tuning Models**: Fine-tune the BLIP or translation models on domain-specific datasets for enhanced accuracy in niche areas.
*   **Performance Optimization**: Implement optimizations for faster caption generation and translation, especially for deployment in production environments.
*   **Customizable Prompting**: Allow users to provide a custom text prompt to guide the captioning process (e.g., "a photo of a [object]").
*   **API Endpoint**: Provide a RESTful API endpoint for programmatic access to the captioning service.

## 👤 Authors
This project developed by:
*   [Haytam El Ouagari](https://github.com/Hunushi)
*   Contact: [haytamelouagari1@gmailcom](mailto:haytamelouagari1@gmailcom)
