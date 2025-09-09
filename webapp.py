import argparse
import numpy as np
from PIL import Image
import gradio as gr

from digit_recogniser.inference import DigitPredictor


def main():
    parser = argparse.ArgumentParser(description="Digit Recogniser Web App")
    parser.add_argument("--model-path", default="pretrained/model.pth", 
                       help="Path to the trained model file")
    args = parser.parse_args()
    
    predictor = DigitPredictor(args.model_path)

    def predict_digit(canvas_data):
        if canvas_data is None or canvas_data['composite'] is None:
            return "Please draw a digit!"
        image_np = canvas_data['composite']
        pred = predictor.predict_from_rgba_numpy(image_np)
        return f"Predicted Digit: {pred}"

    def create_black_background(width, height):
        img = Image.new('RGBA', (width, height), (0, 0, 0, 255))
        return img

    # Define constants for image size
    CANVAS_WIDTH = 200
    CANVAS_HEIGHT = 200

    # Create the initial black background image
    initial_background_image = create_black_background(CANVAS_WIDTH, CANVAS_HEIGHT)

    # Define a function to reset the ImageEditor to a blank black canvas
    def reset_canvas():
        return {
            "background": create_black_background(CANVAS_WIDTH, CANVAS_HEIGHT),
            "layers": [],
            "composite": create_black_background(CANVAS_WIDTH, CANVAS_HEIGHT)
        }

    with gr.Blocks() as demo:
        gr.Markdown("## 🧠 Handwritten Digit Recognizer")
        gr.Markdown("Draw a digit (0–9) and the AI will predict it.")

        with gr.Row():
            image_editor = gr.ImageEditor(
                value={
                    "background": initial_background_image,
                    "layers": [],
                    "composite": initial_background_image
                },
                brush=gr.Brush(
                    default_size=10,
                    colors=["white"],
                    color_mode="fixed"
                ),
                width=CANVAS_WIDTH,
                height=CANVAS_HEIGHT,
                type="numpy",
                image_mode="RGBA",
                interactive=True,
                sources=[], # Hide upload, webcam, clipboard
                show_download_button=False, # Hide download button
            )
            
            output_text = gr.Textbox(label="Prediction")

        with gr.Row():
            submit_btn = gr.Button("Predict Digit")
            # Custom Clear button
            clear_btn = gr.Button("Clear Drawing")

        # Connect events
        submit_btn.click(
            fn=predict_digit,
            inputs=image_editor,
            outputs=output_text
        )

        # When the custom clear button is clicked, reset the image_editor
        clear_btn.click(
            fn=reset_canvas,
            inputs=None, # No inputs needed for resetting
            outputs=image_editor
        )

    demo.launch()


if __name__ == "__main__":
    main()