## Digit Recogniser (MNIST)

### Overview
Modular PyTorch project for MNIST digit recognition with CLI training and a Gradio UI for interactive inference.

### Project Structure
```
digit_recogniser/
  digit_recogniser/
    __init__.py
    models.py
    data.py
    inference.py
    train.py
  pretrained/
    model.pth             # pretrained weights
  webapp.py
  requirements.txt
```

### Setup
```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

### Quick Start (Using Pretrained Model)
```bash
# Run the webapp with the included pretrained model
venv\Scripts\python webapp.py

# Or explicitly specify the pretrained model path
venv\Scripts\python webapp.py --model-path pretrained/model.pth
```

### Training Your Own Model
```bash
# Train and save to pretrained folder
venv\Scripts\python -m digit_recogniser.train --epochs 5 --model-out pretrained/model.pth

# Run webapp with your trained model
venv\Scripts\python webapp.py --model-path pretrained/model.pth
```

### Run Gradio App
```bash
# Default (uses pretrained/model.pth)
venv\Scripts\python webapp.py

# Or specify custom model path
venv\Scripts\python webapp.py --model-path path/to/your/model.pth
```
