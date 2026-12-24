# Nike / Adidas Shoe Classifier

This project trains a convolutional neural network (CNN) to classify a shoe image as **Nike** or **Adidas**. A Flask web app lets you upload or drag and drop an image and displays the predicted brand with the model's confidence scores.

## Project workflow

1. **Prepare the labeled images.** Training images live in `Training/TRAIN`. Their filenames begin with `NIKE_` or `ADIDAS_`, which the notebook uses to assign labels.
2. **Preprocess the images.** `Nike_Adidas.ipynb` opens each image, converts it to grayscale, and resizes it to 120 × 120 pixels. It maps Nike to `[1, 0]` and Adidas to `[0, 1]`.
3. **Build the CNN.** The notebook uses convolution and max-pooling layers to extract image features, then flattens those features and uses dense layers to classify the image into two brands.
4. **Train and save the model.** The notebook trains on the prepared images for 10 epochs. The training cell saves the trained model as `nike_adidas.keras` in the project folder.
5. **Start the Flask app.** `app.py` loads the saved model and serves the upload page. The app preprocesses uploaded images in the same way as the notebook, gets the model's two class scores, and displays the predicted brand and confidence.
6. **Upload a shoe image.** In the browser, drop a file into the upload area or click to choose an image, then select **Identify this shoe**. The app processes the image in memory; it does not save the upload.

## Project structure

```text
DL_Project/
├── Nike_Adidas.ipynb     # Image preprocessing, CNN training, and model export
├── Training/
│   └── TRAIN/            # Labeled training images (NIKE_*.png, ADIDAS_*.png)
├── Testing/              # Example shoe image
├── app.py                # Flask application and prediction endpoint
├── nike_adidas.keras     # Trained model (created by running the notebook)
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Upload form and prediction result
└── static/
    └── style.css         # Web app styling
```

## Run the project

### 1. Install dependencies

Open a terminal in the project folder and run:

```powershell
python -m pip install -r requirements.txt
```

### 2. Train and export the model

Open `Nike_Adidas.ipynb` in Jupyter or VS Code. Run the notebook cells from the top through the training cell. This creates `nike_adidas.keras` in the project folder. If you already have a trained model file there, you can skip this step.

### 3. Start Flask

In the same project folder, run:

```powershell
python app.py
```

### 4. Classify a shoe image

Open <http://127.0.0.1:5000> in your browser. Drop an image onto the upload area or click it to select a file, then choose **Identify this shoe**. The upload limit is 8 MB.

Stop the local server with **Ctrl+C** in the terminal.

## Notes

- The saved model must be in the project folder and named `nike_adidas.keras`. If it is missing, run the notebook's training cell first.
- The model was trained on the images in `Training/TRAIN`; its predictions depend on the size and variety of that dataset. The displayed confidence is the model's score, not a guarantee that a shoe is authentic.
- Uploaded files are processed in memory and are not saved by the app.
