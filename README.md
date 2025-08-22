# Pre-Training and Fine-Tuning with PyTorch

## Project Overview

This project focuses on pre-training and fine-tuning a transformer-based neural network using PyTorch. The core idea is to leverage a larger, general-domain dataset (magazine articles) for pre-training to capture broad language understanding, and then fine-tune the model on a smaller, specific dataset for a specialized task like sentiment analysis.

## Key Concepts Explored

*   **Pre-training:** Training a model on a large dataset to learn general features.
*   **Fine-tuning:** Adapting a pre-trained model to a specific task with a smaller dataset.
*   **Positional Encodings:** Essential for transformers to understand the order of words in a sequence.
*   **TransformerEncoder:** A key component of transformer models for processing sequential data.
*   **Sentiment Analysis:** Classifying text into positive or negative sentiment.

## Workflow

The project workflow can be broken down into the following key steps:

1.  **Setup and Library Installation:** Install necessary PyTorch-related libraries.
2.  **Helper Functions:** Define utility functions for saving/loading data and evaluating the model.
3.  **Positional Encodings:** Implement a `PositionalEncoding` class for transformer models.
4.  **IMDB Dataset Import and Preprocessing:**
    *   Download and extract the IMDB dataset.
    *   Create a custom `IMDBDataset` class to handle the dataset structure.
    *   Build a vocabulary and text processing pipeline using `torchtext`.
    *   Create data loaders for training, validation, and testing.
5.  **Neural Network Definition:** Define a `Net` class based on `TransformerEncoder` for text classification.
6.  **Model Training:**
    *   Implement a `train_model` function.
    *   Train the model from scratch on the IMDB dataset (demonstration with 2 epochs).
    *   Load a pre-trained model (trained on AG News dataset for 100 epochs) for fine-tuning.
7.  **Fine-tuning Strategies:**
    *   **Full Fine-tuning:** Fine-tune all parameters of the pre-trained model on the IMDB dataset.
    *   **Fine-tuning Final Layer Only:** Freeze all layers except the final classification layer and fine-tune only that layer.
    *   **Exercise: Unfreeze Specific Layers:** An exercise to unfreeze specific layers for fine-tuning.

## Results

### Initial Model Evaluation (Before Training)

Before any training, the model's accuracy on the IMDB test dataset was approximately **0.49888**, which is no better than random chance, as expected.

### Training on IMDB Dataset (2 Epochs)

Training the model from scratch on the IMDB dataset for 2 epochs showed the following:

*   **Epoch 1 Loss:** 30.939799189567566
*   **Epoch 1 Validation Accuracy:** 0.5008
*   **Epoch 2 Loss:** 30.0922347
*   **Epoch 2 Validation Accuracy:** 0.5176
*   **Training Time:** Approximately 106 seconds.

This demonstrates the training process, but the accuracy is still low due to limited epochs and dataset size.

### Pre-trained Model Performance (on AG News dataset)

The notebook states that a model pre-trained on the AG News dataset for 100 epochs achieved an accuracy of **over 85%** on the validation set. This highlights the benefit of pre-training on a larger dataset.

### Fine-tuning a Pre-trained Model (Full Fine-tuning)

Fine-tuning the pre-trained model (from AG News) on the IMDB dataset for 2 epochs:

*   **Epoch 1 Loss:** 2.1009
*   **Epoch 1 Validation Accuracy:** 0.8496
*   **Epoch 2 Loss:** 1.8687
*   **Epoch 2 Validation Accuracy:** 0.8524
*   **Training Time:** Approximately 106 seconds.

This shows a significant improvement in accuracy compared to training from scratch, demonstrating the effectiveness of fine-tuning.

### Fine-tuning the Final Layer Only

Fine-tuning only the final layer of the pre-trained model on the IMDB dataset for 2 epochs:

*   **Epoch 1 Loss:** 2.0795
*   **Epoch 1 Validation Accuracy:** 0.8488
*   **Epoch 2 Loss:** 1.8596
*   **Epoch 2 Validation Accuracy:** 0.8516
*   **Training Time:** Approximately 106 seconds.

This strategy also yields good results, very close to full fine-tuning, but with potentially less risk of overfitting and faster training for larger models.

## Code Structure Highlights

*   **`PositionalEncoding` class:** Implements positional encoding for transformer models.
*   **`IMDBDataset` class:** Custom PyTorch `Dataset` for loading IMDB movie reviews.
*   **`collate_batch` function:** Custom collate function for `DataLoader` to handle variable-length sequences.
*   **`Net` class:** Defines the transformer-based neural network architecture.
*   **`predict` function:** Utility to make predictions with the trained model.
*   **`evaluate` and `evaluate_no_tqdm` functions:** Functions to calculate model accuracy.
*   **`train_model` function:** Generic training loop for the model.

## Dependencies

The following Python libraries are required:

*   `portalocker`
*   `torchtext`
*   `torchdata`
*   `pandas`
*   `matplotlib`
*   `scikit-learn`
*   `torch`
*   `numpy`
*   `tqdm`
*   `urllib.request`
*   `tarfile`
*   `io`
*   `tempfile`
*   `os`
*   `math`
*   `time`
*   `pickle`
*   `collections`
*   `torch.nn`
*   `torch.optim`
*   `torch.utils.data`
*   `torch.nn.functional`
*   `torch.utils.data.dataset`
*   `torch.utils.data.dataloader`
*   `torchtext.vocab`
*   `torchtext.data.utils`
*   `torch.nn.utils.rnn`

## Usage

To run this notebook:

1.  Ensure you have a Python environment with the listed dependencies installed. You can install them using pip:
    ```bash
    pip install portalocker==2.8.2 torchtext==0.17.0 torchdata==0.7.1 pandas==2.2.2 matplotlib==3.9.0 scikit-learn==1.5.0 torch==2.2.0 numpy==1.23.2 tqdm
    ```
2.  Execute the cells sequentially. The notebook will download the necessary datasets and train/fine-tune the models.

## Conclusion

This project effectively demonstrates the power of pre-training and fine-tuning for natural language processing tasks, especially when dealing with limited domain-specific data. Both full fine-tuning and fine-tuning only the final layer show significant improvements over training from scratch, validating the transfer learning approach. The exercise on unfreezing specific layers further illustrates the flexibility of fine-tuning strategies.
