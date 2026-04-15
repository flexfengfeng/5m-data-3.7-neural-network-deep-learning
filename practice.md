# Module 3.7: Neural Networks & Deep Learning — Practice

**Important:** This practice uses Google Colab. Do NOT attempt to run these on your local machine.

Open the practice Colab notebook from the course repository. The notebook contains all code scaffolding, datasets, and cells for each tier below. Follow the progression from Tier 1 → Tier 2 → Tier 3.

---

## Overview

You'll build neural networks of increasing complexity, progressing from a fully guided example to open-ended challenge. Each tier is a separate section in the Colab notebook.

**Time allocation:**
- Tier 1: 30 minutes (read carefully, understand every line)
- Tier 2: 20 minutes (fill in the blanks, think about why)
- Tier 3: 40 minutes (build from scratch, experiment, iterate)

---

## Tier 1: Guided — Binary Classification with MLP (30 minutes)

### Task: Predict Heart Disease

You're given a dataset of patient records (age, cholesterol, blood pressure, etc.) and binary labels (has heart disease: yes/no). Build an MLP to predict disease risk.

### What You'll Do

1. **Load and explore:** Load the heart disease dataset, inspect its shape, check for missing values
2. **Preprocess:** Normalise features to 0-1 range
3. **Split:** Train/validation/test split (60/20/20)
4. **Build model:** Create a simple MLP with:
   - Input layer: 13 features
   - Hidden layer 1: 64 neurons + ReLU
   - Hidden layer 2: 32 neurons + ReLU
   - Output layer: 1 neuron + Sigmoid (probability)
5. **Train:** 50 epochs with batch size 32, Adam optimizer, BCEWithLogitsLoss
6. **Evaluate:** Report accuracy, precision, recall on test set
7. **Visualise:** Plot training and validation loss over epochs

### Code Structure in Notebook

The notebook provides:
- Complete data loading code
- Preprocess function (apply it to your data)
- Model architecture definition (don't modify)
- Training loop (fully written, just run it)
- Evaluation code (run and read the metrics)

### What to Learn

- How to prepare real data for a neural network
- How the training loop runs in PyTorch
- How to read loss curves (is training healthy?)
- How to interpret metrics (accuracy, precision, recall — why does precision matter for disease prediction?)

### Success Criteria

- Model trains without errors
- Loss decreases (smoothly, not chaotically)
- Test accuracy ≥ 75%
- You can explain in plain English why this model architecture was chosen

---

## Tier 2: Partial — Add Regularisation (20 minutes)

### Task: Improve the Model with Dropout

The heart disease model from Tier 1 might be overfitting (high training accuracy, lower validation accuracy). Add **dropout** to regularise it.

Dropout randomly disables neurons during training. It forces the network to learn redundant representations (like training an ensemble of slightly different networks).

### What You'll Do

1. **Modify the model:** Add `nn.Dropout(p=0.3)` after each hidden layer
2. **Retrain:** Run the training loop for 50 epochs
3. **Compare:** Plot training and validation loss for both models (with and without dropout)
4. **Analyse:** Does validation loss improve? Does the overfitting gap shrink?
5. **Report:** Test accuracy on both models

### Code Structure in Notebook

The notebook provides:
- Template for the new model architecture with blanks for where to insert dropout
- Comparison plotting code (plot both models' histories)
- Metrics table (side-by-side comparison)

Key lines to fill in:
```python
class ImprovedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(13, 64)
        self.dropout1 = ______  # FILL IN: nn.Dropout(0.3)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.dropout2 = ______  # FILL IN: nn.Dropout(0.3)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.dropout1(x)  # FILL IN
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.dropout2(x)  # FILL IN
        x = self.relu2(x)
        x = self.fc3(x)
        return x
```

### What to Learn

- How to add regularisation to combat overfitting
- How to compare two models systematically
- How to read validation loss curves to diagnose overfitting

### Success Criteria

- Model with dropout trains without errors
- Validation loss curve improves (or overfitting gap shrinks)
- You can explain in plain English why dropout helps
- Test accuracy is competitive with or better than Tier 1

---

## Tier 3: Open — MNIST Digit Classification from Scratch (40 minutes)

### Task: Build Your Own MLP for MNIST

You get the dataset (70,000 28×28 pixel images, digits 0-9) and basic scaffolding (data loading, train/test split). Everything else is up to you.

**Goal:** Achieve test accuracy > 95% and submit a well-documented solution.

### What You'll Do

1. **Architecture:** Design your own MLP
   - Input: 784 (28×28 flattened)
   - Hidden layers: ??? (your choice — try 1, 2, or 3 layers)
   - Hidden sizes: ??? (try 128, 256, 512)
   - Activation: ReLU
   - Output: 10 neurons + softmax
   - Optional: add dropout if you think it helps

2. **Preprocessing:** Normalise images to 0-1, split into train/val/test

3. **Training:** Choose hyperparameters:
   - Learning rate: ??? (start with 0.001)
   - Batch size: ??? (32-128)
   - Number of epochs: ??? (10-50)
   - Loss function: CrossEntropyLoss (multi-class classification)

4. **Evaluation:** Report:
   - Test accuracy (must be > 95%)
   - Training loss curve
   - Validation accuracy curve
   - Confusion matrix (which digits are confused with each other?)

5. **Analysis:** Write 3-4 sentences explaining:
   - Why you chose this architecture
   - What you observe in the training curves
   - One thing you'd try next to improve accuracy further

### Code Structure in Notebook

The notebook provides:
- Data loading code for MNIST
- Train/val/test split
- Basic training and evaluation loops (semi-complete)
- Plotting functions

You need to fill in:
- Model class (architecture definition)
- Hyperparameter choices (in comments above the training loop)
- Analysis text (in a markdown cell)

### What to Learn

- How to design a model from scratch (no scaffolding)
- How to tune hyperparameters experimentally
- How to diagnose overfitting or underfitting
- How to interpret confusion matrices
- How to communicate your choices to non-technical people

### Success Criteria

- Test accuracy > 95%
- Training and validation curves both plotted and smooth (no wild oscillation)
- Written explanation (3-4 sentences) of your choices
- Code is readable with comments explaining key steps
- You tried at least 2 different architectures and compared them

### Stretch Goals (if you finish early)

- Achieve > 97% accuracy
- Experiment with different optimizers (SGD, Adam, RMSprop — try at least 2)
- Add batch normalisation layers and compare training speed
- Visualise learned weights in the first layer (do they look like digit features?)

---

## How to Use the Notebook

1. **Open the Colab notebook** from the course repository
2. **Run all setup cells** (imports, GPU check)
3. **Start with Tier 1:** Read every line of provided code, run cells in order
4. **Take notes:** Write down what you observe (loss decreasing, metrics improving)
5. **Move to Tier 2:** Fill in the blanks, rerun training
6. **Move to Tier 3:** Design and build your model
7. **Document:** Add comments to your code explaining what each section does

---

## Common Issues and Solutions

**Issue: CUDA out of memory**
- Solution: Reduce batch size (32 → 16 or smaller)
- Or: Reduce model size (128 neurons → 64)

**Issue: Training loss not decreasing**
- Solution 1: Check learning rate (try 0.001 or 0.0001)
- Solution 2: Verify data is normalised (pixel values should be 0-1, not 0-255)
- Solution 3: Check model architecture (is it too small for the task?)

**Issue: Model achieves 100% training accuracy but poor validation accuracy (overfitting)**
- Solution 1: Add dropout
- Solution 2: Use L2 regularisation (weight decay)
- Solution 3: Reduce model size
- Solution 4: Get more training data (if possible)

**Issue: Colab session times out**
- Solution: Save your progress to Drive frequently (File → Save a copy in Drive)
- Or: Download the notebook before timeout (File → Download)

---

## Next Steps

After completing all three tiers:
1. Review your code — is it clean and well-commented?
2. Take a screenshot of your best results (loss curves, accuracy)
3. Save your notebook to Drive
4. Bring one observation or question to the next session (e.g., "I notice my model accuracy plateaus after 20 epochs — why?")

Good luck!
