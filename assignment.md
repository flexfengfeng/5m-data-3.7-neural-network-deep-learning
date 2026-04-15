# Module 3.7: Neural Networks & Deep Learning — Assignment

## Your Role

You are a **machine learning engineer at a healthcare startup** building a symptom-based disease classification tool. Your product team is depending on you to:

1. Understand how neural networks learn (not just use a library)
2. Build a model that's accurate enough for production
3. Communicate your findings to non-technical stakeholders

This assignment has three exercises that build on each other. Complete all three to demonstrate mastery.

---

## Exercise 1: NumPy Perceptron — Learn the Math (40 points)

### Task

Implement a simple perceptron from scratch using NumPy. You'll implement forward propagation and weight updates manually. This forces you to understand the mechanics before relying on frameworks.

### What to Build

A binary classifier that learns to separate two classes of synthetic data.

**Model specification:**
- Input: 2 features
- Single layer: 1 neuron
- Activation: Sigmoid
- Learning rule: Perceptron learning rule (or gradient descent with small learning rate)

**Dataset:** Provided synthetic 2D dataset with two classes (100 samples, 50 per class)

### Your Code Should Include

```python
# 1. Forward pass function
def forward(X, weights, bias):
    """
    Compute predictions for inputs X
    Args:
        X: (n_samples, 2) array of inputs
        weights: (2,) array of weights
        bias: scalar bias
    Returns:
        predictions: (n_samples,) array of predictions (0 or 1)
    """
    # IMPLEMENT
    pass

# 2. Weight update function
def update_weights(X, y, predictions, weights, bias, learning_rate):
    """
    Update weights based on errors
    Args:
        X: (n_samples, 2) inputs
        y: (n_samples,) true labels
        predictions: (n_samples,) model predictions
        weights, bias: current parameters
        learning_rate: step size for updates
    Returns:
        new_weights, new_bias
    """
    # IMPLEMENT
    pass

# 3. Training loop
def train_perceptron(X, y, learning_rate=0.01, epochs=100):
    """
    Train the perceptron
    """
    # IMPLEMENT

# 4. Visualisation
# Plot the decision boundary on the 2D dataset
# Your plot should show:
#   - Training points (class 0 as circles, class 1 as X's)
#   - Decision boundary (line separating the classes)
```

### What to Explain (In Plain English)

In a markdown cell, explain:

1. **What the weights represent:** How do w1 and w2 control the position and slope of the decision boundary?
2. **The learning mechanism:** As the model trains, weights are updated to reduce errors. Show how the boundary moves after 10, 50, and 100 epochs.
3. **Why a single neuron works for this 2D problem:** What property of the data makes it separable with a straight line?

### Success Criteria

- Code is syntactically correct and runs without errors
- Forward pass correctly computes predictions
- Weight updates are implemented (using gradient descent or perceptron rule)
- Decision boundary is plotted and visually separates the classes
- Your explanations are in plain English (no heavy math, intuitive descriptions)
- Training loss (or classification error) decreases over epochs

### Rubric (40 points)

| Criterion | Points |
|-----------|--------|
| Forward pass implemented correctly | 10 |
| Weight update implemented correctly | 10 |
| Decision boundary visualised | 8 |
| Plain English explanations (weights, learning, separability) | 12 |

---

## Exercise 2: PyTorch MLP — Build for a Real Dataset (50 points)

### Task

Build a PyTorch neural network for a real medical classification task. Use a dataset of patients with diabetes indicators (glucose, BMI, age, etc.) and predict whether the patient has diabetes (yes/no).

### What to Build

**Model specification:**
- Input: 8 features (glucose, blood pressure, skin thickness, etc.)
- Hidden layer(s): Your choice (try 1-2 layers, 64-128 neurons each)
- Activation: ReLU in hidden layers, Sigmoid in output
- Output: 1 neuron (probability of diabetes)
- Loss: BCEWithLogitsLoss

**Dataset:** Pima Indians Diabetes Dataset (~768 samples)

### Your Code Should Include

```python
# 1. Model architecture
class DiabetesNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # IMPLEMENT
    
    def forward(self, x):
        # IMPLEMENT

# 2. Data preprocessing
# - Normalise features
# - Split into train/val/test (60/20/20)
# - Create DataLoaders

# 3. Training loop
# - Forward pass, loss, backward pass, weight update
# - Track training and validation loss each epoch

# 4. Evaluation on test set
# - Report accuracy, precision, recall, F1 score
# - Generate confusion matrix

# 5. Visualisation
# Plot training and validation loss over epochs
```

### What to Report

1. **Test accuracy and other metrics:** Accuracy, precision, recall, F1 score on test set
2. **Loss curve:** Plot showing training and validation loss over 50 epochs
3. **Overfitting analysis:** Is the validation loss increasing while training loss decreases? If so, the model is overfitting. Explain.
4. **Confusion matrix:** Which predictions are wrong? (true positives, false positives, false negatives, true negatives)

### What to Explain (In Plain English)

In a markdown cell, answer:

1. **Why you chose your architecture:** How many hidden layers and neurons? Why this size?
2. **Is the model overfitting?** How can you tell by looking at the loss curves?
3. **Real-world consequence:** In a medical setting, what's worse — a false positive (predicting diabetes when patient doesn't have it) or a false negative (missing a diabetic patient)? How should this influence your model choice?

### Success Criteria

- Model trains without errors
- Loss curves are smooth (decreasing, not chaotic)
- Test accuracy ≥ 75%
- Metrics and confusion matrix are computed and visualised
- Explanations address overfitting and real-world consequences

### Rubric (50 points)

| Criterion | Points |
|-----------|--------|
| Model architecture implemented and trains | 10 |
| Data preprocessing correct | 8 |
| Test metrics computed (accuracy, precision, recall, F1) | 10 |
| Loss curves visualised and interpreted | 8 |
| Overfitting analysis clear and accurate | 8 |
| Real-world consequences explained | 6 |

---

## Exercise 3: Architecture Comparison — Data-Driven Choice (60 points)

### Task

Compare three model architectures on the same dataset. Determine which generalises best and recommend one to your product team.

### What to Build

Train three versions of your model on a medical imaging classification dataset (e.g., chest X-ray: pneumonia or normal). Compare:

**Version A: Shallow network**
- 1 hidden layer with 128 neurons + ReLU
- No dropout
- Train for 30 epochs

**Version B: Deeper network**
- 2 hidden layers (256 → 128 neurons) + ReLU
- No dropout
- Train for 30 epochs

**Version C: Deep with regularisation**
- 3 hidden layers (256 → 128 → 64 neurons) + ReLU
- Dropout (p=0.3) after each hidden layer
- Train for 30 epochs

### Your Code Should Include

```python
# 1. Define three model architectures
class ShallowNet(nn.Module):
    # IMPLEMENT: 1 hidden layer

class DeepNet(nn.Module):
    # IMPLEMENT: 2 hidden layers

class DeepNetWithDropout(nn.Module):
    # IMPLEMENT: 3 hidden layers + dropout

# 2. Train all three models
# Loop over models, train each for 30 epochs, store histories

# 3. Visualise comparison
# Plot training and validation loss for all three models on the same graph
# Use different colours and a legend

# 4. Compare metrics
# Create a table: Model | Test Accuracy | Training Time | Overfitting Gap
# Overfitting gap = (max validation loss - min validation loss) / min validation loss

# 5. Report
# Write recommendation (3-4 sentences) to product team
```

### Visualisation Requirements

Your comparison plot should show:
- X-axis: epoch (0-30)
- Y-axis: loss
- Three lines, one per model
- Two subplots: (left) training loss, (right) validation loss
- Legend clearly identifying each model

### What to Report

1. **Comparison table:**

| Model | Test Accuracy | Training Time (seconds) | Overfitting Gap |
|-------|---------------|-------------------------|-----------------|
| A (Shallow) | XX% | XXX | X.X% |
| B (Deep) | XX% | XXX | X.X% |
| C (Deep + Dropout) | XX% | XXX | X.X% |

2. **Recommendation to product team (3-4 sentences):**
   - Which model would you deploy and why?
   - What's the trade-off? (accuracy vs training time, for example)
   - What would you measure in production to validate your choice?

### Plain English Explanation

Answer in a markdown cell:

1. **Why deep networks sometimes overfit more:** Deeper models have more parameters. More parameters = more capacity to memorise the training set instead of learning generalizable patterns.

2. **Why dropout helps:** Dropout disables neurons randomly during training, forcing the network to learn redundant representations. This reduces overfitting.

3. **Trade-offs:** Deeper networks can learn more complex patterns but risk overfitting. Dropout improves generalisation but can slow training. How do you balance these?

### Success Criteria

- All three models train without errors
- Comparison plot is clear and readable
- Metrics table is complete and accurate
- Recommendation is concrete and justified
- Explanations show understanding of overfitting and regularisation trade-offs

### Rubric (60 points)

| Criterion | Points |
|-----------|--------|
| Three models implemented correctly | 12 |
| All models train and metrics computed | 12 |
| Comparison visualisation (loss curves) | 10 |
| Comparison metrics table | 8 |
| Recommendation justified and practical | 10 |
| Explanations of overfitting/regularisation | 8 |

---

## Overall Submission Checklist

Before submitting, verify:

- [ ] Exercise 1: NumPy perceptron code runs, decision boundary plotted, explanations clear
- [ ] Exercise 2: PyTorch model trains, test metrics > 75%, loss curves visualised, overfitting addressed
- [ ] Exercise 3: Three models trained, comparison table and plot complete, recommendation written
- [ ] All code is readable with comments
- [ ] All plain English explanations avoid heavy math and use analogies where helpful
- [ ] All plots have labels (axes, title, legend)

---

## Grading Scale

| Score | Grade |
|-------|-------|
| 140-150 | A+ |
| 130-139 | A |
| 120-129 | B+ |
| 110-119 | B |
| 100-109 | C+ |
| 90-99 | C |
| < 90 | Needs revision |

---

## Tips for Success

1. **Start early:** Neural network training takes time. Don't wait until the last day.
2. **Save often:** Colab sessions time out. Save your notebook to Drive every 15 minutes.
3. **Read error messages:** If your code fails, the error message usually tells you exactly what's wrong.
4. **Plot your results:** Visualisations (loss curves, confusion matrices) make problems obvious.
5. **Explain your reasoning:** The "plain English" sections are where you demonstrate understanding. Be specific and use examples.
6. **Test on small data first:** Before training on 10k samples, test your code on 100 samples to catch bugs early.

---

## Questions?

If you're stuck:
1. Check the Colab notebooks — they contain working examples of similar tasks
2. Review the lesson.md for concepts you're unsure about
3. Ask in the course forum or office hours
4. Start with the simplest version and add complexity incrementally

Good luck! This assignment will give you real, practical experience with neural networks.
