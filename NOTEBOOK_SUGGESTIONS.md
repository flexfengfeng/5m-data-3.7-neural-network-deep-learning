# Module 3.7: Neural Networks & Deep Learning — Notebook Suggestions

This document provides suggestions for structuring and enhancing the Colab notebooks for this module. Each section covers one notebook (or related set of notebooks) with recommendations for scenario context, pause-and-think moments, improved comments, and interactive exercises.

---

## Notebook 1: Perceptron & Introduction

### Scenario Context Cell (at the top)

Add a narrative scenario cell (markdown) before any code:

```markdown
## Real-World Context: Fraud Detection

Your fintech company processes 1 million transactions per day. The fraud team manually 
reviews suspicious transactions, but they can't keep up — most fraud goes undetected.

Your task: Build a fraud detection model using a perceptron, the simplest neural network. 
While a real system would use deeper networks, understanding the perceptron teaches you 
the fundamentals: how inputs become predictions, and how the model learns from mistakes.

By the end of this notebook, you'll train a perceptron that predicts fraud with 78% 
accuracy on historical data. Not perfect, but far better than random guessing.
```

### Pause and Think: Before Activation Function Section

Before introducing activation functions, add a Pause and Think cell:

```markdown
## Pause and Think: What Happens Without an Activation Function?

Imagine a network with two layers, no activation functions:
- Layer 1: output = weights1 @ input + bias1
- Layer 2: output = weights2 @ output + bias2

Substitute the first equation into the second:
```
output = weights2 @ (weights1 @ input + bias1) + bias2
       = (weights2 @ weights1) @ input + (weights2 @ bias1 + bias2)
       = combined_weights @ input + combined_bias
```

**Observation:** Two layers collapsed into one. Adding more layers changes nothing mathematically.

**Your Turn:** If activation functions are the solution, what property do they add?

*Hint: Think about the kinds of patterns a straight line can separate vs. curved boundaries.*

**Answer:** Activation functions introduce non-linearity (curvedness). They allow each layer 
to transform the data in ways a single linear layer cannot. With non-linearity, stacking layers 
builds more and more complex representations.
```

### Improved Comments on Weight Update Step

In the forward/backward pass code, replace generic comments with narratives:

```python
# POOR COMMENT:
# predictions = forward_pass(weights)

# BETTER COMMENT:
# Forward pass: send each transaction through the network
# Each neuron asks: "How much does this look like fraud?"
# Weights control what "looks like fraud" means
predictions = forward_pass(weights, batch_inputs)
```

```python
# POOR COMMENT:
# error = loss(predictions, labels)

# BETTER COMMENT:
# Compute loss: how wrong are we on this batch?
# For each transaction, measure |predicted_risk - actual_fraud|
# Sum across the batch to get total loss
error = loss(predictions, batch_labels)
```

```python
# POOR COMMENT:
# weights -= learning_rate * gradients

# BETTER COMMENT:
# Update weights: each weight is adjusted based on how much it contributed to the error
# The gradient tells us: "this weight made errors worse, so decrease it"
# We take a small step (learning_rate) to avoid overshooting
weights -= learning_rate * gradients
```

### Try It Yourself: Change Activation Function

Add an interactive exploration cell:

```markdown
## Try It Yourself: Compare Activation Functions

The code below trains a perceptron with sigmoid activation. 
Modify it to use ReLU instead and compare the final accuracy.

Your task:
1. Change `activation='sigmoid'` to `activation='relu'`
2. Train the model (cell below)
3. Observe the training loss curve
4. **Question:** Which activation converges faster? Which reaches lower loss?

Hint: ReLU's derivative doesn't vanish like Sigmoid's, so gradients don't shrink 
in deeper networks. But this is a 1-layer network, so the difference might be small.
```

---

## Notebook 2: MLP & Backpropagation

### Scenario Context Cell

```markdown
## Real-World Context: Image Classification

You work at a medical imaging startup. Radiologists spend 20 minutes per X-ray image, 
diagnosing conditions like pneumonia. Your goal: use a multi-layer neural network to 
speed up screening. A model that's 90% accurate could flag suspicious images for human review.

In this notebook, you'll build an MLP (multi-layer perceptron) to classify chest X-rays 
as normal or showing pneumonia. Unlike the simple perceptron, MLPs have hidden layers 
that learn complex patterns in pixel data.

Key insight: Each hidden layer learns progressively more abstract features.
- Layer 1: learns edges and textures
- Layer 2: learns shapes and structures
- Output layer: makes the final disease decision based on layer 2's features
```

### Pause and Think: Before Loss Curve Inspection

Before plotting training curves, add:

```markdown
## Pause and Think: Reading Loss Curves

You're about to see a plot of loss vs. epoch. Before we plot, predict what healthy 
training should look like.

**Your Turn:** Sketch (on paper or in your head) what the loss curve should look like 
if training is working well.

**Clues to think about:**
- What happens if the learning rate is too high? (loss oscillates, maybe increases)
- What happens if the learning rate is too low? (loss decreases very slowly)
- What happens if the model is learning well? (loss decreases smoothly)
- What happens if the training data is too noisy? (loss bounces around)

Once you've sketched, run the cell below and see if your prediction matches reality.
```

### Comments on Backpropagation (Plain English)

Replace technical comments with narrative:

```python
# BEFORE:
# loss.backward()

# AFTER:
# Backpropagation: compute gradients
# The error flows backward through the network:
# - Output layer: "I predicted pneumonia with 20% confidence, but it's definitely pneumonia. I was very wrong."
# - Hidden layer 2: "I fed the output layer bad features. I should have highlighted different parts of the image."
# - Hidden layer 1: "I extracted the wrong edges. Next time, emphasise these other patterns."
# Each layer computes: "How much did my weights contribute to this error?"
loss.backward()
```

```python
# BEFORE:
# optimizer.step()

# AFTER:
# Update weights: nudge each weight in the direction that reduces error
# Large gradients = this weight strongly caused the error, so change it more
# Small gradients = this weight barely affected the error, so change it less
# The learning rate controls step size (how much to change each weight)
optimizer.step()
```

### Try It Yourself: Add a Hidden Layer

Add an exercise:

```markdown
## Try It Yourself: Deeper Network

The current model has 1 hidden layer (64 neurons). 
Build a version with 2 hidden layers (64 → 32 neurons) and compare.

Steps:
1. Create a new model class `DeepNet` with two hidden layers
2. Train it on the same dataset for 50 epochs
3. Plot both training curves together (original vs. deeper)

Questions to answer:
- Did the deeper model reach lower final loss?
- Did it train faster or slower?
- Any signs of overfitting (validation loss increases while training loss decreases)?

Hint: The deeper model might not be better on this dataset — depth helps when 
patterns are very complex. X-rays might not need 2 hidden layers.
```

---

## Notebook 3: NumPy from Scratch

### Scenario Context Cell

```markdown
## Real-World Context: Financial Forecasting

You're a quant at a hedge fund. You've noticed that your ML engineers use PyTorch like 
a black box — they don't understand what happens inside the gradients. When models fail 
(and they do), they can't debug effectively.

Your team decides everyone should implement a neural network in NumPy once, from scratch. 
Why? Because NumPy operations map directly to math. You'll see every addition, multiplication, 
and activation function. No magic.

In this notebook, you'll implement an MLP in NumPy to predict stock price direction 
(up or down) based on historical features. The code is long and detailed, but every 
line teaches you something about neural networks.
```

### Pause and Think: Map NumPy to Math

Before the implementation, add:

```markdown
## Pause and Think: NumPy is Math

Before we code, let's map NumPy operations to mathematical concepts.

**Forward pass math:**
```
z1 = W1 @ x + b1    (weighted sum, layer 1)
a1 = ReLU(z1)       (activation, layer 1)
z2 = W2 @ a1 + b2   (weighted sum, layer 2)
output = sigmoid(z2) (activation, output)
```

**NumPy equivalent:**
```python
z1 = np.dot(W1, x) + b1
a1 = np.maximum(0, z1)  # ReLU
z2 = np.dot(W2, a1) + b2
output = 1 / (1 + np.exp(-z2))  # sigmoid
```

**Your task:** For each NumPy function below, write the math it represents:
- `np.dot(A, B)` = ?
- `np.maximum(0, x)` = ?
- `np.multiply(a, b)` = ?
- `np.sum(array)` = ?

Once you finish, the code will feel less mysterious — it's just math translated to Python.
```

### Comments Connecting NumPy to ML Concepts

```python
# BEFORE:
# dW = np.dot(dL_dz, X.T) / m

# AFTER:
# Gradient for weights: how much does each weight affect the loss?
# dL_dz: gradient of loss w.r.t. pre-activation (how wrong was this neuron?)
# X.T: transpose of inputs (shape: (input_size, batch_size))
# When we multiply these matrices, we're asking: 
#   "For each weight, sum up its contribution to errors across all samples in the batch"
# Divide by m (batch size) to average the gradient
dW = np.dot(dL_dz, X.T) / m
```

```python
# BEFORE:
# W = W - lr * dW

# AFTER:
# Weight update: move each weight slightly in the direction that reduces loss
# dW points in the direction of steepest increase of loss
# We move opposite to dW (minus sign) to decrease loss
# lr (learning rate) controls step size
# Too large: weights jump around, never settle
# Too small: training is very slow
W = W - lr * dW
```

### Try It Yourself: Add a Second Hidden Layer

Add:

```markdown
## Try It Yourself: Extend to 2 Hidden Layers

The current model has 1 hidden layer (32 neurons). 
Add a second hidden layer (16 neurons) and reimplement forward/backward pass.

This is harder because:
1. Three weight matrices (W1, W2, W3) instead of two
2. More gradients to compute in backward pass
3. More places for bugs to hide

Skeleton provided:
- New forward pass: x → hidden1 → hidden2 → output
- New backward pass: gradient flows through 3 layers

Your task:
1. Implement forward pass for two hidden layers
2. Implement backward pass (harder!)
3. Compare accuracy to the 1-hidden-layer version
4. Did adding depth help? Why or why not?

Hint: Start by drawing the computation graph on paper. 
Trace gradients backward, one layer at a time.
```

---

## Notebook 4: PyTorch in Practice

### Scenario Context Cell

```markdown
## Real-World Context: Medical Diagnosis

You're a data scientist at a hospital network. Doctors see hundreds of patients per day. 
Some have rare diseases that only a few doctors recognise. You're building a PyTorch model 
to classify patients based on symptoms and lab results, helping identify patients at risk.

The model isn't perfect — no medical AI is. But even 85% accuracy is valuable if it 
catches 8 out of 10 patients who might otherwise be missed due to time pressure.

This notebook teaches you the full PyTorch workflow:
1. Load patient records
2. Build a model
3. Train it on historical data
4. Evaluate on unseen patients
5. Interpret results and limitations
```

### Pause and Think: Before Training Loop

Add before the training code:

```markdown
## Pause and Think: What Happens in One Epoch?

An epoch = one pass through all training data.

**Walk through one epoch:**

For each batch of 32 patients:
1. **Forward pass:** Network makes predictions (e.g., "this patient has 72% risk of condition X")
2. **Loss:** Compare predictions to truth (e.g., "patient actually had the condition, so prediction was close to correct")
3. **Backward pass:** Error signal flows backward — each weight is blamed for its role in the error
4. **Weight update:** Each weight shifts slightly, guided by its gradient
5. **Repeat** for next batch of 32 patients

After processing all batches, weights have been updated 1000+ times (if you have 32k training samples).

**Your task:** As you run the training loop below, observe the loss value after each epoch. 
Does it decrease smoothly? If not, something might be wrong (learning rate too high, data not normalised, etc.).
```

### Comments on Each Training Loop Step (Plain English)

```python
# BEFORE:
for epoch in range(num_epochs):
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

# AFTER:
for epoch in range(num_epochs):
    # Process training data in batches
    for batch_X, batch_y in train_loader:
        # Step 1: Clear old gradients
        # PyTorch accumulates gradients, so we must clear them before computing new ones
        optimizer.zero_grad()
        
        # Step 2: Forward pass — feed patient records through the network
        # Outputs are predictions: probability of each diagnosis for each patient in the batch
        outputs = model(batch_X)
        
        # Step 3: Compute loss — measure how wrong the predictions are
        # If we predicted "80% risk" and the patient actually had the condition, loss is small
        # If we predicted "20% risk" and the patient had it, loss is large
        loss = criterion(outputs, batch_y)
        
        # Step 4: Backward pass — backpropagation computes gradients
        # The error signal flows backward through layers
        # Each weight learns how much it contributed to the error
        loss.backward()
        
        # Step 5: Update weights — move each weight in the direction that reduces loss
        # The optimizer (Adam, SGD, etc.) uses gradients to decide how much to change each weight
        optimizer.step()
```

### Try It Yourself: Add Dropout

Add an exercise:

```markdown
## Try It Yourself: Reduce Overfitting with Dropout

You notice the training loss is much lower than validation loss after epoch 10. 
This suggests overfitting — the model is memorising training data instead of learning patterns.

Add dropout to regularise the model:

```python
class ImprovedNet(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.dropout1 = nn.Dropout(p=0.3)  # Randomly disable 30% of neurons during training
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout2 = nn.Dropout(p=0.3)
        self.fc3 = nn.Linear(hidden_size // 2, 1)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.dropout1(x)  # Dropout after first hidden layer
        x = self.relu(x)
        x = self.fc2(x)
        x = self.dropout2(x)  # Dropout after second hidden layer
        x = self.relu(x)
        x = self.fc3(x)
        return x
```

**Your task:**
1. Retrain the model with dropout
2. Plot training and validation loss together (compare to the original model)
3. **Question:** Did dropout reduce overfitting? (Validation loss should improve or stop diverging from training loss)

**Insight:** Dropout forces the network to learn redundant features. With some neurons disabled, 
remaining neurons must compensate, learning more robust patterns that generalise better.
```

---

## General Suggestions Across All Notebooks

### 1. Consistent Narrative Structure

Each notebook should follow this structure:
- **Context:** Real-world scenario (fraud, medical imaging, etc.)
- **Concepts:** Introduce theoretical ideas with analogies
- **Implementation:** Code with detailed comments
- **Pause and Think:** Interactive reflection before running code
- **Experimentation:** "Try It Yourself" exercises
- **Results:** Visualisation and interpretation

### 2. Visualisation Standards

Every training notebook should include:
- **Loss curve:** Training and validation loss vs. epoch
- **Metrics table:** Final accuracy, precision, recall
- **Confusion matrix:** What predictions are wrong and why

Example:

```python
# STANDARD PLOTTING TEMPLATE
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Left: Loss curves
axes[0].plot(train_losses, label='Training Loss', linewidth=2)
axes[0].plot(val_losses, label='Validation Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Right: Accuracy curves
axes[1].plot(train_accs, label='Training Accuracy')
axes[1].plot(val_accs, label='Validation Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Training and Validation Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### 3. Plain English Interpretation Cells

After every major result, add a markdown cell asking:

"What does this result mean in plain English?" Example:

```markdown
## Interpretation

Our model achieved 89% training accuracy but only 76% validation accuracy. 
What does this tell us?

**Answer:** The gap (89% - 76% = 13%) suggests overfitting. The model learned 
the training set very well but doesn't generalise to new, unseen patients. 
Next steps: add dropout, use L2 regularisation, or get more training data.
```

### 4. Checklist at End of Each Notebook

End with:

```markdown
## Checklist: Before Moving to Next Notebook

- [ ] All code cells ran without errors
- [ ] Loss curves are smooth (not chaotic)
- [ ] You can explain the final loss value in plain English
- [ ] You tried at least one "Try It Yourself" exercise
- [ ] You have one question to ask at the next session
```

---

## Summary

These suggestions aim to make the notebooks:
1. **Contextual:** Every code snippet is grounded in a real problem
2. **Reflective:** "Pause and Think" moments prevent mindless execution
3. **Clear:** Comments explain the "why" not just the "what"
4. **Interactive:** "Try It Yourself" sections encourage experimentation
5. **Interpretable:** Results are visualised and explained in plain language

Implement these suggestions, and learners will understand not just how to build neural networks, but why they work.
