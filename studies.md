# Module 3.7: Neural Networks & Deep Learning — Studies (45-60 minutes)

Complete these three tasks before the next session. Each task takes about 20 minutes. Work through them in order.

---

## Task 1: Neural Network Foundations (20 minutes)

### Scenario

You're a product analyst at a fintech company. Your engineering team is using a neural network to detect fraudulent transactions, and your manager asked you to explain at a high level how it works at the next board meeting (to a non-technical audience). You need to understand the basics so you don't embarrass yourself.

### Mini-Exercise 1A: Label and Describe a Neuron

Before you read the answer, draw a neuron on paper and label these parts:
- Inputs (the features feeding in)
- Weights (connecting inputs to the neuron)
- Bias
- Activation function
- Output

Then write one sentence in plain English explaining what each part does in the context of fraud detection.

**Sample Answer:**

A neuron for fraud detection might have these inputs:
- `transaction_amount`: How much money was moved
- `velocity`: How many transactions in the last hour
- `location_change`: Did the location change in the last transaction
- `merchant_category`: What type of merchant (grocery store vs casino)

Each input has a weight:
- If `velocity` has a weight of 0.9, it strongly influences fraud probability
- If `merchant_category` has a weight of 0.2, it's a weaker signal

The bias is a constant added before the activation function — it's the neuron's default assumption ("lean toward fraud" or "lean toward legitimate").

The activation function (say ReLU) decides: if the weighted sum is very negative, output 0 (not fraud); if positive, output the value (could be fraud).

Plain English for your board meeting: "Each neuron is like a fraud detective. It gathers clues (inputs), weighs how important each clue is (weights), and makes a decision (output). We have many detectives (neurons), and they collaborate to catch fraud."

### Mini-Exercise 1B: Why Perceptrons Can't Solve XOR

A perceptron uses a step activation function: output is 0 if weighted_sum < 0, else 1.

XOR is a problem where you need to classify these inputs:
- (0, 0) → 0
- (0, 1) → 1
- (1, 0) → 1
- (1, 1) → 0

Try to draw a straight line separating the 1s from the 0s on a 2D plot. You can't! A straight line is a perceptron's limit.

**Question:** Why does this make a perceptron unable to learn XOR? And why does adding a hidden layer with ReLU fix this?

**Sample Answer:**

A perceptron is a linear classifier — it can only draw straight-line boundaries. XOR is not linearly separable; you need curved or two-part boundaries:
- A horizontal line separating (0,0) and (1,1) from the others
- Plus a vertical line

A single perceptron can't do both simultaneously.

With a hidden layer using ReLU:
- The hidden layer learns two detectors: "detect row 0" and "detect row 1"
- The output layer combines these detectors: "fire if (row 0 AND col 1) OR (row 1 AND col 0)"

This is possible because ReLU introduces non-linearity. The hidden layer can learn non-linear transformations that allow the output layer to find a linear boundary in the transformed space.

Plain English: ReLU bends the data space, allowing the network to draw curved boundaries that linear models can't.

### Reflection: Shallow vs Deep Networks

**Question:** In plain English, what is the difference between a shallow neural network (1 hidden layer) and a deep neural network (many hidden layers)? When would you need depth?

**Sample Answer:**

**Shallow (1 hidden layer):** The hidden layer learns simple feature combinations. Good for moderately complex problems (e.g., fraud detection with ~20 input features).

**Deep (many hidden layers):** Each layer builds on the previous layer's abstractions. Early layers learn primitive features (edges in images), middle layers combine them (shapes), late layers combine those (objects). Good for highly complex problems (image recognition, natural language processing).

When to use deep: When the problem requires hierarchical pattern recognition. Images need depth (edges → shapes → objects → "is this a cat?"). Simple tabular data (like the Titanic dataset) rarely needs more than 2-3 hidden layers.

Real example: A deep network for image classification might have 50+ layers, where layer 1 learns edges, layers 5-10 learn textures, layers 20-30 learn object parts, and layers 40-50 make the final class decision. A shallow network can't separate all these abstraction levels.

---

## Task 2: Learning Mechanisms (20 minutes)

### Scenario

You're training a neural network to classify medical images (chest X-rays as normal or showing pneumonia). After 5 epochs of training, the loss is still very high (around 2.3 on a scale where 0 is perfect). You need to figure out what's wrong before spending another hour of GPU time.

### Mini-Exercise 2A: Three Reasons Loss Might Be High

**Question:** List three possible reasons the loss isn't decreasing, and one fix for each.

**Sample Answer:**

**Reason 1: Learning rate is too high**
- **Sign:** Loss bounces around or increases despite training
- **Fix:** Reduce learning rate (e.g., from 0.01 to 0.001)
- **Analogy:** You're sliding down a mountain but taking huge steps, overshooting the valley each time

**Reason 2: Data is not normalised**
- **Sign:** Loss is high across all epochs, weights don't update meaningfully
- **Fix:** Normalise inputs to 0-1 or standardise to mean=0, std=1
- **Analogy:** You're giving the network signals in wildly different scales (transaction amounts in millions vs a binary flag). The network can't process them coherently

**Reason 3: Loss function is wrong for the task**
- **Sign:** Loss curve is flat or weird-shaped
- **Fix:** Use cross-entropy for classification (not MSE), MSE for regression
- **Analogy:** Asking the model to minimise the wrong metric is like a student studying the wrong material

### Mini-Exercise 2B: Gradient Descent as a Hiking Analogy

**Question:** Explain gradient descent using the analogy of hiking down a foggy mountain. What does the learning rate represent? What happens if it's too large or too small?

**Sample Answer:**

**The Analogy:**
You're on a mountain and want to reach the lowest valley, but fog blocks your view. You can't see far ahead, only the slope beneath your feet. Your strategy:

1. Feel the ground — which direction slopes down? (compute gradient)
2. Take a step that way (update weights)
3. Repeat until the ground is flat (gradient = 0, minimum reached)

**The Learning Rate:**
The learning rate is your step size.

- **Too large (e.g., 0.1):** You take huge steps. You might jump over the valley and land on the other side of a mountain. You oscillate wildly, never settling at the bottom.

- **Too small (e.g., 0.00001):** You take tiny steps. You'll eventually reach the valley, but it takes forever. And if a storm hits (training ends), you might not be at the valley yet.

- **Just right (e.g., 0.001):** You steadily descend, finally reaching the valley.

**Real-world hint:** Start with a moderate learning rate and adjust based on loss curves. If loss bounces around, reduce it. If loss barely changes after many epochs, increase it.

### Reflection: Vanishing Gradients

**Question:** What is the vanishing gradient problem, and why does ReLU help reduce it compared to Sigmoid? Explain in plain English (no equations required).

**Sample Answer:**

**Vanishing Gradients:**
During backpropagation, gradients (error signals) flow backward through layers. But certain activation functions (like Sigmoid) squash their output to a tiny range (0 to 1). When you multiply many small numbers together (gradient through multiple layers), the product becomes tiny — essentially 0.

**What happens:** Layers far from the output receive almost no gradient signal. They don't know how much to adjust their weights. Deep networks train very slowly or not at all.

**Why Sigmoid causes this:**
- Sigmoid's derivative peaks at 0.25 (max)
- In a deep network: gradient in layer N = (0.25 × 0.25 × 0.25 × ... repeated 50 times) = nearly 0
- Weights in early layers barely update

**Why ReLU helps:**
- ReLU's derivative is either 0 or 1
- If a neuron is "active", its gradient is 1 (no squashing)
- Gradients propagate backward without shrinking
- Even deep networks can train

**Practical consequence:** This is why almost all modern networks use ReLU instead of Sigmoid in hidden layers. Sigmoid is still used in the output layer for binary classification (to produce a probability between 0 and 1).

---

## Task 3: PyTorch Implementation (20 minutes)

### Scenario

You're reading someone else's PyTorch code for digit classification. They've provided a model class and a training loop. Before running it, you want to understand exactly what each line does.

### Mini-Exercise 3A: Count the Parameters

Here's a small model architecture:

```
Input: 784 features (28×28 pixel images flattened)
Hidden layer 1: 128 neurons
Hidden layer 2: 64 neurons
Output layer: 10 neurons (digits 0-9)
```

**Question:** How many parameters (weights + biases) are in each layer?

**Sample Answer:**

**Layer 1: Input (784) → Hidden (128)**
- Weights: 784 × 128 = 100,352
- Biases: 128
- Total: 100,480

**Layer 2: Hidden (128) → Hidden (64)**
- Weights: 128 × 64 = 8,192
- Biases: 64
- Total: 8,256

**Layer 3: Hidden (64) → Output (10)**
- Weights: 64 × 10 = 640
- Biases: 10
- Total: 650

**Grand Total: 100,480 + 8,256 + 650 = 109,386 parameters**

**Intuition:** Each parameter is a knob the model can adjust during training. More parameters = more flexibility but also more risk of overfitting if you don't have enough data.

### Mini-Exercise 3B: The Training Loop Explained

Here's a simplified training loop:

```python
for epoch in range(num_epochs):
    for batch_inputs, batch_labels in dataloader:
        # Step 1
        optimizer.zero_grad()
        
        # Step 2
        predictions = model(batch_inputs)
        
        # Step 3
        loss = criterion(predictions, batch_labels)
        
        # Step 4
        loss.backward()
        
        # Step 5
        optimizer.step()
```

**Question:** In plain English, what does each step do and why is `zero_grad()` at the very beginning?

**Sample Answer:**

**Step 1: optimizer.zero_grad()**
- Clears the gradients from the previous iteration
- PyTorch accumulates gradients by default (adds new to old)
- Without clearing, weight updates would be wrong (you'd be using gradients from the last 5 iterations combined)
- Analogy: before computing the new grocery list (gradient), erase the old one

**Step 2: predictions = model(batch_inputs)**
- Forward pass: feed a batch of 32 (or however many) images through the network
- Each image gets transformed through the layers
- Output is a batch of 32 predictions (each a probability for digits 0-9)

**Step 3: loss = criterion(predictions, batch_labels)**
- Compute the loss (how wrong are we?)
- Criterion is usually CrossEntropyLoss for classification
- Loss is a single number: average error across the batch

**Step 4: loss.backward()**
- Backpropagation: compute gradients (how much each weight contributed to the error)
- Gradients are now stored in each weight's `.grad` attribute
- This is where the math happens; you don't need to implement it

**Step 5: optimizer.step()**
- Update weights based on the gradients
- Optimizer is usually SGD or Adam (gradient descent variant)
- Each weight is adjusted: `weight -= learning_rate * gradient`
- Weights move a small step in the direction that reduces loss

**Why zero_grad() is first:** Because PyTorch stores gradients, they persist between iterations. Without clearing, you'd apply gradients from multiple iterations at once, causing incorrect updates.

### Reflection: Batch Size

**Question:** What is a batch size and why do we process data in batches rather than one sample at a time or all at once?

**Sample Answer:**

**Batch size:** The number of samples processed together in one forward/backward pass (e.g., 32, 64, 128).

**Why not one sample at a time?**
- Very noisy gradients (a single mislabeled example could steer training wrong)
- Slow (no parallelism; can't use GPU efficiently)

**Why not all samples at once?**
- Requires all data in memory (infeasible with billion-sample datasets)
- Single gradient per epoch = slow convergence
- Can lead to overfitting (if the whole dataset fits in memory, you lose the regularisation benefit of sampling noise)

**Why batches?**
- Sweet spot: noisy enough to avoid overfitting, stable enough to learn well
- Allows parallelisation on GPU (process 128 images simultaneously)
- Practical memory usage

**Typical sizes:**
- Small datasets (< 50k samples): batch size 32-64
- Large datasets (millions of samples): batch size 128-512
- Very large (billions): batch size 1024+

**Rule of thumb:** Start with 32, adjust based on GPU memory. If you get "out of memory" errors, reduce batch size.

---

## Learning App Idea 🔨

**Bring to next session:** One learning app idea that helps people understand neural networks.

Think about what was most confusing to you in this lesson:
- How weights are adjusted? Build a **Weight Update Visualiser**
- How layers transform data? Build a **Feature Transformation Viewer**
- Why deep networks are needed? Build a **XOR Solver** showing shallow vs deep
- How loss decreases? Build a **Training Dashboard** animating loss curves

Sketch your idea on paper or describe it in 2-3 sentences. Here's a template:

**App Title:** [e.g., "Backprop Animator"]

**Problem:** [e.g., "Backprop is invisible; students don't see the error signal flowing backward"]

**Your solution:** [e.g., "Visualise a tiny 2-layer network. As loss decreases, highlight which weights changed and by how much. Let users pause and inspect."]

**Why it matters for beginners:** [e.g., "Seeing the connection between loss and weight updates makes the learning mechanism concrete instead of abstract."]

Bring this to the next session. We'll pitch ideas to classmates and you might find a team!

---

## Bring to Next Session

- Completed answers to all three mini-exercises and reflections
- One learning app idea (sketch or written description)
- Any questions about concepts that are still fuzzy (backprop, activation functions, batch size, etc.)
