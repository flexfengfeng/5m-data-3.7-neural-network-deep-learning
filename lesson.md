# Module 3.7: Neural Networks & Deep Learning — Lesson

## Why This Matters

Imagine learning to ride a bike. At first, you're consciously thinking about every movement: balance your weight here, pedal this hard, turn the handlebars this much. But after hundreds of attempts, these adjustments happen automatically — your brain has "learned" the skill through repeated trial and adjustment. 

**Neural networks learn the same way.** They start with random guesses about how to solve a problem (like predicting if an email is spam). Each time they make a wrong prediction, billions of tiny adjustments ripple through the network (a process called backpropagation), each neuron updating slightly. After seeing thousands of examples, these adjustments accumulate, and the network learns patterns humans never explicitly taught it.

This lesson covers how that learning actually works, from the simplest building blocks (individual neurons) to complete working models.

---

## Part 1: Introduction & The Perceptron (40 minutes)

### What is a Neural Network?

A neural network is a **stack of layers**, each containing connected units called neurons. Think of it like an assembly line in a factory:

- **Input**: Raw materials (your data features) enter the line
- **Layers**: At each station, workers (neurons) transform the material based on rules they've learned
- **Output**: After passing through all stations, out comes the final product (your prediction)

Each neuron applies two operations:
1. **Weighted sum**: multiply each input by a weight (how much that input matters) and add a bias (the neuron's default tendency)
2. **Activation function**: pass the result through a non-linear function that decides if this neuron "fires"

### The Simplest Neural Network: The Perceptron

A **perceptron** is a single layer of neurons with no hidden layers. It's the ancestor of all neural networks.

**The perceptron equation:**
```
output = activation_function(w1*x1 + w2*x2 + ... + wn*xn + bias)
```

Where:
- `x1, x2, ..., xn` are your input features
- `w1, w2, ..., wn` are weights (learned parameters)
- `bias` is another learned parameter
- `activation_function` is a non-linear transformation (more on this below)

**Plain English interpretation:**
The perceptron is asking: "Given all these input signals weighted by importance, should I predict class A or class B?" If the weighted sum is large, the neuron "fires" and predicts one class; if small, the other.

### Weights and Biases: The Learning Parameters

**Weights** control how much each input feature influences the decision. 
- A weight of 0 means that input is ignored
- A large weight means that input has a big say
- During training, weights are adjusted based on prediction errors

**Bias** is like a default assumption.
- A positive bias makes the neuron more likely to fire
- A negative bias makes it less likely
- Think of it as the perceptron's resting state before any inputs arrive

### Activation Functions: Why Non-Linearity Matters

Without an activation function, stacking multiple perceptrons achieves nothing new — you'd just get a more complex linear function, which is mathematically equivalent to a single linear function.

**Activation functions break this limitation** by introducing non-linearity. Common choices:

**Sigmoid (older, less used now):**
```
sigmoid(x) = 1 / (1 + e^(-x))
```
Squashes any input to a value between 0 and 1 (probability-like). Problem: during backpropagation, the gradient becomes very small for extreme values (vanishing gradient).

**ReLU (modern, very popular):**
```
ReLU(x) = max(0, x)
```
Simple: if input is negative, output 0; otherwise output the input itself. Advantage: no vanishing gradient, faster training.

**Tanh (middle ground):**
```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```
Squashes to a value between -1 and 1. Smoother than sigmoid but still prone to vanishing gradients.

**Why this matters:** Non-linearity allows neural networks to learn complex, curved decision boundaries instead of just straight lines. XOR (exclusive OR) is a classic example: a linear classifier can't separate XOR inputs, but adding a hidden layer with ReLU activation can.

### Quick Check: Part 1

**Q1: A perceptron is training on predicting house prices. It has 3 input features: size (square feet), bedrooms, and location. What do the weights represent in plain English?**

*Sample answer:* The weight for "size" tells you how much a 1-square-foot increase matters. A large weight means size is a strong predictor; a small weight means bedrooms and location matter more. During training, if the model consistently underpredicts large houses, the "size" weight will increase.

**Q2: Why does adding an activation function to a neural network help it learn non-linear patterns? Give a concrete example.**

*Sample answer:* Without activation, each layer is just a matrix multiplication, which is still linear. Stacking 100 linear layers gives the same result as 1 layer. With activation functions like ReLU, each layer can learn curved, bendy patterns. Example: recognizing diagonal lines in images. A single perceptron with a straight decision boundary can't separate diagonal patterns well, but adding a hidden layer with ReLU can learn curved boundaries that wrap around the pattern.

**Q3: A perceptron is trained to classify emails as spam or not spam. After training, it has learned weights: w_caps=0.8, w_links=0.9, w_word_exclamation=0.7. What do these weights tell you about which features matter most for spam detection?**

*Sample answer:* Both "links" and "ALL_CAPS_WORDS" are strong indicators (weights ~0.8-0.9), while exclamation marks are weaker (0.7). This suggests emails with many links and uppercase words are strong spam signals. The model has learned that certain features are more reliable spam indicators.

---

## Part 2: Multi-Layer Networks & Backpropagation (30 minutes)

### From Perceptron to MLP: Adding Depth

A **Multi-Layer Perceptron (MLP)** is a perceptron with hidden layers in between the input and output.

```
Input Layer → Hidden Layer 1 → Hidden Layer 2 → Output Layer
```

Why add hidden layers? A single perceptron can only learn linear patterns. With hidden layers:
- Hidden Layer 1 learns simple patterns (edges, small shapes)
- Hidden Layer 2 combines those patterns into more complex ones (larger shapes, objects)
- Output layer makes the final decision

This **hierarchical feature learning** is how neural networks become powerful. Each layer builds on the previous layer's abstractions.

### Forward Propagation: Data Flowing Forward

When you feed data into a neural network, it flows through each layer:

1. Input enters Layer 1
2. Layer 1 computes: `hidden1 = activation(W1 @ inputs + b1)`
3. `hidden1` feeds into Layer 2: `hidden2 = activation(W2 @ hidden1 + b2)`
4. `hidden2` feeds into output: `output = activation(W3 @ hidden2 + b3)`

Each @ symbol represents matrix multiplication. The whole path from input to output is the **forward pass**.

### Loss Function: How Wrong Are We?

After forward propagation, the model makes a prediction. But predictions are rarely perfect. The **loss function** measures how wrong the prediction is.

Common loss functions:

**Mean Squared Error (MSE) for regression:**
```
loss = mean((predicted - actual)^2)
```

**Cross-Entropy for classification:**
```
loss = -mean(actual * log(predicted))
```

**Plain English:** The loss is a report card. A low loss means the model is close to correct; a high loss means it's way off. Training aims to minimize this score.

### Backpropagation: Error Flowing Backward

This is where the "learning" happens. Backpropagation asks: "Which weights caused the most error?"

Imagine you're trying to fix a noisy audio recording. You hear the problem but need to trace back: is it the microphone? The cable? The amplifier? Each component contributed to the final sound.

Backpropagation does exactly this:

1. Compute the loss (how wrong the output is)
2. Use calculus (chain rule) to compute how much each weight contributed to that loss
3. Adjust each weight slightly in the direction that reduces loss

**The error signal flows backward:**
```
Output error → Layer 3 weights updated → Layer 2 weights updated → Layer 1 weights updated
```

Each layer sees "how much did I contribute to the error?" and adjusts accordingly.

### Gradient Descent: Taking Small Steps Downhill

Imagine you're on a foggy mountain trying to reach the lowest point (best model). You can't see far ahead, but you can feel the slope beneath your feet.

**Gradient descent is the strategy:** Always take a small step in the direction the ground slopes down (the gradient). Repeat until you reach a valley.

The **learning rate** controls step size:
- Too high: you might overshoot the valley and oscillate wildly
- Too low: you move very slowly and training takes forever
- Just right: steady progress toward lower loss

The gradient (direction of steepest descent) is computed by backpropagation. The learning rate is a hyperparameter you choose.

### Quick Check: Part 2

**Q1: In a 3-layer network (input → hidden → output), forward propagation computes outputs left-to-right, and backpropagation updates weights right-to-left. Why does backpropagation go backward?**

*Sample answer:* Because the loss (error) is computed at the output layer, so we start there. Using the chain rule, we propagate the error signal backward through each layer to determine how much each weight contributed to the total error. Weights near the output that strongly caused the error get updated more; weights far back get smaller updates.

**Q2: What does the learning rate control, and what happens if it's set too high?**

*Sample answer:* The learning rate controls the size of weight updates during gradient descent. If it's too high, the model takes big steps and might overshoot the optimal weights, causing the loss to bounce around or even increase. The model never settles and training becomes unstable.

---

## Part 3: Building with NumPy (20 minutes)

### Why Build From Scratch?

Modern deep learning frameworks (PyTorch, TensorFlow) hide the math behind clean APIs. But understanding the math means:
- Debugging is easier (you know what's supposed to happen)
- You recognize bugs when something is wrong
- You can make algorithmic choices confidently

In this section, you'll implement a simple MLP in NumPy — just the math, no frameworks.

### What You'll Focus On

You don't need to memorize the full math, but focus on these two core steps:

**1. Forward pass:** data in → matrix multiplications and activations → prediction out

**2. Weight updates:** compute gradients (how much did each weight cause the error?) → adjust weights slightly toward lower loss

These two steps, repeated hundreds of times, are how neural networks learn.

### Quick Check: Part 3

**Q1: In NumPy, how would you compute the forward pass of a single neuron with 5 inputs, weights, and a ReLU activation? Write pseudocode.**

*Sample answer:*
```python
weighted_sum = np.dot(weights, inputs) + bias
output = np.maximum(0, weighted_sum)  # ReLU
```

**Q2: What does the backward pass do that the forward pass doesn't?**

*Sample answer:* Forward pass computes predictions. Backward pass computes gradients — how much each weight should change to reduce the loss. The backward pass uses the chain rule to trace error backward through layers.

---

## Part 4: PyTorch — Neural Networks in Practice (50 minutes)

### Why PyTorch?

PyTorch is an industrial-strength framework built for research and production. Key strengths:
- **Dynamic graphs:** build networks on-the-fly (great for debugging)
- **Pythonic:** feels like regular Python, not a foreign language
- **GPU-friendly:** one line to move computation to GPU
- **Industry standard:** most ML researchers use it

### The nn.Module Class: The Blueprint

Every neural network in PyTorch inherits from `nn.Module`. Think of it as a blueprint:

```python
import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Define layers (architecture)
        self.hidden = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Define how data flows through layers
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output_layer(x)
        return x
```

**Plain English:**
- `__init__` defines what layers exist (like listing the factory's machines)
- `forward` defines how data flows (like describing the assembly line process)

### The Training Loop: The Core Learning Engine

```python
for epoch in range(num_epochs):
    for batch_inputs, batch_labels in dataloader:
        # 1. Forward pass: compute predictions
        predictions = model(batch_inputs)
        
        # 2. Compute loss (how wrong are we?)
        loss = criterion(predictions, batch_labels)
        
        # 3. Backward pass: compute gradients
        optimizer.zero_grad()  # Clear old gradients
        loss.backward()        # Compute new gradients via backprop
        
        # 4. Update weights: take a small step downhill
        optimizer.step()
```

**What each step does:**
1. **Forward pass:** feed a batch of data through the network
2. **Loss:** measure how far predictions are from correct answers
3. **zero_grad():** clear the old gradient (prevents accumulation)
4. **backward():** compute gradients using backpropagation
5. **step():** update weights using the gradients and learning rate

### Real Datasets: MNIST and Titanic

This lesson uses two datasets:

**MNIST:** 70,000 grayscale images of hand-written digits (0-9). Perfect for learning because it's small, fast to train, and visually intuitive. The task: classify a digit image as 0, 1, 2, ..., or 9.

**Titanic:** ~900 passenger records with features like age, ticket class, gender. The task: predict whether the passenger survived. This teaches you classification on tabular (non-image) data.

### Quick Check: Part 4

**Q1: In the PyTorch code above, why is `optimizer.zero_grad()` necessary? What happens if you forget it?**

*Sample answer:* PyTorch accumulates gradients by default. Without `zero_grad()`, new gradients add to old ones, causing incorrect weight updates. You must clear them before each backward pass.

**Q2: You're training a model on MNIST and after 10 epochs the loss is 0.5. After 100 epochs it's 0.2. Is this a sign of good training or overfitting?**

*Sample answer:* Loss decreasing from 0.5 to 0.2 suggests the model is learning. But you need to check both training and validation loss. If validation loss plateaus while training loss keeps dropping, that's overfitting (the model is memorising the training set, not learning patterns). If both decrease together, training is healthy.

**Q3: Why would a neural network be overkill for predicting something simple like "is this email spam?" Give one reason why a simpler model might be better.**

*Sample answer:* Neural networks need lots of data to train well. A simple linear classifier (logistic regression) can often solve spam detection with far less data and is faster to train. Use neural networks when you have complex patterns that simple models can't capture. Overkill = harder to debug, slower to train, needs more data, harder to explain to stakeholders.

---

## Hackathon Lens 🔨

**Learning App Challenge:** Build an interactive tool that helps beginners understand neural networks. Ideas:

1. **Neuron Visualiser:** Display a single neuron with sliders for weights and bias. As you adjust the sliders, show how the activation changes. Let users see the effect of different activation functions (ReLU vs Sigmoid).

2. **Backpropagation Animator:** Step through a simple 3-layer network's backward pass. Highlight which weights changed and by how much. Show the error signal flowing backward.

3. **Weight Evolution Dashboard:** Train a model and animate how weights change over epochs. Show training loss decreasing and final learned patterns (e.g., what MNIST model learned about different digits).

4. **Interactive XOR Solver:** Let users build a network to solve XOR (a problem linear models can't solve). Show that a hidden layer with ReLU is needed. Visualise the decision boundary changing as training progresses.

Which of these excites you? Pick one and bring a sketch or description to the next session. We'll discuss ideas and you can build a prototype!

---

## Bring to Next Session

- Your sketch or description of one hackathon idea
- Any questions about perceptrons or backpropagation — no question is too simple!
